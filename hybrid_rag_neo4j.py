
import os
import json
import re
import streamlit as st
import sys
import certifi
from dotenv import load_dotenv
from neo4j import GraphDatabase

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
if sys.platform == "win32":
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
# =====================================================
# CONFIGURATION
# =====================================================

load_dotenv()

st.set_page_config(
    page_title="TNAU Hybrid RAG",
    page_icon="🌾",
    layout="wide"
)



st.title("🌾 TNAU Hybrid RAG")
st.write("Hybrid Retrieval: ChromaDB + Neo4j Knowledge Graph")

FILE_PATH = "tnau_schemes.md"
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "tnau_schemes"

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

if not os.getenv("OPENAI_API_KEY"):
    st.error("OpenAI API key missing in .env")
    st.stop()

if not all([NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD]):
    st.error("Neo4j credentials missing in .env")
    st.stop()

if not os.path.exists(FILE_PATH):
    st.error("tnau_schemes.md file not found")
    st.stop()

# =====================================================
# INITIALIZE MODELS
# =====================================================

@st.cache_resource
def initialize_models():

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    return embeddings, llm


embeddings, llm = initialize_models()

# =====================================================
# NEO4J CONNECTION
# =====================================================

@st.cache_resource
def get_neo4j_driver():

    driver = GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
    )

    driver.verify_connectivity()

    return driver


driver = get_neo4j_driver()

# =====================================================
# LOAD MARKDOWN AND CHUNK DOCUMENTS
# =====================================================

@st.cache_data
def load_documents():

    with open(FILE_PATH, "r", encoding="utf-8") as file:
        text = file.read()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(text)

    documents = []

    for i, chunk in enumerate(chunks):

        documents.append(
            Document(
                page_content=chunk,
                metadata={
                    "source": FILE_PATH,
                    "chunk_id": i
                }
            )
        )

    return documents


documents = load_documents()

# =====================================================
# ENTITY AND RELATIONSHIP EXTRACTION
# =====================================================

def extract_entities_and_relations(text):

    prompt = f"""
Extract entities and relationships from the TNAU schemes text.

Only extract facts explicitly present in the text.
Do not invent scheme names, subsidy amounts, eligibility
rules, departments, or officials.

Return valid JSON only:

{{
  "entities": [
    {{
      "name": "Entity name",
      "type": "Scheme",
      "description": "Description"
    }}
  ],
  "relationships": [
    {{
      "source": "Entity A",
      "target": "Entity B",
      "type": "PROVIDES",
      "description": "Relationship description"
    }}
  ]
}}

Entity types may include:
Scheme, Subsidy, Incentive, Eligibility, Department,
Official, Farmer, Equipment, Benefit.

Text:
{text}
"""

    response = llm.invoke(prompt)

    result = response.content.strip()

    # Handle JSON markdown fences if returned
    result = re.sub(r"^```json\s*", "", result)
    result = re.sub(r"\s*```$", "", result)

    return json.loads(result)


# =====================================================
# NEO4J GRAPH INGESTION
# =====================================================

def store_graph_data(chunk_id, chunk_text, graph_data):

    with driver.session(database=NEO4J_DATABASE) as session:

        # Store source document chunk
        session.run(
            """
            MERGE (c:Chunk {chunk_id: $chunk_id})
            SET c.text = $text,
                c.source = $source
            """,
            chunk_id=chunk_id,
            text=chunk_text,
            source=FILE_PATH
        )

        # Store entities and connect them to source chunks
        for entity in graph_data.get("entities", []):

            name = entity.get("name", "").strip()

            if not name:
                continue

            session.run(
                """
                MERGE (e:Entity {name: $name})
                SET e.type = $type,
                    e.description = $description

                WITH e

                MATCH (c:Chunk {chunk_id: $chunk_id})

                MERGE (e)-[:MENTIONED_IN]->(c)
                """,
                name=name,
                type=entity.get("type", "Unknown"),
                description=entity.get("description", ""),
                chunk_id=chunk_id
            )

        # Store entity relationships
        for relation in graph_data.get("relationships", []):

            source = relation.get("source", "").strip()
            target = relation.get("target", "").strip()

            if not source or not target:
                continue

            session.run(
                """
                MERGE (s:Entity {name: $source})
                MERGE (t:Entity {name: $target})

                MERGE (s)-[r:RELATED_TO {
                    relation_type: $relation_type
                }]->(t)

                SET r.description = $description,
                    r.source_chunk = $chunk_id
                """,
                source=source,
                target=target,
                relation_type=relation.get("type", "RELATED_TO"),
                description=relation.get("description", ""),
                chunk_id=chunk_id
            )


# =====================================================
# BUILD VECTOR DATABASE
# =====================================================

def build_vector_database():

    vector_db = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_PATH
    )

    ids = [
        f"tnau_chunk_{doc.metadata['chunk_id']}"
        for doc in documents
    ]

    vector_db.add_documents(
        documents=documents,
        ids=ids
    )

    return vector_db


# =====================================================
# BUILD KNOWLEDGE GRAPH
# =====================================================

def build_knowledge_graph():

    for doc in documents:

        chunk_id = doc.metadata["chunk_id"]

        graph_data = extract_entities_and_relations(
            doc.page_content
        )

        store_graph_data(
            chunk_id,
            doc.page_content,
            graph_data
        )


# =====================================================
# KEYWORD EXTRACTION FOR GRAPH RETRIEVAL
# =====================================================

def extract_question_keywords(question):

    prompt = f"""
Extract important search keywords and entity names from
this question about TNAU agricultural schemes.

Return only a JSON list of strings.

Example:
["farm machinery", "subsidy", "eligibility"]

Question:
{question}
"""

    response = llm.invoke(prompt)

    result = response.content.strip()

    result = re.sub(r"^```json\s*", "", result)
    result = re.sub(r"\s*```$", "", result)

    return json.loads(result)


# =====================================================
# NEO4J GRAPH RETRIEVAL
# =====================================================

def retrieve_from_neo4j(question):

    keywords = extract_question_keywords(question)

    with driver.session(database=NEO4J_DATABASE) as session:

        result = session.run(
            """
            MATCH (e:Entity)

            WHERE any(
                keyword IN $keywords
                WHERE toLower(e.name) CONTAINS toLower(keyword)
                   OR toLower(keyword) CONTAINS toLower(e.name)
            )

            OPTIONAL MATCH (e)-[r:RELATED_TO]-(related:Entity)

            OPTIONAL MATCH (e)-[:MENTIONED_IN]->(c:Chunk)

            RETURN
                e.name AS entity,
                e.type AS entity_type,
                e.description AS description,
                related.name AS related_entity,
                r.relation_type AS relationship,
                r.description AS relationship_description,
                c.text AS chunk_text

            LIMIT 30
            """,
            keywords=keywords
        )

        records = [record.data() for record in result]

    return records


# =====================================================
# STREAMLIT SIDEBAR CONTROLS
# =====================================================

st.sidebar.header("Hybrid Retrieval Controls")

use_vector = st.sidebar.checkbox(
    "Enable Vector Retrieval (ChromaDB)",
    value=True
)

use_graph = st.sidebar.checkbox(
    "Enable Knowledge Graph (Neo4j)",
    value=True
)

show_sources = st.sidebar.checkbox(
    "Show Retrieved Sources",
    value=True
)

st.sidebar.divider()

st.sidebar.subheader("Document Indexing")

if st.sidebar.button("Build / Update Hybrid Index"):

    try:

        with st.spinner("Building ChromaDB vector index..."):

            vector_db = build_vector_database()

        with st.spinner("Extracting entities and building Neo4j graph..."):

            build_knowledge_graph()

        st.sidebar.success("Hybrid Index Built Successfully!")

    except Exception as e:

        st.sidebar.error(f"Indexing error: {e}")


# =====================================================
# LOAD VECTOR DB FOR RETRIEVAL
# =====================================================

vector_db = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=CHROMA_PATH
)

# =====================================================
# USER QUESTION
# =====================================================

question = st.text_input(
    "Ask a question about TNAU Paddy Schemes",
    placeholder="Example: What subsidies are available for farmers?"
)

if st.button("Submit Question"):

    if not question.strip():

        st.warning("Please enter a question.")

    elif not use_vector and not use_graph:

        st.warning("Enable at least one retrieval method.")

    else:

        retrieved_context = []
        vector_sources = []
        graph_sources = []
        graph_context = ""

        # ---------------------------------------------
        # VECTOR RETRIEVAL
        # ---------------------------------------------

        if use_vector:

            vector_results = vector_db.similarity_search(
                question,
                k=4
            )

            for doc in vector_results:

                vector_sources.append(doc)

                retrieved_context.append(
                    doc.page_content
                )

        # ---------------------------------------------
        # KNOWLEDGE GRAPH RETRIEVAL
        # ---------------------------------------------

        if use_graph:

            graph_results = retrieve_from_neo4j(question)

            for item in graph_results:

                graph_context += f"""
Entity: {item.get('entity')}
Type: {item.get('entity_type')}
Description: {item.get('description')}

Related Entity: {item.get('related_entity')}
Relationship: {item.get('relationship')}
Relationship Description: {item.get('relationship_description')}
"""

                if item.get("chunk_text"):

                    graph_sources.append(
                        item["chunk_text"]
                    )

            if graph_context.strip():

                retrieved_context.append(
                    "Neo4j Knowledge Graph Context:\n"
                    + graph_context
                )

            retrieved_context.extend(graph_sources)

        # ---------------------------------------------
        # CONTEXT FUSION
        # ---------------------------------------------

        final_context = "\n\n".join(
            dict.fromkeys(retrieved_context)
        )

        if not final_context.strip():

            st.warning(
                "No relevant information was retrieved. "
                "Try another question or build the index."
            )

            st.stop()

        # ---------------------------------------------
        # GENERATE ANSWER
        # ---------------------------------------------

        prompt = f"""
You are a TNAU agricultural schemes assistant.

Answer the user question using only the retrieved context.

Rules:
- Do not invent subsidy amounts.
- Do not invent eligibility conditions.
- Do not invent officials or departments.
- Clearly state if information is unavailable.
- Explain relationships only when supported by context.

Question:
{question}

Retrieved Context:
{final_context}

Answer:
"""

        with st.spinner("Generating answer..."):

            response = llm.invoke(prompt)

        st.subheader("Answer")

        st.write(response.content)

        # ---------------------------------------------
        # SHOW VECTOR SOURCES
        # ---------------------------------------------

        if show_sources and use_vector:

            with st.expander("ChromaDB Vector Sources"):

                for i, doc in enumerate(vector_sources):

                    st.markdown(
                        f"**Vector Source {i + 1}**"
                    )

                    st.caption(
                        f"Chunk ID: {doc.metadata.get('chunk_id')}"
                    )

                    st.write(doc.page_content)

        # ---------------------------------------------
        # SHOW GRAPH SOURCES
        # ---------------------------------------------

        if show_sources and use_graph:

            with st.expander("Neo4j Knowledge Graph Sources"):

                st.write("Graph Relationships:")

                st.code(graph_context)

                st.write("Supporting Source Chunks:")

                for chunk in dict.fromkeys(graph_sources):

                    st.write(chunk)

# =====================================================
# END
# =====================================================

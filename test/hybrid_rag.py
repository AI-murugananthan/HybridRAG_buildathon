
import os
import json
import streamlit as st
import networkx as nx

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

st.set_page_config(
    page_title="TNAU Hybrid RAG",
    page_icon="🌾",
    layout="wide"
)

st.title("🌾 TNAU Hybrid RAG Application")
st.write("Ask questions about TNAU Paddy Schemes using Vector RAG and Knowledge Graph.")

if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is missing in your .env file")
    st.stop()

FILE_PATH = "tnau_schemes.md"

if not os.path.exists(FILE_PATH):
    st.error("tnau_schemes.md file not found")
    st.stop()

# --------------------------------------------------
# INITIALIZE MODELS
# --------------------------------------------------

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

# --------------------------------------------------
# LOAD AND SPLIT MARKDOWN
# --------------------------------------------------

@st.cache_resource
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

# --------------------------------------------------
# VECTOR DATABASE - CHROMA
# --------------------------------------------------

@st.cache_resource
def create_vector_db(_documents, _embeddings):

    vector_db = Chroma.from_documents(
        documents=_documents,
        embedding=_embeddings,
        collection_name="tnau_schemes",
        persist_directory="./chroma_db"
    )

    return vector_db


vector_db = create_vector_db(documents, embeddings)

# --------------------------------------------------
# KNOWLEDGE GRAPH CREATION
# --------------------------------------------------

@st.cache_resource
def create_knowledge_graph(_documents):

    graph = nx.DiGraph()

    for doc in _documents:

        prompt = f"""
Extract entities and relationships from the following TNAU
agricultural scheme text.

Extract only information explicitly stated in the text.

Entities may include:
- Schemes
- Subsidies
- Incentives
- Eligibility rules
- Implementing departments
- Officials
- Farmers
- Agricultural equipment

Return valid JSON only in this format:

{{
  "entities": [
    {{
      "name": "Entity name",
      "type": "Scheme/Subsidy/Eligibility/Department/Official",
      "description": "Description from the text"
    }}
  ],
  "relationships": [
    {{
      "source": "Entity A",
      "target": "Entity B",
      "type": "relationship",
      "description": "Relationship supported by the text"
    }}
  ]
}}

Text:
{doc.page_content}
"""

        try:

            response = llm.invoke(prompt)

            result = json.loads(response.content)

            chunk_id = doc.metadata["chunk_id"]

            # Add entities to graph
            for entity in result.get("entities", []):

                name = entity.get("name", "").strip()

                if not name:
                    continue

                graph.add_node(
                    name,
                    entity_type=entity.get("type", "Unknown"),
                    description=entity.get("description", ""),
                    source_chunk=chunk_id
                )

            # Add relationships
            for relation in result.get("relationships", []):

                source = relation.get("source", "").strip()
                target = relation.get("target", "").strip()

                if source and target:

                    graph.add_node(source)
                    graph.add_node(target)

                    graph.add_edge(
                        source,
                        target,
                        relationship=relation.get("type", "related_to"),
                        description=relation.get("description", ""),
                        source_chunk=chunk_id
                    )

        except Exception as e:
            print(f"Graph extraction error: {e}")

    return graph


# --------------------------------------------------
# KNOWLEDGE GRAPH RETRIEVAL
# --------------------------------------------------

def retrieve_from_graph(question, graph, documents):

    matching_nodes = []

    question_lower = question.lower()

    # Identify entities mentioned in the question
    for node in graph.nodes:

        if node.lower() in question_lower:
            matching_nodes.append(node)

    # Include directly connected entities
    related_nodes = set(matching_nodes)

    for node in matching_nodes:

        related_nodes.update(graph.successors(node))
        related_nodes.update(graph.predecessors(node))

    # Extract relevant graph relationships
    graph_relations = []

    for node in related_nodes:

        for neighbor in graph.successors(node):

            edge = graph.edges[node, neighbor]

            graph_relations.append(
                f"{node} --{edge.get('relationship')}--> {neighbor}"
            )

    # Get original document chunks linked to graph entities
    chunk_ids = set()

    for node in related_nodes:

        node_data = graph.nodes[node]

        if "source_chunk" in node_data:
            chunk_ids.add(node_data["source_chunk"])

    for node in matching_nodes:

        for neighbor in graph.successors(node):

            edge = graph.edges[node, neighbor]

            if "source_chunk" in edge:
                chunk_ids.add(edge["source_chunk"])

    graph_context = "\n".join(graph_relations)

    source_chunks = [
        documents[i].page_content
        for i in sorted(chunk_ids)
        if i < len(documents)
    ]

    return graph_context, source_chunks


# --------------------------------------------------
# STREAMLIT UI CONTROLS
# --------------------------------------------------

st.sidebar.header("Retrieval Controls")

use_vector = st.sidebar.checkbox(
    "Enable Vector Retrieval",
    value=True
)

use_graph = st.sidebar.checkbox(
    "Enable Knowledge Graph Enrichment",
    value=True
)

show_sources = st.sidebar.checkbox(
    "Show Retrieved Sources",
    value=True
)

st.sidebar.write("### Pipeline Information")

st.sidebar.write(f"Document chunks: {len(documents)}")

st.sidebar.write(f"Knowledge Graph nodes: {create_knowledge_graph(documents).number_of_nodes()}")

st.sidebar.write(
    f"Knowledge Graph relationships: {create_knowledge_graph(documents).number_of_edges()}"
)

# --------------------------------------------------
# BUILD KNOWLEDGE GRAPH
# --------------------------------------------------

graph = create_knowledge_graph(documents)

# --------------------------------------------------
# USER QUESTION
# --------------------------------------------------

question = st.text_input(
    "Enter your question about TNAU schemes:",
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

        # ------------------------------------------
        # VECTOR RETRIEVAL
        # ------------------------------------------

        if use_vector:

            vector_results = vector_db.similarity_search(
                question,
                k=4
            )

            for doc in vector_results:

                retrieved_context.append(
                    doc.page_content
                )

                vector_sources.append(doc)

        # ------------------------------------------
        # KNOWLEDGE GRAPH RETRIEVAL
        # ------------------------------------------

        if use_graph:

            graph_context, graph_chunks = retrieve_from_graph(
                question,
                graph,
                documents
            )

            if graph_context:

                retrieved_context.append(
                    "Knowledge Graph Relationships:\n"
                    + graph_context
                )

            retrieved_context.extend(graph_chunks)

            graph_sources = graph_chunks

        # ------------------------------------------
        # COMBINE CONTEXT
        # ------------------------------------------

        final_context = "\n\n".join(
            dict.fromkeys(retrieved_context)
        )

        # ------------------------------------------
        # GENERATE ANSWER
        # ------------------------------------------

        prompt = f"""
You are an agricultural schemes assistant for Tamil Nadu.

Answer the question using ONLY the provided TNAU document context
and Knowledge Graph information.

Do not invent:
- Subsidy amounts
- Eligibility requirements
- Scheme names
- Implementing officials
- Government departments

If the information is not available in the retrieved context,
clearly say that the provided document does not contain the answer.

Question:
{question}

Retrieved Context:
{final_context}

Answer:
"""

        response = llm.invoke(prompt)

        st.subheader("Answer")

        st.write(response.content)

        # ------------------------------------------
        # SHOW SOURCES
        # ------------------------------------------

        if show_sources:

            st.subheader("Retrieved Sources")

            if use_vector:

                with st.expander("Vector Retrieval Sources"):

                    for i, doc in enumerate(vector_sources):

                        st.markdown(
                            f"**Source {i + 1} | "
                            f"Chunk {doc.metadata.get('chunk_id')}**"
                        )

                        st.write(doc.page_content)

            if use_graph:

                with st.expander("Knowledge Graph Sources"):

                    st.write("Graph relationships:")

                    st.code(graph_context)

                    st.write("Supporting document chunks:")

                    for chunk in graph_sources:

                        st.write(chunk)

# --------------------------------------------------
# END
# --------------------------------------------------

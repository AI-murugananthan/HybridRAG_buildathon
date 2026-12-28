import os
import sys
import certifi

from dotenv import load_dotenv
from neo4j import GraphDatabase

# SSL configuration for Windows
if sys.platform == "win32":
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())

# Load environment variables
load_dotenv(override=True)

URI = os.getenv("NEO4J_URI")
USERNAME = os.getenv("NEO4J_USERNAME")
PASSWORD = os.getenv("NEO4J_PASSWORD")

# Debug configuration without exposing credentials
print("NEO4J_URI:", repr(URI))
print("NEO4J_USERNAME:", repr(USERNAME))
print("Password configured:", bool(PASSWORD))

if not URI:
    raise ValueError(
        "NEO4J_URI is missing. Check your .env file."
    )

if not URI.startswith((
    "neo4j://",
    "neo4j+s://",
    "neo4j+ssc://",
    "bolt://",
    "bolt+s://",
    "bolt+ssc://"
)):
    raise ValueError(
        f"Invalid Neo4j URI: {URI!r}"
    )

if not USERNAME or not PASSWORD:
    raise ValueError(
        "NEO4J_USERNAME or NEO4J_PASSWORD is missing."
    )

try:
    with GraphDatabase.driver(
        URI,
        auth=(USERNAME, PASSWORD)
    ) as driver:

        driver.verify_connectivity()
        print("✅ Neo4j connected successfully!")

except Exception as e:
    print(f"Connection failed: {type(e).__name__}: {e}")
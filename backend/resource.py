"""Shared setup used by the nodes: settings, embeddings, Qdrant, retriever, reranker."""
import os
import atexit
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()  # before anything that reads env vars

from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from sentence_transformers import CrossEncoder  # remove if you drop/replace the reranker
from langchain_nvidia_ai_endpoints import NVIDIARerank
from backend.model.model import Embed_llm

# ---------------- settings ----------------
COLLECTION = "rerag_docs"
MAX_ATTEMPTS = 3
RETRIEVE_K = 10
RERANK_TOP_N = 3
QDRANT_PATH = str(Path(__file__).resolve().parent.parent / "qdrant_data")

# ---------------- embeddings ----------------
embeddings = Embed_llm
VECTOR_SIZE = len(embeddings.embed_query("test"))

# ---------------- chunking ----------------
text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)

# ---------------- Qdrant ----------------
if os.getenv("QDRANT_URL"):
    qdrant = QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.getenv("QDRANT_API_KEY"))
else:
    qdrant = QdrantClient(path=QDRANT_PATH)
atexit.register(qdrant.close)

if qdrant.collection_exists(COLLECTION):
    current = qdrant.get_collection(COLLECTION).config.params.vectors.size
    if current != VECTOR_SIZE:
        print(f"Vector size changed {current} -> {VECTOR_SIZE}, recreating collection")
        qdrant.delete_collection(COLLECTION)

if not qdrant.collection_exists(COLLECTION):
    qdrant.create_collection(
        COLLECTION,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )

vectorstore = QdrantVectorStore(
    client=qdrant,
    collection_name=COLLECTION,
    embedding=embeddings,
)
retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVE_K})

# ---------------- reranker ----------------
reranker = NVIDIARerank(
    model="nvidia/nemotron-3.5-rerank-8b",
    api_key=os.environ["NVIDIA_API_KEY"],
    top_n=RERANK_TOP_N,
    )

from qdrant_client.models import PayloadSchemaType

qdrant.create_payload_index(
    collection_name=COLLECTION,
    field_name="metadata.file_name",
    field_schema=PayloadSchemaType.KEYWORD,
)
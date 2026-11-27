import os

from langchain_community.document_loaders import PyPDFLoader
from qdrant_client.models import Filter, FieldCondition, MatchValue

from backend.graph.state import GraphState
from backend.resource import qdrant, vectorstore, text_splitter, COLLECTION


def ingest_node(state: GraphState) -> dict:
    """pdf > text > chunks > embeddings > Qdrant. Skips if this PDF is already stored."""
    pdf_path = state["pdf_path"]

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    file_name = os.path.basename(pdf_path)

    # already ingested? (langchain-qdrant keeps metadata under the "metadata" key)
    existing, _ = qdrant.scroll(
        COLLECTION,
        scroll_filter=Filter(must=[
            FieldCondition(key="metadata.file_name", match=MatchValue(value=file_name))
        ]),
        limit=1,
    )
    if existing:
        print(f"\n{file_name} already in Qdrant, skipping ingestion.")
        return {}

    # pdf > text (one Document per page)
    pages = PyPDFLoader(pdf_path).load()
    for page in pages:
        page.metadata["file_name"] = file_name

    print("\nPDF loaded successfully")
    print("Number of pages:", len(pages))

    # text > chunks
    chunks = text_splitter.split_documents(pages)
    print("Number of chunks:", len(chunks))

    # chunks > embeddings > Qdrant
    vectorstore.add_documents(chunks)
    print("Stored in Qdrant.")

    return {}
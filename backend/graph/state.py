from typing import List, TypedDict

from langchain_core.documents import Document


class GraphState(TypedDict):
    pdf_path: str              # PDF to ingest into Qdrant
    question: str              # original user question (never changes)
    query: str                 # current search query (changes after rewrite)
    documents: List[Document]  # retrieved / reranked chunks
    grade: str                 # "YES" or "NO" from the judge
    attempts: int              # how many retrievals done so far
    answer: str                # final answer
    sources: List[str]         # file + page of the chunks used

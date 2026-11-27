from backend.graph.state import GraphState
from backend.resource import reranker, RERANK_TOP_N


def rerank_node(state: GraphState) -> dict:
    docs = state["documents"]

    if not docs:
        return {"documents": []}

    try:
        ranked = reranker.compress_documents(
            documents=docs,
            query=state["query"],
        )
        top_docs = list(ranked)[:RERANK_TOP_N]
    except Exception as e:
        # If the reranker API fails, fall back to retrieval order
        print("Rerank failed, using retrieval order:", e)
        top_docs = docs[:RERANK_TOP_N]

    print("Reranked, kept top:", len(top_docs))

    return {"documents": top_docs}
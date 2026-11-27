from backend.graph.state import GraphState
from backend.resource import reranker, RERANK_TOP_N


def rerank_node(state: GraphState) -> dict:
    docs = state["documents"]

    if not docs:
        return {"documents": []}

    pairs = [(state["query"], doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)

    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    top_docs = [doc for _, doc in ranked[:RERANK_TOP_N]]

    print("Reranked, kept top:", len(top_docs))

    return {"documents": top_docs}
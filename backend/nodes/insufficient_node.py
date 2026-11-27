from backend.graph.state import GraphState


def insufficient_node(state: GraphState) -> dict:
    print("\nRetry limit reached. Not enough information.")

    return {
        "answer": "Not enough information in the document to answer this question.",
        "sources": [],
    }
from backend.graph.state import GraphState
from backend.resource import retriever


def retrieve_node(state: GraphState) -> dict:
    docs = retriever.invoke(state["query"])
    attempts = state.get("attempts", 0) + 1

    print("\n******************")
    print(f"RETRIEVAL #{attempts}")
    print("Query:", state["query"])
    print("Retrieved documents:", len(docs))
    print("******************")

    return {"documents": docs, "attempts": attempts}
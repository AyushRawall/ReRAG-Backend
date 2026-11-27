from backend.graph.state import GraphState
from backend.resource import MAX_ATTEMPTS


def route_after_judge(state: GraphState) -> str:
    if state["grade"] == "YES":
        return "generate"

    if state["attempts"] >= MAX_ATTEMPTS:
        return "insufficient"

    return "rewrite"
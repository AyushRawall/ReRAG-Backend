from langgraph.graph import StateGraph, START, END

from backend.graph.state import GraphState
from backend.nodes.ingest_node import ingest_node
from backend.nodes.retrieve_node import retrieve_node
from backend.nodes.rerank_node import rerank_node
from backend.nodes.judge_node import judge_node
from backend.nodes.rewrite_node import rewrite_node
from backend.nodes.generate_node import generate_node
from backend.nodes.insufficient_node import insufficient_node
from backend.nodes.route_after_judge import route_after_judge

DEFAULT_PDF = r"A:\college\7th sem\Unit-2 (Drones and Robotics).pdf"

# ---------------- build workflow ----------------
g = StateGraph(GraphState)

# nodes
g.add_node("ingest", ingest_node)
g.add_node("retrieve", retrieve_node)
g.add_node("rerank", rerank_node)
g.add_node("judge", judge_node)
g.add_node("rewrite", rewrite_node)
g.add_node("generate", generate_node)
g.add_node("insufficient", insufficient_node)

# edges
g.add_edge(START, "ingest")
g.add_edge("ingest", "retrieve")
g.add_edge("retrieve", "rerank")
g.add_edge("rerank", "judge")
g.add_conditional_edges(
    "judge",
    route_after_judge,
    {"generate": "generate", "rewrite": "rewrite", "insufficient": "insufficient"},
)
g.add_edge("rewrite", "retrieve")      # <-- the "Retrieve Again" loop
g.add_edge("generate", END)
g.add_edge("insufficient", END)

app = g.compile()


def ask(question: str, pdf_path: str = DEFAULT_PDF) -> dict:
    return app.invoke({
        "pdf_path": pdf_path,
        "question": question,
        "query": question,      # first search uses the user's own question
        "documents": [],
        "grade": "",
        "attempts": 0,
        "answer": "",
        "sources": [],
    })


if __name__ == "__main__":
    q = input("\nASK A QUESTION: ")
    result = ask(q)

    print("\n**********************")
    print("FINAL ANSWER")
    print("**********************")
    print(result["answer"])
    print("\nSources:", result["sources"])
    print("Searches used:", result["attempts"])

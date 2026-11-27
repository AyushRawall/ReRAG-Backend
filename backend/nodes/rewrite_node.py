from backend.graph.state import GraphState
from backend.model.model import Generator_llm


def rewrite_node(state: GraphState) -> dict:
    prompt = f"""
Rewrite the following user question into
a better search query.

The goal is to retrieve the most relevant
information from a knowledge base.
Use different keywords or synonyms than before.

Original question:
{state["question"]}

Previous query:
{state["query"]}

Return only the rewritten search query.
"""

    response = Generator_llm.invoke(prompt)
    new_query = str(getattr(response, "content", response)).strip()

    print("\nRewritten Query:")
    print(new_query)

    return {"query": new_query}
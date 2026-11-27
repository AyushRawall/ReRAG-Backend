from backend.graph.state import GraphState
from backend.model.model import Generator_llm


def judge_node(state: GraphState) -> dict:
    question = state["question"]      # always judge against the ORIGINAL question
    documents = state["documents"]

    if not documents:
        print("\nDocument Relevance: NO (nothing retrieved)")
        return {"grade": "NO"}

    context = "\n\n".join(doc.page_content for doc in documents)

    prompt = f"""
You are a document relevance grader.

User question:
{question}

Retrieved documents:
{context}

Determine whether the retrieved documents
contain enough information to answer
the user's question.

Return ONLY:

YES

or

NO
"""

    response = Generator_llm.invoke(prompt)
    text = getattr(response, "content", response)

    grade = "YES" if str(text).strip().upper().startswith("YES") else "NO"

    print("\nDocument Relevance:", grade)

    return {"grade": grade}
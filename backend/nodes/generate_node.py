from backend.graph.state import GraphState
from backend.model.model import Generator_llm


def generate_node(state: GraphState) -> dict:
    question = state["question"]
    documents = state["documents"]

    context = "\n\n".join(doc.page_content for doc in documents)

    prompt = f"""
    You are an intelligent context-based question-answering assistant.

    Answer the user's question using ONLY the information provided in the given context.

    **User Question:**
    {question}

    **Context:**
    {context}

    ### Instructions:
    1. Provide a detailed and comprehensive answer that fully addresses the user's question.
    2. Explain the concepts clearly, including relevant details, facts, examples, and step-by-step explanations wherever applicable.
    3. Do not give overly short or one-line answers. Provide sufficient explanation to help the user understand the topic.
    4. Organize the answer using headings, bullet points, or numbered steps whenever appropriate.
    5. Include all relevant information available in the context without unnecessarily repeating points.
    6. Do not introduce external knowledge, assumptions, or information that is not supported by the context.
    7. Maintain accuracy and relevance. Avoid unnecessary filler or unrelated explanations.
    8. If the context contains only partial information, answer using the available information and clearly mention what is missing.
    9. If the answer is not available in the context, explicitly state: "The information is not available in the provided context."

    **Response Style:**
    - Detailed but easy to understand.
    - Clear, structured, and informative.
    - Explain technical terms when relevant.
    - Prefer complete explanations over short summaries.
    - Adjust the answer length according to the complexity of the question.

    Your goal is to provide an accurate, context-grounded answer that helps the user understand the topic in depth.
    """

    response = Generator_llm.invoke(prompt)
    answer = getattr(response, "content", response)

    # PyPDFLoader stores 0-based page numbers in metadata
    sources = sorted({
        f"{doc.metadata.get('file_name', doc.metadata.get('source', 'unknown'))} "
        f"(page {doc.metadata.get('page', 0) + 1})"
        for doc in documents
    })

    return {"answer": answer, "sources": sources}
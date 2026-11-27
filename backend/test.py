from dotenv import load_dotenv

from model import client

from langchain_huggingface import ChatHuggingFace,HuggingFaceEmbeddings,HuggingFaceEndpoint,HuggingFaceEndpointEmbeddings

from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS
#**************************
# 1.load enviroment variable
#**************************
load_dotenv()
#**************************
# 2.create llm
#**************************
# llm=HuggingFaceEndpoint(
#     repo_id="Qwen/Qwen2.5-Coder-7B-Instruct",
#     task="text-generation"
# )

# model=ChatHuggingFace(llm=llm)
#**************************
# 3.load pdf
#**************************
loader=PyPDFLoader("Parallel_Processing_CUDA_Exam_Notes.pdf")

documents=loader.load()

print("\n PDF loaded successfully")

print(
    "Number of pages:",
    len(documents)
)
#**************************
# 4.split Documents
#**************************
text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(
    documents
)

print(
    "Number of  chunks:",
    len(chunks)
)
#**************************
# 5.Create Embeddings
#**************************
embeddings=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

#**************************
# 6.create vectordatabase
#**************************
vectorstore= FAISS.from_documents(
    chunks,
    embeddings
)
#**************************
# 7.create retriever
#**************************
retriever=vectorstore.as_retriever(
    search_kwargs={
        "k":3
    }
)
#**************************
# 8.Retrieve Documents
#**************************
def retrieve_documents(query):

    docs=retriever.invoke(
        query
    )

    return docs
#**************************
# 9.checking Relevancy
#**************************
def relevancy_of_documents(
    question,
    documents
):

    context="\n\n".join(
        doc.page_content
        for doc in documents
    )

    prompt=f"""
you are a document relevance grader.

User question:
{question}

Retrived documnets:
{context}

Determine whether the retrieved documents
contain information useful for answering 
the user's question.

Return ONLY:

YES

or

NO
"""

    response =client.invoke(
       prompt 
   )

    grade=response.content.strip().upper()

    return grade

#**************************
# 10.Rewrite Query
#**************************
def rewrite_query(question):

    prompt = f"""
Rewrite the following user question into
a better seach query.

the goal is to retrieve the most relevant
information from  a knowledge base.

Original question:
{question}

Return only the rewritten search query.
"""

    response = client.invoke(
        prompt
    )

    return response.content.strip()

#**************************
# 11.Generate Final Answer
#**************************
def generate_answer(
        question,
        documents
):

    context="\n\n".join(
        doc.page_content
        for doc in documents
    )

    prompt = f"""
Answer the user's question using only 
the information provided in the context.

user question:
{question}

context:
{context}

If the answer is not present in the context,
say that the information is not available.

Give a clear and concidse answer.
"""

    response=client.invoke(
        prompt
    )

    return response.content

#**************************
# 12. Corrective Rag
#**************************
def corrective_rag(question):

    print("\n******************")
    print("FIRST RETRIEVAL")
    print("********************")

    # First Retrieval
    documents = retrieve_documents(
        question
    )


    print(
        "Retrieved documents:",
        len(documents)
    )

    # Grade Documents 
    grade = relevancy_of_documents(
        question,
        documents
    )

    print(
        "\nDocument Relevance:",
        grade
    )

    # Relevant Documents
    if grade == "YES":

        print(
            "\nRelevant documents found."
        )



    print(
        "\nDocuments are not relevant."
    ) 

   # Rewritting Query 
    new_query=rewrite_query(
        question
    )

    print(
        "\nRewritten Query:"
    )

    print(
        new_query
    )

    # Second Retrieval
    print(
        "\n************************"
    )

    print(
        "SECOND RETRIEVAL"
    )

    print(
        "*********************"
    )

    new_documents=retrieve_documents(
        new_query
    )

    print(
        "Retrieved documents:",
        len(new_documents)
    )

    # Final Answer
    return generate_answer(
        question,
        new_documents
    )
#**************************
# 13. User Input
#**************************
question = input(
    "\nASK A QUESTION:"
)
#**************************
# 14.Run CRag
#**************************
answer = corrective_rag(
    question
)
#**************************
# 15.Final Answer
#**************************
print(
    "\n**********************"
)

print(
    "FINAL ANSWER"
)

print(
    "**************************"
)

print(
    answer
)



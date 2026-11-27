import os
import requests
from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings,ChatNVIDIA
load_dotenv()

Generator_llm = ChatNVIDIA(
    model="nvidia/nemotron-3.5-lightning-30b-a3b",
    api_key=os.getenv("NVIDIA_API_KEY"),
    temperature=0.2,
    max_tokens=2048,
)


#Embedding Model

Embed_llm = NVIDIAEmbeddings(
    model="nvidia/nemotron-3.5-embed-8b",   # 1024 dims
    api_key=os.environ["NVIDIA_API_KEY"],
)

#Test
res=Generator_llm.invoke("what is CRAG")
print(res.content)

# res=Embed_llm.embed_query("what is Rag?")
# print(res)
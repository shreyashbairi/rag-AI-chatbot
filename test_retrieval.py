# test_retrieval.py
from openai import OpenAI
import chromadb
from dotenv import load_dotenv
import os

# ——— INIT CLIENTS ONCE ———
load_dotenv()
client     = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))  # picks up OPENAI_API_KEY
chroma = chromadb.PersistentClient(path="./chromadb")
collection = chroma.get_collection("wp_content")

# 1) Embed your test query
query = "What investment solutions do you provide?"
qemb  = client.embeddings.create(
           model="text-embedding-3-large",
           input=[query]
       ).data[0].embedding

# 2) Ask Chroma for top‑3 matches
results = collection.query(
    query_embeddings=[qemb],
    n_results=3,
    include=["metadatas","documents","distances"]
)

for dist, meta, doc in zip(
    results["distances"][0],
    results["metadatas"][0],
    results["documents"][0]
):
    print(f"· [{meta['title']}]({meta['url']}) (chunk {meta['chunk_index']}) — {dist:.3f}")
    print(doc[:200].replace("\n"," "), "…\n")

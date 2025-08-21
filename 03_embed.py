
# # save as 03_embed.py
# import json
# from openai import OpenAI
# import chromadb
# from dotenv import load_dotenv
# import os

# # ——— CONFIG —————————————————————————————
# EMBED_MODEL = "text-embedding-3-large"
# CHROMA_DIR  = "./chromadb"      # folder where Chroma will persist
# CHUNK_FILE  = "chunks.jsonl"
# # —————————————————————————————————————————

# # ——— INIT CLIENTS ONCE ——————————————————————
# load_dotenv()
# client     = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
# chroma     = chromadb.PersistentClient(path=CHROMA_DIR)

# try:
#     chroma.delete_collection("wp_content")
# except Exception:
#     pass

# collection = chroma.get_or_create_collection("wp_content")
# # —————————————————————————————————————————

# def batch_lines(path, batch_size=100):
#     with open(path, encoding="utf-8") as f:
#         batch = []
#         for line in f:
#             batch.append(json.loads(line))
#             if len(batch) == batch_size:
#                 yield batch
#                 batch = []
#         if batch:
#             yield batch

# # 3) Loop: embed & add to Chroma
# for batch in batch_lines(CHUNK_FILE):
#     texts = [c["text"] for c in batch]
#     ids   = [c["id"]   for c in batch]
#     # now include segment_index in metadata too
#     metas = [
#         {
#           "url":           c["url"],
#           "title":         c["title"],
#           "segment_index": c["segment_index"],
#           "chunk_index":   c["chunk_index"]
#         }
#         for c in batch
#     ]

#     # call OpenAI embeddings endpoint
#     resp = client.embeddings.create(
#         model=EMBED_MODEL,
#         input=texts
#     )
#     vectors = [d.embedding for d in resp.data]

#     collection.add(
#       ids=ids,
#       embeddings=vectors,
#       metadatas=metas,
#       documents=texts
#     )

# print("✅ All chunks embedded and stored!")



# save as 03_embed.py
import json
import os
from openai import OpenAI
import chromadb
from dotenv import load_dotenv

# ——— CONFIG —————————————————————————————
EMBED_MODEL = "text-embedding-3-large"
CHROMA_DIR  = "./chromadb"      # folder where Chroma will persist
CHUNK_FILE  = "chunks.jsonl"
BATCH_SIZE  = 50                # smaller batches avoid over‑long payloads
# —————————————————————————————————————————

# ——— INIT CLIENTS ONCE ——————————————————————
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
chroma = chromadb.PersistentClient(path=CHROMA_DIR)

# Optionally clear out the old collection so dimension mismatches go away
try:
    chroma.delete_collection("wp_content")
except Exception:
    pass
collection = chroma.get_or_create_collection("wp_content")
# —————————————————————————————————————————

def batch_lines(path, batch_size=BATCH_SIZE):
    with open(path, encoding="utf-8") as f:
        batch = []
        for line in f:
            batch.append(json.loads(line))
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

# 3) Loop: embed & add to Chroma
for batch in batch_lines(CHUNK_FILE):
    texts = [c["text"] for c in batch]
    ids   = [c["id"]   for c in batch]
    metas = [
        {
          "url":           c["url"],
          "title":         c["title"],
          "segment_index": c["segment_index"],
          "chunk_index":   c["chunk_index"]
        }
        for c in batch
    ]

    # call OpenAI embeddings endpoint
    try:
        # normal param name
        resp = client.embeddings.create(
            model=EMBED_MODEL,
            input=texts
        )
    except Exception as e:
        # retry with alternative key if the API complains about $.input
        resp = client.embeddings.create(
            model=EMBED_MODEL,
            inputs=texts
        )

    vectors = [d.embedding for d in resp.data]

    collection.add(
      ids=ids,
      embeddings=vectors,
      metadatas=metas,
      documents=texts
    )

print("✅ All chunks embedded and stored!")

import time
from openai import OpenAI
import chromadb
from dotenv import load_dotenv
import os

load_dotenv()
client     = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
chroma     = chromadb.PersistentClient(path="./chromadb")
collection = chroma.get_collection("wp_content")

def answer_with_history(history: list[dict], k: int = 8) -> str:
    """
    history: list of {"role": "...", "content": "..."} turns.
    Uses only the last user message for retrieval, but includes full history in the prompt.
    """
    # 1) Find the last user question
    for turn in reversed(history):
        if turn["role"] == "user":
            question = turn["content"]
            break
    else:
        question = ""

    start = time.time()

    # 2) Embed that latest question
    qresp = client.embeddings.create(
        model="text-embedding-3-large",
        input=[question]
    )
    qemb = qresp.data[0].embedding

    # 3) Retrieve top-k docs
    docs = collection.query(
        query_embeddings=[qemb],
        n_results=k,
        include=["documents"]   
    )
    context = "\n\n".join(docs["documents"][0])

    # 4) Build the chat prompt
    messages = [
        {"role":"system", "content":
             "You are Persian Horizon's support bot. Answer using ONLY the context below. "
        },
        {"role":"system", "content": context},
        {"role":"user",   "content": question}
    ]
    # 5) Append the full history
    for turn in history:
        messages.append({"role": turn["role"], "content": turn["content"]})

    # 6) Stream the chat completion
    stream = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        temperature=0.1,
        max_tokens=1200,
        stream=True
    )

    # 7) Collect tokens
    answer_text = ""
    for chunk in stream:
        token = chunk.choices[0].delta.content or ""
        answer_text += token

    elapsed = time.time() - start
    print(f"⏱️  Response in {elapsed:.2f}s")

    return answer_text



# import time
# from openai import OpenAI
# import chromadb
# from dotenv import load_dotenv
# import os

# # ——— INIT CLIENTS ONCE ———
# load_dotenv()
# client     = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))  # picks up OPENAI_API_KEY
# chroma     = chromadb.PersistentClient(path="./chromadb")
# collection = chroma.get_collection("wp_content")
# # ————————————————



# def answer(question: str, k: int = 12) -> str:
#     start = time.time()

#     # 1) Embed with the small, fast model
#     qresp = client.embeddings.create(
#         model="text-embedding-3-large",
#         input=[question]
#     )
#     qemb = qresp.data[0].embedding

#     # 2) Retrieve top‑k chunks
#     docs = collection.query(
#         query_embeddings=[qemb],
#         n_results=k,
#         include=["documents"]
#     )
#     context = "\n\n".join(docs["documents"][0])

#     # 3) Build a concise “chat” prompt
#     messages = [
#         {"role":"system", "content":
#              "You are Bronze beauty's support bot. Answer using ONLY the context below. "
#         },
#         {"role":"system", "content": context},
#         {"role":"user",   "content": question}
#     ]
#     # 4) Stream from GPT‑3.5‑turbo
#     stream = client.chat.completions.create(
#         model="gpt-4o",
#         messages=messages,
#         temperature=0.1,    # a bit of conversational flair
#         max_tokens=1200,
#         stream=True
#     )

#     # 5) Print tokens as they arrive
#     answer_text = ""
#     for chunk in stream:
#         delta = chunk.choices[0].delta
#         token = delta.content
#         if not token:
#             continue
#         print(token, end="", flush=True)
#         answer_text += token


#     elapsed = time.time() - start
#     print(f"\n⏱️  Response in {elapsed:.2f}s")

#     return answer_text

# # Quick demo
# if __name__ == "__main__":
#     q = "What's the email address and phone number and physical address"
#     answer(q)


# #persian-horizon-production.up.railway.app

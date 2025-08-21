# save as 02_chunk.py
import json
import tiktoken
from slugify import slugify

# ─── CONFIG ───────────────────────────────────────
MODEL_NAME   = "text-embedding-3-large"
MAX_TOK      = 600    # window size
OVERLAP      = 100    # tokens of overlap
MIN_TOK      = 100    # drop chunks smaller than this
# ──────────────────────────────────────────────────

ENC = tiktoken.encoding_for_model(MODEL_NAME)

def chunk_text(text: str):
    """Return a list of text chunks, each up to MAX_TOK tokens,
       with OVERLAP between consecutive chunks."""
    all_tokens = ENC.encode(text)
    chunks = []
    start = 0
    while start < len(all_tokens):
        end = min(start + MAX_TOK, len(all_tokens))
        chunk = ENC.decode(all_tokens[start:end])
        # only keep if reasonably large
        if len(ENC.encode(chunk)) >= MIN_TOK:
            chunks.append(chunk)
        start += MAX_TOK - OVERLAP
    return chunks

with open("clean_docs.jsonl", encoding="utf-8") as src, \
     open("chunks.jsonl",     "w", encoding="utf-8") as dst:

    for line in src:
        doc = json.loads(line)
        text = doc["text"]

        # split on paragraphs/headings to respect natural boundaries
        segments = text.split("\n\n")
        for sidx, segment in enumerate(segments):
            for cidx, piece in enumerate(chunk_text(segment)):
                chunk = {
                    # embed both segment and chunk indices to guarantee uniqueness
                    "id":            f"{doc['id']}_seg{sidx}_chunk{cidx}",
                    "text":          piece,
                    "url":           doc["url"],
                    "title":         doc["title"],
                    "segment_index": sidx,
                    "chunk_index":   cidx
                }
                dst.write(json.dumps(chunk, ensure_ascii=False) + "\n")

print("chunks.jsonl ready")

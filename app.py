# app.py
import os
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from dotenv import load_dotenv

# import the new function
from answer_pipeline import answer_with_history

load_dotenv()

app = FastAPI(title="WP-RAG Chat API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],    # tighten to your domain in prod
    allow_methods=["*"],
    allow_headers=["*"],
)

# Models for incoming chat
class Message(BaseModel):
    role: str       # "user" or "assistant"
    content: str

class ChatRequest(BaseModel):
    history: List[Message]

# Preflight
@app.options("/chat", include_in_schema=False)
async def chat_preflight():
    return Response(status_code=200)

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/chat")
async def chat(req: ChatRequest):
    # Convert Pydantic messages to plain dicts
    history = [m.dict() for m in req.history]
    # Delegate to your RAG+chat function
    answer_text = answer_with_history(history)

        # --- append your consultation banner HTML ---
    consultation_html = (
        "<p>"
        "Want a free consultation? "
        "<a href='https://persianhorizon.com/contact-us' target='_blank' rel='noopener' style='color:#d3af34;'>"
        "click here!"
        "</a>"
        "</p>"
    )

    answer_text += consultation_html
    return {"answer": answer_text}

"""FastAPI 엔트리포인트."""

from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from starlette import status

from .chat import RagService
from .config import get_settings
from .schemas import ChatRequest, ChatResponse, Message

settings = get_settings()

app = FastAPI(title="RAG Chatbot", version="0.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_service = RagService(settings)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


def _ensure_api_keys() -> None:
    # 현재 구성: 임베딩(BGE-M3)은 로컬(Ollama)에서 수행, LLM만 OpenAI 키 필요
    if not settings.openai_api_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="OPENAI_API_KEY 환경변수가 설정되지 않았습니다.",
        )


@app.post("/chat/stream")
async def chat_stream(body: ChatRequest) -> StreamingResponse:
    _ensure_api_keys()

    session_id = rag_service.get_or_create_session(body.session_id)

    async def event_source():
        async for chunk in rag_service.stream_reply(session_id, body.message):
            yield json.dumps(chunk, ensure_ascii=False) + "\n"

    return StreamingResponse(event_source(), media_type="application/x-ndjson")


@app.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest) -> ChatResponse:
    _ensure_api_keys()

    session_id = rag_service.get_or_create_session(body.session_id)
    reply, history = await rag_service.generate_reply(session_id, body.message)
    messages = [Message(**item) for item in history]
    return ChatResponse(reply=reply, session_id=session_id, history=messages)

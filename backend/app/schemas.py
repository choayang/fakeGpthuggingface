"""Pydantic 스키마 정의."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., description="사용자 입력 문장")
    session_id: Optional[str] = Field(
        default=None, description="대화 세션 식별자 (없으면 새로 생성)"
    )


class Message(BaseModel):
    role: str
    content: str


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    history: list[Message]


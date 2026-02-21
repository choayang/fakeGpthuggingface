"""Hugging Face API 기반 RAG 대화 로직."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from typing import Dict, Iterable, List, AsyncIterable
from uuid import uuid4

import numpy as np
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from .config import Settings
from .embedder import SentenceTransformersEmbedder
from .indexer import Document, VectorStore, build_vector_store, load_documents_from_json


class OpenAILLM:
    """OpenAI 기반 LLM 스트리머."""

    def __init__(
        self,
        model: str,
        api_key: str,
        temperature: float = 0.3,
        max_tokens: int = 512,
    ) -> None:
        self._llm = ChatOpenAI(
            model=model,
            openai_api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            streaming=True,
        )

    async def stream(
        self, system_prompt: str, history: list[dict[str, str]], user_message: str
    ) -> Iterable[str]:
        messages = []
        # 시스템 프롬프트 (컨텍스트 포함)
        messages.append(SystemMessage(content=system_prompt))
        
        # 히스토리 추가
        for msg in history:
            if msg["role"] == "human":
                messages.append(HumanMessage(content=msg["content"]))
            else:
                messages.append(AIMessage(content=msg["content"]))

        # 현재 턴의 사용자 입력 추가 (중요)
        messages.append(HumanMessage(content=user_message))

        async for chunk in self._llm.astream(messages):
            if chunk.content:
                yield str(chunk.content)


class RagService:
    """로컬 BGE-M3 임베딩 + OpenAI(유료 LLM) 하이브리드 RAG 서비스."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._embedder = SentenceTransformersEmbedder(
            model_name=settings.bge_model,
            device=settings.embedding_device,
        )
        self._vector_store, self._raw_documents = self._load_knowledge_base(settings)
        self._llm = OpenAILLM(
            model=settings.openai_model,
            api_key=settings.openai_api_key or "",
            temperature=settings.llm_temperature,
            max_tokens=settings.max_new_tokens,
        )
        self._histories: Dict[str, list[dict[str, str]]] = {}
        self._lock = Lock()
        self._index_lock = Lock()

    def get_or_create_session(self, session_id: str | None) -> str:
        if session_id:
            return session_id
        return uuid4().hex

    def _load_knowledge_base(
        self, settings: Settings
    ) -> tuple[VectorStore, list[Document]]:
        documents = load_documents_from_json(
            Path(settings.knowledge_base_path),
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            min_chunk_size=settings.min_chunk_size,
        )
        # 서버 부팅 시점에 대형 모델을 당장 로드하지 않도록, 인덱스는 첫 요청에 지연 생성한다.
        return VectorStore([], []), documents

    def _ensure_index(self) -> None:
        if not self._raw_documents:
            return
        # 이미 인덱스가 만들어졌으면 스킵
        if self._vector_store.is_built():
            return
        with self._index_lock:
            if self._vector_store.is_built():
                return
            self._vector_store = build_vector_store(self._raw_documents, embed_fn=self._embedder.embed)

    def _build_system_prompt(self, context_docs: list[Document]) -> str:
        context_block = "\n".join(
            [f"- {doc.content}" for doc in context_docs]
        ) or "컨텍스트 없음"

        return (
            "당신은 주어진 문서를 바탕으로 답변하는 한국어 어시스턴트입니다.\n"
            "문서를 우선적으로 활용하되, 모르면 모른다고 답변하세요.\n\n"
            f"컨텍스트:\n{context_block}"
        )

    def _update_history(self, session_id: str, message: str, reply: str) -> list[dict]:
        with self._lock:
            history = self._histories.setdefault(session_id, [])
            history.append({"role": "human", "content": message})
            history.append({"role": "ai", "content": reply})
            return list(history)

    async def stream_reply(
        self, session_id: str, message: str
    ) -> AsyncIterable[dict[str, object]]:
        # 임베딩(BGE-M3) + 유사도 검색
        try:
            # 인덱스가 비어있을 수 있으므로, 필요 시 재시도
            if not self._raw_documents or self._settings.retriever_top_k <= 0:
                context_docs: list[Document] = []
            else:
                # 인덱스가 비어있으면 첫 요청에서 생성
                self._ensure_index()
                query_vec = self._embedder.embed(message)
                context_docs = self._vector_store.search(query_vec, self._settings.retriever_top_k)
        except Exception as exc:
            print(f"⚠️ 임베딩/검색 실패(컨텍스트 없이 진행): {exc!r}")
            context_docs = []
        
        system_prompt = self._build_system_prompt(context_docs)
        history = self._histories.get(session_id, [])

        partial: list[str] = []
        async for token in self._llm.stream(system_prompt, history, message):
            partial.append(token)
            yield {"type": "delta", "content": token}

        reply = "".join(partial).strip()
        updated_history = self._update_history(session_id, message, reply)
        yield {
            "type": "done",
            "reply": reply,
            "session_id": session_id,
            "history": updated_history,
            "context": [doc.content for doc in context_docs],
        }

    async def generate_reply(
        self, session_id: str, message: str
    ) -> tuple[str, list[dict[str, str]]]:
        reply = ""
        history: list[dict[str, str]] = []
        async for chunk in self.stream_reply(session_id, message):
            if chunk["type"] == "delta":
                reply += str(chunk["content"])
            elif chunk["type"] == "done":
                reply = str(chunk["reply"])
                history = list(chunk["history"])  # type: ignore[assignment]
        return reply, history

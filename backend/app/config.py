"""환경설정 로더."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List

from dotenv import load_dotenv

load_dotenv()


class Settings:
    """애플리케이션 전역 설정."""

    def __init__(self) -> None:
        def _int_env(name: str, default: int) -> int:
            raw = os.getenv(name)
            if raw is None or raw == "":
                return default
            try:
                return int(raw)
            except ValueError:
                print(f"⚠️ {name} 값이 정수가 아닙니다({raw!r}). 기본값 {default}로 대체합니다.")
                return default

        def _float_env(name: str, default: float) -> float:
            raw = os.getenv(name)
            if raw is None or raw == "":
                return default
            try:
                return float(raw)
            except ValueError:
                print(f"⚠️ {name} 값이 숫자가 아닙니다({raw!r}). 기본값 {default}로 대체합니다.")
                return default

        self.openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
        self.openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        # BGE-M3 모델 ID (예: "BAAI/bge-m3") - 로컬에서 직접 로드하여 임베딩 생성
        self.bge_model: str = os.getenv("BGE_MODEL", "BAAI/bge-m3")
        # 임베딩 디바이스: 기본 cpu (원하면 mps/cuda 등)
        self.embedding_device: str = os.getenv("EMBEDDING_DEVICE", "cpu")
        self.retriever_top_k: int = _int_env("RETRIEVER_TOP_K", 3)
        # 문서 청킹 설정 (문자 기준)
        self.chunk_size: int = _int_env("CHUNK_SIZE", 1000)
        self.chunk_overlap: int = _int_env("CHUNK_OVERLAP", 150)
        self.min_chunk_size: int = _int_env("MIN_CHUNK_SIZE", 200)
        self.max_new_tokens: int = _int_env("MAX_NEW_TOKENS", 512)
        self.llm_temperature: float = _float_env("LLM_TEMPERATURE", 0.3)
        self.allowed_origins: List[str] = [
            origin.strip()
            for origin in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(
                ","
            )
            if origin.strip()
        ]
        self.knowledge_base_path: Path = Path(
            os.getenv(
                "KNOWLEDGE_BASE_PATH",
                Path(__file__).resolve().parent / "data" / "knowledge_base.json",
            )
        )


@lru_cache
def get_settings() -> Settings:
    """싱글톤 설정 인스턴스."""
    return Settings()

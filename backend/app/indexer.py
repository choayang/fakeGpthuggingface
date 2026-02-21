"""인덱싱(벡터스토어 생성) 모듈.

- knowledge_base.json 같은 원천 문서를 읽어 Document 목록을 만든다.
- 청킹(chunking) 규칙을 적용해 "청크 단위 Document"로 변환한다.
- 임베딩을 생성해 VectorStore(인메모리) 인덱스를 구축한다.

이 모듈은 RAG 파이프라인에서 "검색을 위한 준비"만 담당한다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Sequence

import numpy as np

from .chunking import chunk_text


@dataclass
class Document:
    id: str
    content: str
    source: str | None = None


class VectorStore:
    """순수 Numpy 기반의 간단한 벡터 검색."""

    def __init__(self, embeddings: Sequence[np.ndarray], documents: Sequence[Document]):
        if embeddings and len(embeddings) != len(documents):
            raise ValueError("임베딩 개수와 문서 개수가 일치하지 않습니다.")
        self._docs = list(documents)
        self._matrix = np.stack(list(embeddings)) if embeddings else None

    def is_built(self) -> bool:
        return self._matrix is not None and len(self._docs) > 0

    def search(self, query_vec: np.ndarray, top_k: int) -> list[Document]:
        if self._matrix is None or not self._docs or top_k <= 0:
            return []
        scores = np.dot(self._matrix, query_vec)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [self._docs[int(i)] for i in top_indices]


def load_documents_from_json(
    knowledge_base_path: Path,
    *,
    chunk_size: int,
    chunk_overlap: int,
    min_chunk_size: int,
) -> list[Document]:
    """knowledge_base.json 파일을 읽어 청크 단위 Document 목록을 생성."""

    if not knowledge_base_path.exists():
        return []

    with knowledge_base_path.open("r", encoding="utf-8") as fp:
        raw_items = json.load(fp)

    docs: list[Document] = []
    for item in raw_items:
        base_id = item.get("id") or ""
        source = item.get("source")
        content = (item.get("content") or "").strip()
        if not content:
            continue

        chunks = chunk_text(
            content,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            min_chunk_size=min_chunk_size,
        )
        for idx, chunk in enumerate(chunks):
            chunk_id = f"{base_id}::chunk{idx}" if base_id else f"chunk{idx}"
            docs.append(Document(id=chunk_id, content=chunk, source=source))

    return docs


def build_vector_store(
    documents: Sequence[Document],
    *,
    embed_fn: Callable[[str], np.ndarray],
) -> VectorStore:
    """Document 목록을 임베딩해 VectorStore를 구축."""

    embeddings: list[np.ndarray] = []
    for doc in documents:
        embeddings.append(embed_fn(doc.content))
    return VectorStore(embeddings, documents)


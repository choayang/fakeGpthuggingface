"""문서 청킹 유틸리티.

- 너무 긴 문서를 적당한 길이로 쪼개 RAG 검색 품질을 개선합니다.
- 외부 의존성 없이 동작하도록 단순한 휴리스틱을 사용합니다.
"""

from __future__ import annotations

from typing import Iterable, List


DEFAULT_SEPARATORS: list[str] = [
    "\n\n",
    "\n",
    ". ",
    "? ",
    "! ",
    " ",
]


def chunk_text(
    text: str,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    min_chunk_size: int = 200,
    separators: Iterable[str] | None = None,
) -> list[str]:
    """텍스트를 겹침(overlap)을 포함해 청킹합니다.

    - **chunk_size**: 최대 청크 길이(문자 수)
    - **chunk_overlap**: 인접 청크 간 겹칠 길이(문자 수)
    - **min_chunk_size**: 너무 짧은 위치에서 끊지 않기 위한 최소 길이
    - **separators**: 끊기 우선순위 구분자(뒤에서부터 찾음)
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size는 1 이상이어야 합니다.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap은 0 이상이어야 합니다.")
    if min_chunk_size < 0:
        raise ValueError("min_chunk_size는 0 이상이어야 합니다.")

    cleaned = (text or "").strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    seps: list[str] = list(separators) if separators is not None else list(DEFAULT_SEPARATORS)

    chunks: List[str] = []
    start = 0
    n = len(cleaned)

    while start < n:
        end = min(n, start + chunk_size)

        # 끝까지가 아니면, 가능한 자연스러운 경계(줄바꿈/문장/공백)로 당겨서 자른다.
        if end < n:
            window = cleaned[start:end]
            best_end = None
            for sep in seps:
                idx = window.rfind(sep)
                if idx != -1 and idx >= min_chunk_size:
                    best_end = start + idx + len(sep)
                    break
            if best_end is not None and best_end > start:
                end = best_end

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= n:
            break

        # 다음 청크는 overlap만큼 되돌아가서 시작
        start = max(0, end - chunk_overlap)
        if start >= end:
            start = end

    return chunks


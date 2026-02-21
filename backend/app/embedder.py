"""로컬 임베딩 모듈 (sentence-transformers 기반).

- Hugging Face 토큰 없이 공개 모델을 로컬에서 내려받아 사용합니다.
- 프로세스 내에서 모델을 singleton으로 유지해 재로딩 비용을 줄입니다.
"""

from __future__ import annotations

from threading import Lock

import numpy as np
from sentence_transformers import SentenceTransformer  # type: ignore


class SentenceTransformersEmbedder:
    """SentenceTransformer 기반 임베더."""

    _model: SentenceTransformer | None = None
    _lock = Lock()

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self._model_name = model_name
        self._device = device

    def _get_model(self) -> SentenceTransformer:
        if SentenceTransformersEmbedder._model is not None:
            return SentenceTransformersEmbedder._model
        with SentenceTransformersEmbedder._lock:
            if SentenceTransformersEmbedder._model is None:
                SentenceTransformersEmbedder._model = SentenceTransformer(
                    self._model_name,
                    device=self._device,
                )
        return SentenceTransformersEmbedder._model

    def embed(self, text: str) -> np.ndarray:
        """단일 텍스트를 정규화된 임베딩 벡터로 변환."""
        model = self._get_model()
        vec = model.encode([text], normalize_embeddings=True)[0]
        return np.asarray(vec, dtype="float32")


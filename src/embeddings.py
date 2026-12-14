"""Local CPU embeddings and an injectable interface for offline tests."""

from functools import cached_property
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class Embedder(Protocol):
    @property
    def fingerprint(self) -> str: ...

    def encode(self, texts: list[str]) -> NDArray[np.float32]: ...


class SentenceEmbedder:
    def __init__(self, name: str, revision: str | None):
        self.name = name
        self.revision = revision

    @property
    def fingerprint(self) -> str:
        return f"{self.name}@{self.revision or 'default'}"

    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(self.name, revision=self.revision, device="cpu",
                                   trust_remote_code=False, model_kwargs={"use_safetensors": True})

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        return self.model.encode(texts, normalize_embeddings=True,
                                 show_progress_bar=False).astype(np.float32)

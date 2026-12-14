"""Optional local cross-encoder applied only to retrieval candidates."""

from functools import cached_property

from src.models import Chunk


class Reranker:
    def __init__(self, name: str):
        self.name = name

    @cached_property
    def model(self):
        from sentence_transformers import CrossEncoder

        return CrossEncoder(self.name, device="cpu", trust_remote_code=False,
                            model_kwargs={"use_safetensors": True})

    def rank(self, question: str, chunks: list[Chunk]) -> list[Chunk]:
        if not chunks:
            return []
        scores = self.model.predict([(question, chunk.text) for chunk in chunks],
                                    show_progress_bar=False)
        return [chunk for _, chunk in sorted(zip(scores, chunks),
                                             key=lambda pair: -float(pair[0]))]

"""Semantic and BM25 rankings combined using reciprocal rank fusion."""

from collections import defaultdict
import re

import faiss
from rank_bm25 import BM25Okapi

from src.embeddings import Embedder
from src.models import Chunk, Mode
from src.reranker import Reranker
from src.vector_store import VectorStore


def tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", text.casefold())


def reciprocal_rank_fusion(*rankings: list[int], constant: int = 60) -> list[int]:
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, index in enumerate(ranking, 1):
            scores[index] += 1 / (constant + rank)
    return sorted(scores, key=lambda index: (-scores[index], index))


class Retriever:
    def __init__(self, chunks: list[Chunk], index: faiss.IndexFlatIP | None,
                 embedder: Embedder, reranker: Reranker):
        self.chunks = chunks
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        tokenized = [tokens(chunk.text) for chunk in chunks]
        self.terms = [set(terms) for terms in tokenized]
        self.bm25 = BM25Okapi([terms or [""] for terms in tokenized]) if tokenized else None
        if self.bm25:
            # Keep common-term contributions nonnegative, including on tiny corpora.
            self.bm25.idf = {term: max(float(score), 0.0) for term, score in self.bm25.idf.items()}

    def search(self, query: str, mode: Mode, top_k: int, rerank: bool = False) -> list[Chunk]:
        if self.index is None or self.bm25 is None:
            return []
        depth = min(len(self.chunks), max(20, top_k * 3))
        semantic, keyword = [], []
        if mode != "bm25":
            # Inner product between unit vectors equals cosine similarity.
            vector = VectorStore.normalize(self.embedder.encode([query]), 1)
            _, indices = self.index.search(vector, depth)
            semantic = indices[0].tolist()
        if mode != "semantic":
            query_terms = tokens(query)
            scores = self.bm25.get_scores(query_terms)
            term_set = set(query_terms)
            matching = [index for index, terms in enumerate(self.terms) if terms & term_set]
            keyword = sorted(matching, key=lambda index: (-scores[index], index))[:depth]
        ranking = reciprocal_rank_fusion(semantic, keyword) if mode == "hybrid" else semantic or keyword
        candidates = [self.chunks[index] for index in ranking]
        if rerank:
            candidates = self.reranker.rank(query, candidates)
        return candidates[:top_k]

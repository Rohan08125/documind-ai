"""Coordinate transactions, retrieval, and citation-validated answers."""

from time import perf_counter
from threading import RLock
import re

from src.config import Settings
from src.document_loader import DocumentError, extract, identify
from src.embeddings import Embedder, SentenceEmbedder
from src.llm_provider import AnswerProvider, Evidence, ExtractiveProvider, GroqProvider, INSTRUCTION
from src.models import Answer, Chunk, Citation, DocumentInfo, Mode, Turn
from src.reranker import Reranker
from src.retriever import Retriever
from src.text_processor import chunk_pages
from src.vector_store import VectorStore

UNSUPPORTED = "I couldn't find enough information in the indexed documents to answer that."


def contextualize(question: str, history: list[Turn]) -> str:
    """Carry a preceding standalone question into explicitly referential turns."""
    referential = r"\b(it|they|their|its|that|those|this|these|there|then)\b|^(and|also|what about)\b"
    if history and re.search(referential, question, flags=re.I):
        anchor = next((turn.question for turn in reversed(history)
                       if not re.search(referential, turn.question, flags=re.I)), history[-1].question)
        return f"{anchor}\nFollow-up: {question}"
    return question


def citation(chunk: Chunk) -> Citation:
    return Citation(chunk_id=chunk.id, document=chunk.document, page=chunk.page, passage=chunk.text)


class Pipeline:
    """One shared corpus and one writer lock per API process."""

    def __init__(self, settings: Settings, embedder: Embedder | None = None,
                 provider: AnswerProvider | None = None):
        self.settings = settings
        self.embedder = embedder or SentenceEmbedder(settings.embedding_model, settings.embedding_revision)
        self.reranker = Reranker(settings.reranker_model)
        self.store = VectorStore(settings.data_dir / "index.sqlite3", self.embedder.fingerprint)
        self.lock = RLock()
        self.retriever = self._snapshot()
        self.provider = provider or self._provider()

    def _provider(self) -> AnswerProvider:
        if self.settings.llm_mode == "groq":
            assert self.settings.groq_api_key is not None
            return GroqProvider(self.settings.groq_api_key.get_secret_value(), self.settings.groq_model)
        return ExtractiveProvider()

    def _snapshot(self) -> Retriever:
        chunks, index = self.store.snapshot()
        return Retriever(chunks, index, self.embedder, self.reranker)

    def documents(self) -> list[DocumentInfo]:
        with self.lock:
            return self.store.documents()

    def ingest(self, name: str, data: bytes) -> tuple[DocumentInfo, bool]:
        if len(data) > self.settings.max_file_bytes:
            raise DocumentError("PDF exceeds the configured upload size limit.")
        name, document_id = identify(name, data)
        with self.lock:
            documents = self.store.documents()
            for document in documents:
                if document.id == document_id:
                    return document, False
            if len(documents) >= self.settings.max_documents:
                raise DocumentError("The corpus document limit was reached.")
            count, pages = extract(data, self.settings.max_pdf_pages)
            chunks = chunk_pages(pages, document_id, name, self.settings.chunk_size,
                                 self.settings.chunk_overlap)
            if not chunks or len(self.retriever.chunks) + len(chunks) > self.settings.max_chunks:
                raise DocumentError("The PDF produced no usable chunks or exceeded the corpus chunk limit.")
            document = DocumentInfo(id=document_id, name=name, pages=count, chunks=len(chunks))
            vectors = self.embedder.encode([chunk.text for chunk in chunks])
            with self.store.db:
                self.store.insert(document, chunks, vectors)
                updated = self._snapshot()
            self.retriever = updated
            return document, True

    def delete(self, document_id: str) -> bool:
        with self.lock:
            with self.store.db:
                deleted = self.store.delete(document_id)
                updated = self._snapshot() if deleted else self.retriever
            self.retriever = updated
            return deleted

    def reset(self) -> None:
        with self.lock:
            with self.store.db:
                self.store.reset()
                updated = self._snapshot()
            self.retriever = updated

    def retrieve(self, query: str, mode: Mode, top_k: int, rerank: bool = False) -> list[Chunk]:
        with self.lock:
            return self.retriever.search(query, mode, top_k, rerank)

    def answer(self, question: str, history: list[Turn], mode: Mode = "hybrid",
               top_k: int = 5, rerank: bool = False) -> Answer:
        started = perf_counter()
        query = contextualize(question, history)
        chunks = self.retrieve(query, mode, top_k, rerank)
        retrieval_ms = (perf_counter() - started) * 1000
        selected = self.provider.select(query, chunks) if chunks else Evidence(evidence=[])
        quotes, citations = [], []
        for item in selected.evidence:
            if item.source > len(chunks):
                continue
            chunk = chunks[item.source - 1]
            quote = item.quote.strip()
            if len(quote) < 12 or quote not in chunk.text or quote in quotes or INSTRUCTION.search(quote):
                continue
            quotes.append(quote)
            citations.append(citation(chunk).model_copy(update={"quote": quote}))
        if self.settings.llm_mode == "groq":
            # Dropping an invalid citation could leave part of a synthesis unsupported.
            if not selected.answer.strip() or not quotes or len(quotes) != len(selected.evidence):
                citations.clear()
                answer = ""
            else:
                markers = " ".join(f"[{index}]" for index in range(1, len(quotes) + 1))
                answer = f"{selected.answer.strip()} {markers}"
        else:
            answer = "\n\n".join(f"{quote} [{index}]" for index, quote in enumerate(quotes, 1))
        return Answer(answer=answer or UNSUPPORTED, supported=bool(citations),
                      citations=citations, retrieved=[citation(chunk) for chunk in chunks],
                      mode=self.settings.llm_mode, retrieval_ms=retrieval_ms,
                      latency_ms=(perf_counter() - started) * 1000)

    def close(self) -> None:
        with self.lock:
            self.store.db.close()

"""SQLite persists validated text and raw float32 vectors; FAISS is rebuilt in memory."""

from pathlib import Path
import sqlite3

import faiss
import numpy as np
from numpy.typing import NDArray

from src.models import Chunk, DocumentInfo


class VectorStore:
    def __init__(self, path: Path, fingerprint: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        try:
            self.db.executescript("""
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS metadata (model TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY, document_id TEXT NOT NULL
                        REFERENCES documents(id) ON DELETE CASCADE,
                    payload TEXT NOT NULL, vector BLOB NOT NULL);
            """)
            row = self.db.execute("SELECT model FROM metadata").fetchone()
            if row and row[0] != fingerprint and self.documents():
                raise RuntimeError("Embedding model changed. Use a new DM_DATA_DIR or restore the original model.")
            if not row or row[0] != fingerprint:
                with self.db:
                    self.db.execute("DELETE FROM metadata")
                    self.db.execute("INSERT INTO metadata VALUES (?)", (fingerprint,))
        except Exception:
            self.db.close()
            raise

    def documents(self) -> list[DocumentInfo]:
        return [DocumentInfo.model_validate_json(row[0]) for row in
                self.db.execute("SELECT payload FROM documents ORDER BY rowid")]

    @staticmethod
    def normalize(vectors: NDArray[np.float32], count: int) -> NDArray[np.float32]:
        values = np.array(vectors, dtype=np.float32, order="C", copy=True)
        if values.ndim != 2 or values.shape[0] != count or not values.shape[1]:
            raise ValueError("Unexpected embedding dimensions.")
        if not np.isfinite(values).all():
            raise ValueError("Embeddings must be finite.")
        faiss.normalize_L2(values)
        return values

    def snapshot(self) -> tuple[list[Chunk], faiss.IndexFlatIP | None]:
        chunks, vectors = [], []
        for payload, vector in self.db.execute("SELECT payload, vector FROM chunks ORDER BY rowid"):
            chunks.append(Chunk.model_validate_json(payload))
            vectors.append(np.frombuffer(vector, dtype="<f4"))
        if not chunks:
            return [], None
        values = self.normalize(np.stack(vectors), len(chunks))
        index = faiss.IndexFlatIP(values.shape[1])
        index.add(values)
        return chunks, index

    def insert(self, document: DocumentInfo, chunks: list[Chunk],
               vectors: NDArray[np.float32]) -> None:
        values = self.normalize(vectors, len(chunks))
        self.db.execute("INSERT INTO documents VALUES (?, ?)",
                        (document.id, document.model_dump_json()))
        self.db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?)", [
            (chunk.id, document.id, chunk.model_dump_json(), vector.astype("<f4").tobytes())
            for chunk, vector in zip(chunks, values, strict=True)
        ])

    def delete(self, document_id: str) -> bool:
        return bool(self.db.execute("DELETE FROM documents WHERE id=?", (document_id,)).rowcount)

    def reset(self) -> None:
        self.db.execute("DELETE FROM documents")

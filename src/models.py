"""Domain models shared by ingestion, retrieval, and the API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Mode = Literal["semantic", "bm25", "hybrid"]


class DocumentInfo(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: str
    name: str
    pages: int
    chunks: int


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: str
    document_id: str
    document: str
    page: int
    text: str


class Citation(BaseModel):
    chunk_id: str
    document: str
    page: int
    passage: str
    quote: str | None = None


class Turn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    answer: str = Field(max_length=6500)


class Answer(BaseModel):
    answer: str
    supported: bool
    citations: list[Citation]
    retrieved: list[Citation]
    mode: Literal["extractive", "groq"]
    retrieval_ms: float
    latency_ms: float

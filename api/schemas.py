"""Public request and response schemas."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from src.models import DocumentInfo, Mode, Turn

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Question
    mode: Mode = "hybrid"
    top_k: int = Field(5, ge=1, le=15)
    rerank: bool = False
    history: list[Turn] = Field(default_factory=list, max_length=8)


class UploadResult(BaseModel):
    filename: str
    status: Literal["indexed", "duplicate", "rejected"]
    document: DocumentInfo | None = None
    error: str | None = None

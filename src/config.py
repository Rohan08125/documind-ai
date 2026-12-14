"""Environment settings for a single DocuMind deployment."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DM_", env_file=".env", extra="ignore",
                                      hide_input_in_errors=True)

    data_dir: Path = Path("data")
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_revision: str | None = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    llm_mode: Literal["extractive", "groq"] = "extractive"
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"
    chunk_size: int = Field(700, ge=100, le=2000)
    chunk_overlap: int = Field(100, ge=0, le=500)
    max_file_bytes: int = Field(10 * 1024**2, gt=0, le=50 * 1024**2)
    max_pdf_pages: int = Field(200, ge=1, le=1000)
    max_documents: int = Field(50, ge=1, le=200)
    max_chunks: int = Field(20000, ge=1, le=100000)
    api_url: str = "http://127.0.0.1:8000"

    @model_validator(mode="after")
    def validate_configuration(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("Chunk overlap must be smaller than chunk size.")
        if self.llm_mode == "groq" and (
            not self.groq_api_key or not self.groq_api_key.get_secret_value().strip()
        ):
            raise ValueError("Set DM_GROQ_API_KEY for Groq mode.")
        return self

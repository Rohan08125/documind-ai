"""Normalize extracted text and split each page independently."""

import re
import unicodedata

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.models import Chunk


def chunk_pages(pages: list[tuple[int, str]], document_id: str, name: str,
                size: int, overlap: int) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    chunks = []
    for page, text in pages:
        text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"[^\S\n]+", " ", text.replace("\r", "\n"))
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        for position, passage in enumerate(splitter.split_text(text)):
            chunks.append(Chunk(id=f"{document_id}:{page}:{position}", document_id=document_id,
                                document=name, page=page, text=passage))
    return chunks

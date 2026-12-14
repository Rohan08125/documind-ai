"""Deterministic embeddings let API tests run without a model download."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pymupdf
import pytest

from src.config import Settings
from src.retriever import tokens


class TestEmbedder:
    __test__ = False
    fingerprint = "test-word-hash-v1"

    def encode(self, texts):
        vectors = np.zeros((len(texts), 128), dtype=np.float32)
        for row, text in enumerate(texts):
            for term in tokens(text):
                index = sha256(term.encode()).digest()[0] % 128
                vectors[row, index] += 1
        return vectors


@pytest.fixture
def embedder():
    return TestEmbedder()


@pytest.fixture
def settings(pytestconfig):
    scratch = pytestconfig.rootpath / ".runtime" / "tests"
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="corpus-", dir=scratch) as directory:
        yield Settings(_env_file=None, data_dir=Path(directory), llm_mode="extractive")


@pytest.fixture
def pdf():
    with pymupdf.open() as document:
        for text in ["The lab issues safety goggles at the reception desk.",
                     "Battery inspections take place every Thursday. The batteries are covered by a two-year warranty."]:
            page = document.new_page()
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 250), text)
        return document.tobytes()

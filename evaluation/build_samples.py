"""Create original sample PDFs from the versioned, human-readable corpus."""

import json
from pathlib import Path
import textwrap

import pymupdf

ROOT = Path(__file__).resolve().parents[1]


def build_samples(destination: Path, corpus_path: Path = ROOT / "evaluation/corpus.json") -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    corpus = json.loads(corpus_path.read_text(encoding="utf-8-sig"))
    paths = []
    for name, sections in corpus.items():
        path = destination / name
        with pymupdf.open() as document:
            document.set_metadata({"title": name.removesuffix(".pdf"), "author": "DocuMind AI"})
            for title, body in sections:
                page = document.new_page()
                page.insert_text((56, 80), title, fontsize=20)
                page.insert_text((56, 120), textwrap.fill(body, width=82), fontsize=11)
            document.save(path, deflate=True, no_new_id=True)
        paths.append(path)
    return paths


if __name__ == "__main__":
    for output in build_samples(ROOT / "sample_documents"):
        print(output.name)

# Code map

Follow the code in this order. Start with a user action and trace it across the files.

| User action | Source and entry point | What to watch |
| --- | --- | --- |
| Open the app | [app.py](../app.py) and [api/main.py](../api/main.py) | Streamlit holds session history. FastAPI owns the shared corpus and validates requests. |
| Upload a PDF | [rag_pipeline.py](../src/rag_pipeline.py) Pipeline.ingest | A hash detects duplicates. PDF extraction and page-based chunking happen before a transactional write. |
| Read and split pages | [document_loader.py](../src/document_loader.py), [text_processor.py](../src/text_processor.py) | Size and page limits bound uploads. Chunks preserve filenames and one-based pages. |
| Restart or delete | [vector_store.py](../src/vector_store.py) VectorStore.snapshot/delete | SQLite stores metadata and vectors. FAISS is rebuilt from them, and foreign-key deletion removes associated chunks. |
| Ask a question | [retriever.py](../src/retriever.py) Retriever.search | The selected method ranks candidates. RRF uses positions. The optional [cross-encoder](../src/reranker.py) reranks the shortlist. |
| Read the answer | [llm_provider.py](../src/llm_provider.py) and [rag_pipeline.py](../src/rag_pipeline.py) Pipeline.answer | Local selection is extractive. Groq may synthesize across quotes. The server checks source IDs and the exact text of each citation. |
| Reproduce metrics | [evaluate.py](../evaluation/evaluate.py) | Each mode uses the same corpus, embedding model, K and questions. Inspect per-question CSVs for failures. |
| Change configuration | [config.py](../src/config.py) and [.env.example](../.env.example) | Settings are validated at startup. Keep a real Groq key in an ignored local file or the process environment. |

The test suite uses in-memory PDF fixtures, small deterministic embeddings and mocked Groq requests. The evaluation uses the real local sentence embedder. See [tests](../tests).

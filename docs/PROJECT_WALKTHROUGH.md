# Project walkthrough

## Run the demo

1. Start FastAPI and Streamlit using the README commands. Keep local extractive mode selected.
2. Upload all four PDFs in sample_documents. Watch the indexing progress and inspect page and chunk counts.
3. Ask “How long is raw orchard telemetry retained?” Open the citation and verify field-operations.pdf, page 4, against the displayed quote.
4. Ask “What is the mass of the moon?” Verify that the app abstains.
5. Change the search method and compare retrieved passages. Use the benchmark to quantify the differences.
6. Restart the API and confirm the indexed documents are still listed. Delete a sample or reset the index from the document sidebar.

## Code tour

| Area | Files and responsibilities |
| --- | --- |
| UI | app.py calls the backend and renders upload progress, chat, source citations and document controls. |
| HTTP | api/main.py owns service lifespan, request budgets, logging, and routes. api/schemas.py validates query settings and upload results. |
| Configuration and data contracts | src/config.py loads environment settings. src/models.py defines the typed data shared across layers. |
| Ingestion | src/document_loader.py validates and extracts PDF text. src/text_processor.py performs page-scoped chunking. |
| Local models | src/embeddings.py wraps Sentence Transformers. src/reranker.py loads the optional cross-encoder on first use. |
| Index | src/vector_store.py persists text and float32 embeddings in SQLite and rebuilds the FAISS index. |
| Retrieval | src/retriever.py implements normalized inner-product search, BM25, RRF, and reranking. |
| Answers | src/rag_pipeline.py manages the corpus and verifies answer evidence. src/llm_provider.py implements local selection and the Groq adapter. |
| Benchmark | evaluation/build_samples.py renders source data into PDFs. evaluation/dataset.json labels evidence. evaluation/evaluate.py runs comparisons and writes results. |
| Verification and deployment | tests cover pipeline and API behavior, including mocked hosted responses. Docker Compose runs the backend and frontend as distinct services. |

## Two-minute interview presentation

I built DocuMind AI to answer questions across a collection of PDFs with citations a reader can check. I’ll upload a set of original sample manuals. The backend fingerprints each file, extracts text with page numbers, and uses LangChain to split the text within pages. A local Sentence Transformer converts each chunk into a vector. SQLite persists vectors and metadata so FAISS can rebuild its index at startup without repeating inference.

I’ll ask how long raw orchard telemetry is retained. The result is quoted from page four of the field operations manual. FAISS retrieves by semantic similarity, and BM25 retrieves by exact terms. Hybrid mode sums their reciprocal rank contributions. I can switch modes, change top-k, or enable a second-stage cross-encoder.

The default demo works without an API key. Groq can select evidence, and the server checks each source number and exact quote before displaying it. When I ask about the mass of the moon, the app says the manuals do not provide sufficient information.

I evaluated three retrieval modes on the same labelled PDF corpus and measured precision, recall, first relevant rank and latency. I scored the answer stage separately because finding a supporting page and extracting the right sentence are different problems. For a larger deployment I would benchmark approximate retrieval, move PDF parsing to an isolated worker, and build a held-out evaluation set with more complex and multi-source questions.

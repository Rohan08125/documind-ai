# Architecture

## Process boundaries

Streamlit owns ephemeral per-session chat state. FastAPI owns configuration, the document corpus and retrieval pipeline. The API accepts bounded client-supplied prior questions per request and can be called independently of the UI. The corpus is shared by every caller of that API instance.

## Data lifecycle

PDF bytes are read from a bounded upload and hashed with SHA-256. The backend extracts only the page text. Text blocks are reflowed and normalized, and LangChain recursively splits within each page. The application stores the original filename after sanitization, page numbers, chunk IDs and vectors. Original PDFs are transient.

A corpus change runs under one process lock. SQLite holds application-created JSON metadata and float32 vectors. Ingestion builds a replacement search snapshot inside the write transaction. If snapshot construction fails, SQLite rolls back. After a successful commit, the pipeline switches to the new snapshot. Deletion cascades to the document's chunks. The embedding fingerprint blocks mixing vectors from different configured models. Use one API worker per data directory.

## Query execution

The pipeline contextualizes simple referential follow-ups using the previous standalone question and generates a local query embedding for semantic or hybrid mode. FAISS scores normalized vectors with inner product. BM25 scores exact terms. RRF combines candidate ranks, and an optional cross-encoder scores the shortlisted pairs. The final chunks retain their page and document metadata.

The provider receives immutable retrieved passages. Local mode usually chooses one sentence by token overlap after light inflection normalization. Explicit price and duration questions require a matching value, and subject-wise marks questions use rows extracted from supported ruled tables. Groq mode requests a synthesis with exact supporting quotations. Explicit comparisons require evidence for both parts in local mode. Both providers filter recognizable instruction-like spans. The backend validates source IDs and exact quote inclusion. The backend builds citations from validated evidence. Groq synthesis is withheld if any required citation fails validation. In extractive mode the answer itself is source text. A deletion can complete while an already-started answer is being assembled from its prior search snapshot.

## Deployment and trust boundaries

The supplied deployment targets a private single-user workspace. Both services run as a non-root user in their containers. Use only the trusted application data directory for SQLite. PDF limits bound file bytes, page count, extracted text, document count, and total indexed chunks. PDF parsing uses native code in the API process. Internet-facing deployments need isolated extraction, authentication, tenancy, and request quotas. Groq mode transfers the question and retrieved source text to the hosted provider. Request logs include route, status, and duration.

## Performance envelope

Exact FAISS and BM25 search and snapshot rebuilds are appropriate for the small configured corpus. Build work grows with corpus size on each mutation. Benchmark independent users, sustained uploads, cold model startup, and approximate search before changing the storage or process model.

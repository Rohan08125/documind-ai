# DocuMind AI

[![Tests](https://github.com/Rohan08125/documind-ai/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Rohan08125/documind-ai/actions/workflows/ci.yml)

**Intelligent Document Retrieval and Question Answering System**

DocuMind AI lets you upload a collection of PDFs, ask questions in natural language, and verify each answer against a document page. It addresses a common problem with searching manuals and reports. Exact keywords can miss paraphrases, while a fluent generated answer can conceal missing evidence.

![DocuMind AI answering a question with a page citation and declining an unrelated question](assets/app-demo.png)

## Project highlights

- **Hybrid retrieval** combines FAISS semantic search and BM25 keyword search using reciprocal rank fusion, with optional cross-encoder reranking.
- **Page-level citations** identify the source PDF, page number, and supporting quotation.
- **Reproducible evaluation** compares semantic, BM25, and hybrid retrieval on 48 synthetic questions across two suites. Answer metrics measure local extractive mode.

- Index multiple PDFs with page-level text extraction, configurable overlapping chunks, duplicate detection, persistent vectors, and document deletion.
- Compare FAISS semantic search, BM25 keyword search, and reciprocal rank fusion. Adjust top-k and optionally rerank with a local cross-encoder.
- Ask follow-up questions, open cited pages and retrieved passages, and inspect query latency and candidate counts.
- Use the keyless extractive demo or configure Groq to synthesize an answer from evidence. The backend verifies quotations and abstains when it finds no valid evidence.
- Run the API and the Streamlit client independently or together with Docker Compose.

**Stack** · Python 3.11 · FastAPI · Pydantic · Streamlit · PyMuPDF · LangChain Text Splitters · Sentence Transformers · FAISS · rank-bm25 · SQLite · Groq · Pytest · Matplotlib · Docker

## Architecture

```mermaid
flowchart LR
    U[Streamlit chat and document controls] --> A[FastAPI]
    A --> P[PyMuPDF extraction]
    P --> C[LangChain page-scoped chunks]
    C --> E[Sentence Transformers]
    E --> D[(SQLite text and vectors)]
    D --> F[FAISS inner-product index]
    D --> B[BM25 lexical index]
    A --> Q[Question and recent turns]
    Q --> F
    Q --> B
    F --> R[Reciprocal rank fusion]
    B --> R
    R --> X[Optional cross-encoder]
    X --> G[Local extraction or Groq synthesis]
    G --> V[Quote verification and citations]
    V --> U
```

Ingestion fingerprints the PDF bytes, cleans extracted text, and applies recursive chunking within each page. SQLite commits normalized vectors and metadata together. The API rebuilds its in-memory FAISS and BM25 indexes from persisted data on startup. At query time, the selected retriever ranks candidates, optional cross-encoder reranking refines the shortlist, and the provider selects exact quotes. Hosted mode also generates a short synthesis. Responses carry the supporting quotes, their source names and page numbers, and all retrieved passages.

## Install locally

Use a 64-bit Python 3.11 environment. The pinned CPU PyTorch wheel and default embedding model require network access on first setup. Cached models can run locally with `HF_HUB_OFFLINE=1`. The default application requires no API subscription.

**Windows PowerShell**

Open PowerShell in your checkout folder, the directory containing app.py. Use that same folder in both terminals. For a fresh setup, run these commands. If `.venv` already exists and its Python runs, proceed to the startup commands.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --timeout 120 -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

In terminal 1, start the backend.

```powershell
if (Test-Path -LiteralPath '.runtime\huggingface') { $env:HF_HOME = Join-Path $PWD '.runtime\huggingface' }
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In terminal 2, start the client.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1
```

If PowerShell cannot find the virtual environment, run Get-Location and confirm that the current directory is your checkout.

**Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --timeout 120 -r requirements.txt
python -m pip check
test -f .env || cp .env.example .env
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In terminal 2, run `.venv/bin/python -m streamlit run app.py --server.address=127.0.0.1`.

Open [DocuMind AI](http://127.0.0.1:8501). Upload the PDFs in [sample_documents](sample_documents), then ask “How long is raw orchard telemetry retained?” The source is field-operations.pdf, page 4. To see abstention, ask “What is the mass of the moon?”

## Citation detail

The screenshots were captured from a running FastAPI and Streamlit instance with the four public sample PDFs.

![Expanded citation showing the supporting passage from field-operations.pdf page 4](assets/app-citation.png)

## Environment configuration

Settings come from process variables and then `.env`. Keep provider keys in the environment or an ignored local `.env`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `DM_DATA_DIR` | `data` | Directory containing the SQLite corpus |
| `DM_API_URL` | `http://127.0.0.1:8000` | Backend URL used by Streamlit |
| `DM_LLM_MODE` | `extractive` | Keyless local matching or `groq` |
| `DM_GROQ_API_KEY` | empty | Groq credential, required in Groq mode |
| `DM_GROQ_MODEL` | `openai/gpt-oss-120b` | Groq model supporting JSON output |
| `DM_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | CPU embedding model ID or local directory |
| `DM_EMBEDDING_REVISION` | pinned MiniLM revision | Set the matching revision when changing embedding models |
| `DM_RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L6-v2` | Optional cross-encoder |
| `DM_CHUNK_SIZE`, `DM_CHUNK_OVERLAP` | `700`, `100` | Character budgets for new chunks |
| `DM_MAX_FILE_BYTES`, `DM_MAX_PDF_PAGES` | `10485760`, `200` | Upload bounds |
| `DM_MAX_DOCUMENTS`, `DM_MAX_CHUNKS` | `50`, `20000` | Corpus bounds |

Changing chunking affects new documents. Reset and re-upload to apply it to the whole corpus. Changing the embedding model or revision requires a fresh data directory or an empty corpus. Groq mode sends the question and retrieved text to Groq.

### Enable hosted answers

Copy `.env.example` to `.env` if needed. In your local `.env`, set `DM_GROQ_API_KEY` to your Groq API key, set `DM_LLM_MODE=groq`, and optionally change `DM_GROQ_MODEL`. Restart FastAPI and check that `/health` reports `groq`. To verify the hosted provider with an isolated public-only corpus, run `python -m evaluation.verify_groq`. It checks factual, multi-document, follow-up, unsupported and embedded-instruction cases. A live key was unavailable during this audit.

## Docker Compose

```bash
docker compose up --build
```

Access the same localhost ports as above. Compose uses one backend worker and keeps the corpus and model cache in named volumes. `docker compose down` stops the services and retains the volumes. Set the Groq variables in `.env` before starting Compose if using hosted evidence selection.

## API

Interactive Swagger UI is available at [localhost:8000/docs](http://127.0.0.1:8000/docs).

| Method | Path | Behavior |
| --- | --- | --- |
| GET | `/health` | Process status, answer mode, and per-file upload limit |
| POST | `/documents` | Up to eight PDF parts named `files`, with an indexed, duplicate or rejected result per file |
| GET | `/documents` | Document ID, name, pages and chunk count |
| POST | `/ask` | Answer with support status, citations, retrieved chunks and timings |
| DELETE | `/documents/{document_id}` | Remove one indexed document and its chunks |
| DELETE | `/index` | Remove all indexed records |

Clients should send Content-Length for POST requests. The ask request accepts `question`, `mode`, `top_k` (1–15), `rerank`, and up to eight prior `history` turns containing `question` and `answer`. See Swagger for the complete schema.

```bash
curl -F "files=@sample_documents/field-operations.pdf;type=application/pdf" http://127.0.0.1:8000/documents
curl -H "Content-Type: application/json" -d '{"question":"How long is raw orchard telemetry retained?","mode":"hybrid","top_k":3}' http://127.0.0.1:8000/ask
```

On Windows, use `curl.exe` for the upload and `Invoke-RestMethod -Method Post -ContentType application/json -Uri http://127.0.0.1:8000/ask -Body (@{question='How long is raw orchard telemetry retained?'; mode='hybrid'; top_k=3} | ConvertTo-Json)` for the question.

## Tests and evaluation

Run these commands with the virtual environment activated, or replace `python` with `.\.venv\Scripts\python.exe` on Windows.

```bash
python -m pytest -q -p no:cacheprovider
python -m evaluation.build_samples
python -m evaluation.evaluate --k 3 --repeats 3
python -m evaluation.evaluate --suite challenge --k 3 --repeats 3
```

The benchmark builds a fresh index from four original fictional manuals and runs all three retrieval modes on the same 22 questions. Seventeen have labelled support and five are unanswerable. Each evidence label records an exact text fragment, PDF name, and page. One question requires two supporting sources. All modes use the same CPU embedder and chunk settings with reranking disabled. The independent challenge suite uses four different fictional PDFs and 26 new questions. It includes paraphrases, four multi-document questions, a follow-up, two ambiguous questions expected to abstain, and six unanswerable questions.

**Retrieval** metrics are macro-averaged across answerable questions. Precision@K divides the number of credited ranks by K even if fewer ranks were returned. Recall@K counts distinct supporting labels recovered. MRR@K averages the reciprocal first relevant rank. Hit rate@K measures whether at least one supporting label was found. Repeated overlapping chunks receive credit only once per label.

**Answer assessment** runs the local extractive provider. Citation correctness is the fraction of emitted citations on answerable questions whose selected quotation contains labelled evidence at the expected document and page. Coverage is the fraction of answerable questions that produced a quote. All-evidence coverage requires a cited quote for every labelled fragment. Unsupported-answer rate counts responses issued for ambiguous or unanswerable questions. Its complement is abstention. Warm in-process retrieval and response latencies average across all questions and three repetitions. Startup, model download, indexing, HTTP, and browser rendering are outside the latency measurement.

### Measured results at K=3

Windows CPU, Python 3.11.14, two PyTorch threads, 16 chunks, three warm repetitions.

| Mode | Precision@3 | Recall@3 | MRR@3 | Hit rate@3 | Retrieval (ms) | Response (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Semantic | 0.353 | 1.000 | 0.971 | 1.000 | 239.46 | 240.32 |
| BM25 | 0.314 | 0.882 | 0.882 | 0.882 | 0.53 | 1.31 |
| Hybrid | 0.353 | 1.000 | 0.961 | 1.000 | 77.08 | 77.88 |

Semantic and hybrid both recovered all labelled support in the top three. Semantic ranked the first supporting passage slightly higher on average. BM25 was faster and missed two answerable questions.

| Mode | Correct citations | Answerable coverage | Unanswerable abstentions |
| --- | ---: | ---: | ---: |
| Semantic | 13/13 | 12/17 | 5/5 |
| BM25 | 13/13 | 12/17 | 5/5 |
| Hybrid | 13/13 | 12/17 | 5/5 |

Each mode answered 12 of 17 answerable questions and declined all five unanswerable questions. The number of questions with citations for every required passage rose from 11 to 12. On the independent suite, each mode answered 12 of 18, all 12 answers cited every required passage, and two of eight unsupported questions still got an answer. See the [release report](docs/FINAL_RELEASE_REPORT.md) for per-mode metrics and errors.

![Measured retrieval quality and latency](evaluation/results/comparison.png)

The [challenge chart](evaluation/results/challenge/comparison.png) uses the same scoring rules. Results are written to [summary.csv](evaluation/results/summary.csv), [per_question.csv](evaluation/results/per_question.csv), [results.json](evaluation/results/results.json), and [comparison.png](evaluation/results/comparison.png).

## Local validation

Pytest passed all 20 tests in both the working environment and a fresh Windows Python 3.11 installation. The fresh installation also passed `pip check`. Test databases use isolated directories under `.runtime/tests` and are cleaned up after each test. The Windows smoke test started FastAPI and Streamlit, indexed all four sample PDFs, verified the page 4 citation and abstention, and exercised chat rendering. A separate check verified cross-encoder reranking on the persisted corpus. Docker was unavailable on the validation machine.

## Known limitations and future improvements

- Both corpora are small and synthetic. Treat the scores as reproducible smoke benchmarks. Initial startup or the first semantic request may spend time loading the CPU model. The reported benchmark latencies are warm measurements.
- Local answer selection usually returns one sentence using lexical overlap with light inflection normalization. Explicit price and duration questions require matching evidence of that type. It can also quote subject totals from ruled PDF marksheets with a labelled total column. Previously indexed marksheets need to be removed and uploaded again to extract their rows. Explicit two-part questions require both parts to have matching evidence among the retrieved passages. Groq can synthesize a response and cite up to three quotes. Exact quote validation confirms provenance. Semantic support still depends on model and selector quality.
- Follow-up resolution uses simple reference cues. Compound and ambiguous questions can require manual rephrasing.
- Scanned PDFs require OCR before ingestion. Complex tables, equations and multi-column layouts may extract poorly.
- The single-user API shares a corpus and has no authentication. Long-term changes for broader deployment include authenticated tenancy, isolated PDF parsing, operational quotas, and approximate search evaluated against the exact index.
- Groq calls are covered by mocked tests. Live hosted answers were unverified during the release audit because no API key was available. Docker startup and managed hosting also remain unverified.

## Technical documentation

- [Beginner guide and exercises](docs/BEGINNER_GUIDE.md)
- [Code map](docs/CODE_MAP.md)
- [Final technical release report](docs/FINAL_RELEASE_REPORT.md)
- [Architecture](docs/ARCHITECTURE.md)

**GitHub description** · Multi-PDF question answering with page citations, local embeddings, FAISS and BM25 hybrid retrieval, and reproducible RAG evaluation.

**Suggested topics** · `rag` `retrieval-augmented-generation` `hybrid-search` `faiss` `bm25` `sentence-transformers` `langchain` `fastapi` `streamlit` `llm-evaluation` `document-qa` `python`

### Source release

From the checkout, use `git add --dry-run .` to review what would be staged. The public source release includes the four original sample PDFs, sample-only screenshots, benchmark outputs, source code, docs, and CI. Git ignores local credentials, environments, indexes, scratch files, and other PDFs.

## References and license

AI tools assisted with implementation, documentation, and review. The benchmark figures come from recorded runs, and the screenshots show the running application.

Project code and the sample manuals were authored for this repository. External components retain their upstream licenses. The default models have their own model cards and terms.

PyMuPDF is available under AGPLv3 and commercial terms. Review the dependency terms before distributing a bundled application or container image. [PyMuPDF licensing](https://pymupdf.io/licensing)

- [FAISS installation and platform support](https://github.com/facebookresearch/faiss/blob/main/INSTALL.md)
- [LangChain Text Splitters](https://pypi.org/project/langchain-text-splitters/)
- [MiniLM sentence embedding model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [MS MARCO cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)
- [BM25 implementation](https://github.com/dorianbrown/rank_bm25)
- [Reciprocal rank fusion paper](https://doi.org/10.1145/1571941.1572114)
- [Groq GPT-OSS 120B model card](https://console.groq.com/docs/model/openai/gpt-oss-120b)
- [Groq API reference](https://console.groq.com/docs/api-reference)

Project license · [MIT](LICENSE).


# Final release report

DocuMind AI is a local single-user portfolio application. The source release includes the code, public sample PDFs, screenshots and measured evaluation artifacts.

## Changes

- Preserved the upload, chunking, embedding, FAISS, BM25, fusion and optional reranking stages. Reused tokenized chunks when initializing BM25.
- Added explicit two-part evidence selection, focused follow-up matching, and abstention when top-scoring documents present conflicting prices or durations.
- Added heuristic filtering of obvious instruction-like text. Groq now requests a synthesized answer and validates every supplied quote before displaying it.
- Added a separate 26-question suite generated from four new fictional source documents, regression checks, and beginner-friendly learning materials.

## Measured extractive evaluation

The 22-question original suite is unchanged. The challenge suite has 18 answerable and eight unsupported items, including two ambiguous questions. Its questions and PDFs were set before changing the answer selector. Both phases used identical labels, K=3, MiniLM embeddings, two CPU threads, no cross-encoder reranking and three warm repetitions. Figures are in-process. System load varies, so timing differences between runs should not be interpreted as speedups.

| Suite | Mode | Precision@3 b→a | Recall@3 b→a | MRR@3 b→a | Retrieval ms b→a | Response ms b→a |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Semantic | 0.353 → 0.353 | 1.000 → 1.000 | 0.971 → 0.971 | 164.44 → 239.46 | 166.42 → 240.32 |
| Original | BM25 | 0.314 → 0.314 | 0.882 → 0.882 | 0.882 → 0.882 | 1.10 → 0.53 | 2.14 → 1.31 |
| Original | Hybrid | 0.353 → 0.353 | 1.000 → 1.000 | 0.961 → 0.961 | 275.37 → 77.08 | 276.51 → 77.88 |
| Challenge | Semantic | 0.407 → 0.407 | 1.000 → 1.000 | 1.000 → 1.000 | 142.69 → 90.82 | 143.55 → 91.85 |
| Challenge | BM25 | 0.389 → 0.389 | 0.944 → 0.944 | 0.944 → 0.944 | 1.10 → 0.53 | 2.24 → 1.54 |
| Challenge | Hybrid | 0.407 → 0.407 | 1.000 → 1.000 | 0.972 → 0.972 | 121.45 → 160.14 | 122.39 → 161.33 |

| Suite | Mode | Answered b→a | All required evidence cited b→a | Correct emitted citations b→a | Unsupported answered b→a |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | Semantic | 12/17 → 12/17 | 11/17 → 12/17 | 12/12 → 13/13 | 0/5 → 0/5 |
| Original | BM25 | 12/17 → 12/17 | 11/17 → 12/17 | 12/12 → 13/13 | 0/5 → 0/5 |
| Original | Hybrid | 12/17 → 12/17 | 11/17 → 12/17 | 12/12 → 13/13 | 0/5 → 0/5 |
| Challenge | Semantic | 11/18 → 12/18 | 9/18 → 12/18 | 11/11 → 15/15 | 3/8 → 2/8 |
| Challenge | BM25 | 11/18 → 12/18 | 9/18 → 12/18 | 11/11 → 15/15 | 3/8 → 2/8 |
| Challenge | Hybrid | 11/18 → 12/18 | 9/18 → 12/18 | 11/11 → 15/15 | 3/8 → 2/8 |

Before means the implementation at the start of this audit, which already answered 12 of 17 original questions. Raw coverage stayed flat on the original suite and rose from 11 to 12 of 18 on the challenge suite. Completeness improved on both suites. Semantic ranked the first relevant result higher on the challenge suite than hybrid, and BM25 was faster on this small index. Two challenge items still received an unsupported response. The selector quoted the pier badge issuance location for a lost-badge penalty question and provided the clinic reception desk for a question about mobile app rescheduling. These are topic matches without evidence for the requested claim. The per-question records preserve these failures.

- [Original baseline](../evaluation/results/baseline/original/results.json) and [final results](../evaluation/results/results.json)
- [Challenge baseline](../evaluation/results/baseline/challenge/results.json) and [final results](../evaluation/results/challenge/results.json)
- [Original chart](../evaluation/results/comparison.png) and [challenge chart](../evaluation/results/challenge/comparison.png)

## Verification and limitations

- Windows automated suite passed 20 tests with one upstream deprecation warning. Tests cover PDF ingestion, duplicates, validation, deletion, reset, persistence, follow-ups, multi-part selection, citation validation and mocked Groq responses.
- A browser smoke test ran FastAPI and Streamlit with an isolated index of hash-verified public samples. The [demo](../assets/app-demo.png) and [expanded citation](../assets/app-citation.png) show the page 4 evidence and an unsupported question.
- A separate API check deleted a document from a copy of the real sample index, restarted the service, and confirmed the document and its chunks were gone.
- The real cross-encoder preserved the page 4 citation for the raw telemetry question. A follow-up about aggregated telemetry returned three years from the same page.
- A clean copy of the public release files installed successfully on Windows with Python 3.11 and an updated pip after retrying an interrupted CPU PyTorch download. `pip check` found no broken requirements and all 20 tests passed in the fresh environment.
- Docker CLI was unavailable, so container startup remains unverified.
- Live Groq is pending because a local API key was unavailable. In an ignored .env, set DM_GROQ_API_KEY to a valid key and DM_LLM_MODE=groq. Leave DM_GROQ_MODEL at openai/gpt-oss-120b or set a supported JSON-mode model. Restart FastAPI. Run `python -m evaluation.verify_groq` for five isolated public-fixture checks. Hosted answers and retrieval context leave the local machine in this mode.
- Exact quotes establish provenance. The server does not independently prove that a generated claim follows from a quote. Pattern filtering only mitigates obvious injected instructions. The local selector misses synonyms, implicit multi-hop reasoning, and ambiguities when competing evidence is absent or ranks lower.
- The benchmarks are small, synthetic and English-only. Scanned PDFs need OCR, complex layouts can extract poorly, and the API has a shared private corpus without authentication.

## Start from the checkout

For a fresh Windows environment, open PowerShell in the checkout folder and run the following.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --timeout 120 -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Start the API in terminal 1.

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Start the UI in terminal 2.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501
```

On Linux, create the environment with python3.11 -m venv .venv and use .venv/bin/python for the commands above. Open the [app](http://127.0.0.1:8501) and [API docs](http://127.0.0.1:8000/docs). See the [demo sequence](PROJECT_PITCH.md).

## Verified resume bullets

- Built a Python RAG app with FastAPI and Streamlit for multi-PDF Q&A. Implemented page-cited evidence, persistent SQLite and FAISS retrieval, duplicate detection, and document deletion.
- Benchmarked three retrieval modes across 48 labelled questions and improved full evidence coverage on an independent 26-question suite from 9/18 to 12/18, while reducing unsupported responses from 3/8 to 2/8 across all modes.

## GitHub release checklist

- [x] Portable setup, feature documentation, tests and public-only example assets.
- [x] Regenerated original and independent challenge reports with actual per-question outputs.
- [x] Checked publishable paths for secrets, private PDFs, environments, caches and temporary data.
- [x] Verified a fresh Windows installation and reran the complete test suite there.
- [ ] Complete optional live Groq and Docker smoke checks when those are available.
- [ ] Review git add --dry-run . and create the first commit and GitHub release when ready.

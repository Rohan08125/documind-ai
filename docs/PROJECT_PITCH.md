# Project pitch and reproducible demo

## Two-minute explanation

I built DocuMind AI, a question-answering app for uploaded PDFs. I wanted each answer to lead back to evidence someone could inspect. When a file is uploaded, PyMuPDF extracts its pages and the app assigns each passage a page number. A content hash catches duplicate uploads. Sentence Transformers embeds the passages, and SQLite stores the vectors so the app can rebuild its FAISS index after a restart.

The app offers three search methods. Semantic search uses the direction of an embedding to find related passages. BM25 looks for matching words and rewards uncommon ones. Hybrid search combines the two ranked lists with reciprocal rank fusion. An optional cross-encoder reads the shortlisted passages together with the question and gives them a second relevance score.

In the demo, I ask how long raw orchard telemetry is retained. The app says 180 days and cites page four of the field operations PDF. Then I ask about the mass of the moon. The app says its indexed evidence is insufficient. The local mode selects source text. Groq mode can compose an answer from evidence, and the server verifies the quoted citations against the retrieved text.

I evaluated all three retrieval modes on the same corpora and scored retrieval and answering separately. The original benchmark is small. The second suite includes different PDFs, multi-document comparisons, paraphrases, ambiguity and missing information. Good retrieval can still leave an answer unsupported or incomplete. I use citation coverage and the unsupported-answer rate to show those cases.

## Repeat the demonstration

1. Start FastAPI and Streamlit as shown in the [README](../README.md). Use an empty scratch data directory and default extractive mode.
2. Upload the four public PDFs in [sample_documents](../sample_documents). Upload one again and observe the duplicate result.
3. Ask **How long is raw orchard telemetry retained?** and expand the citation. Verify **180 days** against **field-operations.pdf, page 4**.
4. Ask **What about the aggregated telemetry?** in the same chat. Verify **three years** from the same page.
5. Ask **What is the mass of the moon?** and observe the abstention.
6. Switch among Semantic, BM25 and Hybrid. Compare **All retrieved passages** at the same top-K. Try reranking after the cross-encoder has downloaded.
7. Restart the API with the same scratch directory. Verify the documents persist, remove one PDF and verify it disappears from the list.
8. Reproduce the independent suite with `python -m evaluation.evaluate --suite challenge --k 3 --repeats 3`. Explain a result from [the release report](FINAL_RELEASE_REPORT.md).

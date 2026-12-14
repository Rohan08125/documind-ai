# DocuMind AI interview guide

### 1. What problem does RAG solve?

It supplies relevant, current corpus text at inference time and gives the reader a way to inspect provenance. Model weights stay fixed when PDFs change.

### 2. What is the ingestion pipeline?

Validate the PDF, hash its bytes, extract each page, clean and recursively split the text, encode chunks, then commit metadata and vectors in SQLite.

### 3. What is an embedding?

A learned fixed-length numerical representation of text. Related meaning often corresponds to proximity, subject to model and domain.

### 4. How does MiniLM represent each passage?

The Sentence Transformers pipeline tokenizes the passage, runs a transformer encoder, pools token representations, and produces a 384-dimensional sentence embedding for the default model.

### 5. What is cosine similarity?

It is the dot product divided by the product of the two vector norms. L2-normalized vectors have unit norm, so cosine similarity reduces to their dot product.

### 6. Why use FAISS IndexFlatIP?

It performs exact inner-product search with a simple index. The index stores all vectors and scans them, which is an appropriate tradeoff for the bounded demo corpus.

### 7. How would you scale semantic retrieval?

Benchmark HNSW or an IVF index against exact search, then choose a configuration based on recall, build cost, memory, and p95 latency.

### 8. Why keep page boundaries?

Each chunk then maps to exactly one one-based PDF page, which makes citations directly navigable.

### 9. Why use recursive chunking?

It prefers natural separators such as paragraphs and lines and uses smaller separators when text exceeds the size budget.

### 10. What does overlap achieve?

It can preserve context when a sentence or topic straddles a boundary. More overlap adds redundant vectors and can crowd a ranking.

### 11. Why is character length an imperfect token budget?

Token count varies by language and text structure. Longer inputs can still be truncated by the encoder, so a tokenizer-based splitter would better enforce an embedding limit.

### 12. How does duplicate detection work?

SHA-256 fingerprints the original PDF bytes. An identical upload shares the existing record even when the filename changes.

### 13. What does BM25 model?

BM25 combines inverse document frequency, saturating term frequency, and length normalization to rank lexical matches.

### 14. What examples favor BM25?

Rare identifiers such as CS-41 and literal product codes often benefit from exact lexical matching.

### 15. What examples favor dense search?

Paraphrases can share meaning with a passage even when their literal tokens differ.

### 16. What is reciprocal rank fusion?

Each ranked list contributes 1/(c + rank) to each candidate. DocuMind sums contributions with c=60 and uses ranks directly.

### 17. Why fuse ranks?

BM25 scores and cosine similarities have different scales. Fusion compares positions without calibrating the raw scores.

### 18. What does top-k control?

It bounds the final returned chunk count. A larger k can increase coverage and also increase distraction and provider payload size.

### 19. What is a cross-encoder?

It jointly encodes a question and one passage to score relevance. DocuMind applies it after candidate retrieval because joint inference costs more per candidate.

### 20. How do follow-ups work?

The client includes recent turns. The server adds a preceding standalone question to turns with referential wording. Ambiguous topic shifts can still fail.

### 21. What does Groq contribute?

A large language model predicts text conditioned on its input. Groq hosts the configured model, which uses the retrieved context to produce a short synthesis and exact supporting quotes. The server checks quote provenance. See [the provider](../src/llm_provider.py).

### 22. How does local extractive mode work?

It ranks source sentences using content-word overlap. Explicit price and duration questions need a value of the right type, and explicit comparisons require evidence for both parts. See [the answer selector](../src/llm_provider.py).

### 23. What triggers abstention?

An empty corpus, missing matching evidence, or invalid model-selected quotes yields the standard insufficient-information response.

### 24. Why can grounded output still be wrong?

A genuine quotation can be irrelevant, misleading, out of date, or isolated from a qualifying sentence. Provenance and relevance need distinct checks.

### 25. How do you mitigate document prompt injection?

Documents are untrusted data. The app drops obvious instruction spans, separately supplies the information request and structured passages, gives the hosted model no tools, and requires verified quotations. The heuristic cannot detect every injection. Start with [the answer provider](../src/llm_provider.py).

### 26. Where do citations come from?

The server resolves each source number against the query's retrieved chunks and validates the exact quote. A generated synthesis is rejected if any supplied citation fails validation. See [Pipeline.answer](../src/rag_pipeline.py).

### 27. Why avoid FAISS or pickle imports from users?

User-supplied serialized index data expands the parser and deserialization surface. This app builds FAISS in memory from application-managed float32 vectors.

### 28. Why store vectors in SQLite?

It supports atomic updates that couple text, vectors, and metadata. Restart can rebuild the search index without re-embedding the corpus.

### 29. How do concurrent requests interact?

One pipeline lock serializes corpus changes and retrieval in the single API worker. Generation runs after the search lock is released, using an immutable candidate list.

### 30. How are API requests validated?

Pydantic enforces bounded question, history, mode, and k. The upload route checks request size, file length and type, signature, PDF readability, and corpus limits.

### 31. How do you test a hosted provider offline?

Mock its HTTP response and verify that valid, fabricated, malformed, and out-of-range selections produce the expected API behavior.

### 32. How do precision and recall differ?

Precision@K credits relevant ranks divided by K. Recall@K credits distinct recovered support labels divided by the number of labels.

### 33. What do MRR and hit rate measure?

MRR averages the reciprocal first relevant rank, with misses contributing zero. Hit rate is the fraction of answerable questions with any relevant hit in the first K ranks.

### 34. How is citation correctness scored?

An emitted citation on an answerable question must match a labelled filename, one-based page, and expected evidence text found in the selected quote.

### 35. Why report answer evaluation separately?

Retrieval can find the right page and the answer stage can still select the wrong sentence. Coverage, citation correctness, and abstention reveal that difference.

### 36. What does end-to-end latency include?

The benchmark times the warm in-process pipeline from question handling through citations and response creation. HTTP, UI rendering, and first model load are outside that timing.

### 37. How is the app deployed?

Compose runs a single FastAPI worker and a Streamlit service. SQLite and model cache use named volumes, and host ports bind to localhost.

### 38. What would you add before a shared deployment?

Add authentication, per-user corpus isolation, a sandboxed extraction worker, request quotas, TLS, and operational monitoring. Then load-test the whole service.


### 39. Why score all-evidence coverage?

A two-source question may get a correct quote for one part and no quote for the other. Counting the response as answered masks that gap. All-evidence coverage checks that every labelled fragment appears in the emitted citations. See [the evaluator](../evaluation/evaluate.py).

### 40. Why add a second corpus?

A separate set of documents and questions makes it harder to mistake performance on one set of wording for general capability. The challenge set includes ambiguity, paraphrases and multi-document questions. It is still small and synthetic. Review [the dataset](../evaluation/challenge_dataset.json) and [release report](FINAL_RELEASE_REPORT.md).

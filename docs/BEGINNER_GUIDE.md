# Learn DocuMind AI by running it

DocuMind answers questions about indexed PDFs. Retrieval-augmented generation (RAG) puts a search step before answering. The app first retrieves passages and then uses them as evidence. The default mode runs locally and quotes evidence. The optional Groq mode writes a synthesis with verified source quotations.

## Follow one question through the app

1. Upload the public sample PDFs. [Document loading](../src/document_loader.py) hashes the file and extracts text with its one-based page number. [Chunking](../src/text_processor.py) splits long pages at natural separators where possible and overlaps adjacent chunks. Overlap helps preserve information near a boundary.
2. Ask **How long is raw orchard telemetry retained?** [Embeddings](../src/embeddings.py) turn text into fixed-size vectors. In a toy two-dimensional example, a query vector [1, 0] is closer in direction to [0.8, 0.6] than to [0, 1]. All three have unit length. Their dot products with the query are 0.8 and 0, which are also their cosine similarities.
3. [Vector storage](../src/vector_store.py) saves chunks and vectors in SQLite. On startup FAISS rebuilds an exact inner-product index from those vectors. Semantic search can match related wording. BM25 instead rewards rare matching words and normalizes for passage length. It can be particularly useful for an identifier such as C12.
4. [Retrieval](../src/retriever.py) implements reciprocal rank fusion. A passage at ranks 1 and 3 gets 1/61 plus 1/63. A passage at rank 1 in only one list gets 1/61. This lets the two searches vote without comparing their raw scores. Optional [reranking](../src/reranker.py) reads each query and candidate passage together for a more expensive relevance score.
5. [Answer selection](../src/llm_provider.py) checks the retrieved sentences against the question. A large language model (LLM) can compose a response in Groq mode after reading the retrieved context. [The pipeline](../src/rag_pipeline.py) checks that each quoted citation actually exists in its assigned chunk. The demo answer cites **field-operations.pdf, page 4** and says **180 days**.

## Read the evaluation

If three returned passages contain one relevant passage, Precision@3 is 1/3. If the question needs two evidence passages and you find one, Recall@3 is 1/2. When the first relevant passage ranks second, reciprocal rank is 1/2. MRR averages that number over answerable questions. Answer coverage counts how often the app tried to answer. All-evidence coverage requires a citation for every labelled supporting fragment. Citation correctness checks emitted citations against those labels. Unsupported-answer rate counts answers emitted for questions intentionally marked unclear or unsupported. See [the evaluation runner](../evaluation/evaluate.py).

## Five practical exercises

1. Change `DM_CHUNK_SIZE` in a disposable index and re-upload samples. Compare chunk count and retrieval results for the same question. Restore the original setting afterwards.
2. In [retriever.py](../src/retriever.py), call `reciprocal_rank_fusion([0, 2], [2, 1])` in a Python shell. Compute the three sums by hand, then test a smaller fusion constant.
3. Add a fictional identifier to a copy of the sample corpus. Query it in BM25 and semantic modes. Record which ranks the exact match sooner and why.
4. Write a miniature two-source price question in [test_answer_selection.py](../tests/test_answer_selection.py). Remove one source and check that the comparison abstains.
5. Add a new unsupported question to a scratch copy of the challenge dataset with an empty support list. Predict whether the selector will abstain, run the benchmark and inspect the returned passages. Explain the observed error before changing the heuristic.

Continue with the [code map](CODE_MAP.md), then try the public sample questions in the [README](../README.md#install-locally).

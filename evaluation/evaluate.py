"""Reproduce a retrieval comparison and a separate local answer assessment."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from statistics import mean
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from evaluation.build_samples import ROOT, build_samples
from src.config import Settings
from src.models import Citation, Mode, Turn
from src.rag_pipeline import Pipeline, citation

MODES: tuple[Mode, ...] = ("semantic", "bm25", "hybrid")


def matches(source: Citation, label: dict) -> bool:
    return (
        (source.document, source.page) == (label["document"], label["page"])
        and label["contains"].casefold() in " ".join(source.passage.casefold().split())
    )


def retrieval_metrics(results: list[Citation], labels: list[dict], k: int) -> dict:
    if not labels:
        return dict.fromkeys(("precision", "recall", "mrr", "hit_rate"))
    # Overlapping chunks may contain the same evidence. Credit its first occurrence.
    matched: set[int] = set()
    ranks = []
    for rank, source in enumerate(results[:k], 1):
        found = {index for index, label in enumerate(labels) if matches(source, label)}
        if found - matched:
            ranks.append(rank)
        matched.update(found)
    return {"precision": len(ranks) / k, "recall": len(matched) / len(labels),
            "mrr": 1 / ranks[0] if ranks else 0.0, "hit_rate": float(bool(ranks))}


def run(k: int, repeats: int, suite: str = "original") -> tuple[dict, list[dict], list[dict]]:
    settings = Settings(_env_file=None, llm_mode="extractive",
                        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
                        embedding_revision="c9745ed1d9f207416be6d2e6f8de32d1f16199bf",
                        chunk_size=700, chunk_overlap=100)
    prefix = "challenge_" if suite == "challenge" else ""
    dataset = json.loads((ROOT / f"evaluation/{prefix}dataset.json").read_text(encoding="utf-8-sig"))
    corpus = ROOT / f"evaluation/{prefix}corpus.json"
    torch.set_num_threads(2)
    rows, summary = [], []
    scratch = ROOT / ".runtime"
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="eval-", dir=scratch) as directory:
        root = Path(directory)
        pipeline = Pipeline(settings.model_copy(update={"data_dir": root / "index"}))
        try:
            for pdf in sorted(build_samples(root / "pdfs", corpus)):
                pipeline.ingest(pdf.name, pdf.read_bytes())
            indexed = [citation(chunk) for chunk in pipeline.retriever.chunks]
            for item in dataset:
                for label in item["support"]:
                    if not any(matches(source, label) for source in indexed):
                        raise ValueError(f"Ground truth not found for {item['id']}: {label}")
            for mode in MODES:
                pipeline.answer("warm up retrieval", [], mode, k)
                for item in dataset:
                    question, labels = item["question"], item["support"]
                    history = [Turn.model_validate(turn) for turn in item.get("history", [])]
                    runs = [pipeline.answer(question, history, mode, k) for _ in range(repeats)]
                    result = runs[0]
                    per_citation = [
                        {index for index, label in enumerate(labels)
                         if matches(source, label) and source.quote is not None
                         and label["contains"].casefold() in " ".join(source.quote.casefold().split())}
                        for source in result.citations
                    ]
                    covered = set().union(*per_citation)
                    rows.append({"mode": mode, "id": item["id"], "question": question,
                                 "answerable": bool(labels),
                                 "kind": item.get("kind", "multi-passage" if len(labels) > 1 else
                                                  "factual" if labels else "unanswerable"),
                                 **retrieval_metrics(result.retrieved, labels, k),
                                 "mean_retrieval_ms": mean(answer.retrieval_ms for answer in runs),
                                 "mean_response_ms": mean(answer.latency_ms for answer in runs),
                                 "supported": result.supported, "citations": len(result.citations),
                                 "correct_citations": sum(bool(found) for found in per_citation),
                                 "all_evidence_cited": bool(labels) and len(covered) == len(labels),
                                 "answer": result.answer,
                                 "retrieved_locations": "; ".join(
                                     f"{source.document}:{source.page}" for source in result.retrieved)})
            metadata = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "suite": suite, "k": k,
                        "repeats": repeats, "questions": len(dataset),
                        "answerable": sum(bool(item["support"]) for item in dataset),
                        "documents": len(pipeline.documents()), "chunks": len(pipeline.retriever.chunks),
                        "embedding": pipeline.embedder.fingerprint, "answer_mode": "extractive",
                        "rerank": False, "python": platform.python_version(), "platform": platform.platform(),
                        "torch_threads": torch.get_num_threads()}
        finally:
            pipeline.close()

    for mode in MODES:
        selected = [row for row in rows if row["mode"] == mode]
        answerable = [row for row in selected if row["answerable"]]
        unanswerable = [row for row in selected if not row["answerable"]]
        cited = sum(row["citations"] for row in answerable)
        correct = sum(row["correct_citations"] for row in answerable)
        summary.append({"mode": mode,
                        **{metric: mean(row[metric] for row in answerable)
                           for metric in ("precision", "recall", "mrr", "hit_rate")},
                        **{metric: mean(row[metric] for row in selected)
                           for metric in ("mean_retrieval_ms", "mean_response_ms")},
                        "citation_correctness": correct / cited if cited else None,
                        "correct_citations": correct, "citations": cited,
                        "answerable_coverage": mean(row["supported"] for row in answerable),
                        "all_evidence_coverage": mean(row["all_evidence_cited"] for row in answerable),
                        "unsupported_answer_rate": mean(row["supported"] for row in unanswerable),
                        "unanswerable_abstention": mean(not row["supported"] for row in unanswerable)})
    return metadata, summary, rows


def write_results(output: Path, metadata: dict, summary: list[dict], rows: list[dict]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (("summary", summary), ("per_question", rows)):
        with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (output / "results.json").write_text(
        json.dumps({"run": metadata, "summary": summary, "questions": rows}, indent=2) + "\n",
        encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    labels = ["Semantic", "BM25", "Hybrid"]
    axes[0].set_title(f"Retrieval quality at K={metadata['k']}")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_xticks(range(len(labels)), labels)
    for index, (metric, title) in enumerate(zip(("precision", "recall", "mrr", "hit_rate"),
                                                 ("Precision", "Recall", "MRR", "Hit rate"))):
        axes[0].bar([x + (index - 1.5) * 0.19 for x in range(3)],
                    [row[metric] for row in summary], width=0.18, label=title)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=2, frameon=False)
    axes[1].set_title("Warm pipeline latency")
    axes[1].set_ylabel("Mean milliseconds")
    axes[1].set_xticks(range(len(labels)), labels)
    for index, (metric, title) in enumerate(zip(("mean_retrieval_ms", "mean_response_ms"),
                                                 ("Retrieval", "End to end"))):
        bars = axes[1].bar([x + (index - 0.5) * 0.32 for x in range(3)],
                           [row[metric] for row in summary], width=0.3, label=title)
        axes[1].bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    axes[1].margins(y=0.13)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=2, frameon=False)
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", default=3, type=int, choices=range(1, 16), metavar="1–15")
    parser.add_argument("--repeats", default=3, type=int, choices=range(1, 31), metavar="1–30")
    parser.add_argument("--suite", choices=("original", "challenge"), default="original")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    metadata, summary, rows = run(args.k, args.repeats, args.suite)
    output = args.output or (ROOT / "evaluation/results" /
                             ("challenge" if args.suite == "challenge" else ""))
    write_results(output, metadata, summary, rows)
    print(json.dumps({"run": metadata, "summary": summary}, indent=2))

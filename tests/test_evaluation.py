from evaluation.evaluate import retrieval_metrics
from src.models import Citation


def test_retrieval_metrics_credit_each_evidence_label_once():
    label = {"document": "lab.pdf", "page": 2, "contains": "every Thursday"}
    match = Citation(chunk_id="one", document="lab.pdf", page=2,
                     passage="Battery inspections take place every Thursday.")
    wrong = match.model_copy(update={"page": 1})
    assert retrieval_metrics([wrong, match, match], [label], 3) == {
        "precision": 1 / 3, "recall": 1.0, "mrr": 0.5, "hit_rate": 1.0,
    }
    assert retrieval_metrics([match], [], 3)["recall"] is None

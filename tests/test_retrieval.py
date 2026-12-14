from src.document_loader import extract, identify
from src.rag_pipeline import Pipeline, contextualize
from src.models import Turn
from src.retriever import reciprocal_rank_fusion
from src.text_processor import chunk_pages


def test_fusion_prefers_consensus_and_has_stable_ties():
    assert reciprocal_rank_fusion([2, 1, 0], [0, 1]) == [0, 1, 2]
    assert reciprocal_rank_fusion([2], [1]) == [1, 2]


def test_chunk_metadata_and_page_boundaries(pdf):
    name, digest = identify(r"..\docs\manual.pdf", pdf)
    count, pages = extract(pdf, 5)
    chunks = chunk_pages(pages, digest, name, 100, 10)
    assert name == "manual.pdf"
    assert count == 2
    assert {chunk.page for chunk in chunks} == {1, 2}
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    assert all(chunk.document_id == digest and len(chunk.text) <= 100 for chunk in chunks)


def test_follow_up_uses_prior_question():
    history = [Turn(question="Where are safety goggles issued?", answer="Reception.")]
    assert contextualize("When are they issued?", history).startswith(history[0].question)
    assert contextualize("Who supervises the lab?", history) == "Who supervises the lab?"


def test_subjectwise_marks_return_rows_with_total_column(settings, embedder):
    import pymupdf

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        rows = [("Subject", "Marks Obtained", ""), ("", "Written", "TOTAL"),
                ("Physics", "55", "79"), ("Mathematics", "78", "91D")]
        for x in (40, 170, 300, 390):
            page.draw_line((x, 50), (x, 130))
        for y in range(50, 131, 20):
            page.draw_line((40, y), (390, y))
        for index, row in enumerate(rows):
            for x, value in zip((45, 175, 305), row):
                if value:
                    page.insert_text((x, 65 + index * 20), value)
        data = pdf.tobytes()

    pipeline = Pipeline(settings, embedder)
    try:
        pipeline.ingest("marks.pdf", data)
        for question in ("tell me subjectwise marks", "tell me subject wise marks",
                         "tell me subject-wise marks"):
            result = pipeline.answer(question, [], top_k=1)
            assert result.supported
            assert "Physics | Total: 79" in result.answer
            assert "Mathematics | Total: 91D" in result.answer
            assert result.citations[0].page == 1
            assert result.citations[0].quote in result.citations[0].passage
    finally:
        pipeline.close()


def test_extractive_requires_evidence_of_the_requested_value():
    from src.llm_provider import ExtractiveProvider
    from src.models import Chunk

    def passage(text):
        return Chunk(id="manual:1:0", document_id="manual", document="manual.pdf", page=1, text=text)

    provider = ExtractiveProvider()
    topic_only = passage("Museum tickets are sold at the visitor desk.")
    price = passage("Museum tickets cost $12.")
    retention = passage("Archived maintenance logs are retained for six months.")
    assert not provider.select("What is the price of museum tickets?", [topic_only]).evidence
    assert provider.select("What is the price of museum tickets?", [topic_only, price]).evidence[0].source == 2
    assert provider.select("How long are archived maintenance logs retained?", [retention]).evidence
    assert not provider.select("How long are museum tickets valid?", [topic_only]).evidence


def test_persistence_delete_and_model_fingerprint(settings, embedder, pdf):
    import pytest

    pipeline = Pipeline(settings, embedder)
    document, created = pipeline.ingest("manual.pdf", pdf)
    assert created
    assert pipeline.ingest("renamed.pdf", pdf) == (document, False)
    pipeline.close()

    incompatible = type("OtherEmbedder", (), {"fingerprint": "other"})()
    with pytest.raises(RuntimeError, match="Embedding model changed"):
        Pipeline(settings, incompatible)
    pipeline = Pipeline(settings, embedder)
    for mode in ("semantic", "bm25", "hybrid"):
        assert pipeline.retrieve("When are battery inspections?", mode, 1)[0].page == 2
    assert pipeline.delete(document.id)
    pipeline.close()

    pipeline = Pipeline(settings, embedder)
    assert pipeline.documents() == []
    assert pipeline.retrieve("battery", "hybrid", 5) == []
    pipeline.close()

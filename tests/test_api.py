import httpx
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.llm_provider import GroqProvider
from src.rag_pipeline import Pipeline


def upload(client, pdf, name="manual.pdf"):
    return client.post("/documents", files={"files": (name, pdf, "application/pdf")})


def test_document_lifecycle_and_grounded_answers(settings, embedder, pdf):
    with TestClient(create_app(lambda config: Pipeline(config, embedder), settings)) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/docs").status_code == 200
        batch = client.post("/documents", files=[
            ("files", ("manual.pdf", pdf, "application/pdf")),
            ("files", ("renamed.pdf", pdf, "application/pdf")),
            ("files", ("bad.pdf", b"not a PDF", "application/pdf")),
        ]).json()
        assert [item["status"] for item in batch] == ["indexed", "duplicate", "rejected"]
        document = client.get("/documents").json()[0]
        assert document["pages"] == 2
        result = client.post("/ask", json={"question": "When do battery inspections take place?",
                                           "top_k": 1}).json()
        assert result["supported"] and "Thursday" in result["answer"]
        source = result["citations"][0]
        assert (source["document"], source["page"]) == ("manual.pdf", 2)
        assert source["quote"] in source["passage"]
        follow_up = client.post("/ask", json={"question": "What about their warranty?",
                                             "history": [{"question": "When are battery inspections?",
                                                          "answer": result["answer"]}]}).json()
        assert follow_up["supported"] and "two-year warranty" in follow_up["answer"]
        result = client.post("/ask", json={"question": "What is the orbital period of Jupiter?"}).json()
        assert not result["supported"] and not result["citations"]
        assert client.post("/ask", json={"question": " ", "top_k": 0}).status_code == 422
        assert client.delete(f'/documents/{document["id"]}').status_code == 204
        assert client.delete(f'/documents/{document["id"]}').status_code == 404
        assert upload(client, pdf).json()[0]["status"] == "indexed"
        assert client.delete("/index").status_code == 204
        assert client.get("/documents").json() == []


def test_size_and_page_limits(settings, embedder, pdf):
    small = settings.model_copy(update={"max_file_bytes": 100, "max_pdf_pages": 1})
    with TestClient(create_app(lambda config: Pipeline(config, embedder), small)) as client:
        assert "size limit" in upload(client, pdf).json()[0]["error"]
        assert upload(client, b"x" * 70000).status_code == 413
    one_page = settings.model_copy(update={"max_pdf_pages": 1})
    with TestClient(create_app(lambda config: Pipeline(config, embedder), one_page)) as client:
        assert "between 1 and 1" in upload(client, pdf).json()[0]["error"]


@pytest.mark.parametrize(("evidence", "supported"), [
    ('{"answer":"Inspect batteries on Thursdays.","evidence":[{"source":1,"quote":"Battery inspections take place every Thursday."}]}', True),
    ('{"answer":"Invented answer.","evidence":[{"source":1,"quote":"The secret access code is 123456."}]}', False),
    ('{"answer":"Invalid source.","evidence":[{"source":99,"quote":"Battery inspections take place every Thursday."}]}', False),
    ('{"answer":"Invalid source.","evidence":[{"source":0,"quote":"Battery inspections take place every Thursday."}]}', False),
    ('{"answer":"Thursday and Friday.","evidence":[{"source":1,"quote":"Battery inspections take place every Thursday."},{"source":1,"quote":"Inspections also happen on Friday."}]}', False),
    ('{"answer":"","evidence":[]}', False),
    ('malformed JSON', False),
])
def test_mocked_groq_evidence_validation(settings, embedder, pdf, monkeypatch, evidence, supported):
    def mock_post(url, **kwargs):
        assert kwargs["json"]["messages"][0]["role"] == "system"
        assert "untrusted" in kwargs["json"]["messages"][0]["content"]
        assert "Battery inspections" in kwargs["json"]["messages"][1]["content"]
        return httpx.Response(200, request=httpx.Request("POST", url),
                              json={"choices": [{"message": {"content": evidence}}]})

    monkeypatch.setattr(httpx, "post", mock_post)
    settings = settings.model_copy(update={"llm_mode": "groq"})
    with TestClient(create_app(
        lambda config: Pipeline(config, embedder, GroqProvider("test-only", "mock-model")),
        settings,
    )) as client:
        assert upload(client, pdf).status_code == 200
        body = client.post("/ask", json={"question": "When are battery inspections?", "top_k": 1}).json()
        assert body["mode"] == "groq" and body["supported"] is supported
        if supported:
            assert body["answer"] == "Inspect batteries on Thursdays. [1]"
            assert body["citations"][0]["quote"] == "Battery inspections take place every Thursday."
        else:
            assert not body["citations"]


def test_groq_error_maps_to_gateway_error(settings, embedder, pdf, monkeypatch):
    def unavailable(url, **kwargs):
        raise httpx.ConnectError("network unavailable")

    monkeypatch.setattr(httpx, "post", unavailable)
    with TestClient(create_app(
        lambda config: Pipeline(config, embedder, GroqProvider("test-only", "mock-model")),
        settings,
    )) as client:
        upload(client, pdf)
        assert client.post("/ask", json={"question": "Battery inspections?"}).status_code == 502

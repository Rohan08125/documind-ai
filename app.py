"""Streamlit client for the DocuMind API."""

import httpx
import streamlit as st

from src.config import Settings

st.set_page_config(page_title="DocuMind AI", page_icon="📄")
st.title("DocuMind AI")
st.markdown("Ask questions across your PDFs and inspect the passages behind each answer.")
st.session_state.setdefault("conversation", [])
st.session_state.setdefault("upload_version", 0)
API = Settings().api_url.rstrip("/")


def request(method: str, route: str, **kwargs):
    response = httpx.request(method, f"{API}{route}", timeout=180, **kwargs)
    if response.is_error:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = None
        if isinstance(detail, str):
            raise ValueError(detail)
        response.raise_for_status()
    return response.json() if response.content else None


def show_answer(result: dict) -> None:
    st.text(result["answer"])
    st.caption(f'{result["mode"].title()} · {result["latency_ms"]:.0f} ms response · '
               f'{result["retrieval_ms"]:.0f} ms retrieval · {len(result["retrieved"])} chunks')
    for number, source in enumerate(result["citations"], 1):
        with st.expander(f'[{number}] {source["document"]} · page {source["page"]}'):
            st.text(source["passage"])
    if result["retrieved"]:
        with st.expander("All retrieved passages"):
            for source in result["retrieved"]:
                st.text(f'{source["document"]} · page {source["page"]}\n{source["passage"]}')


try:
    health = request("GET", "/health")
    documents = request("GET", "/documents")
except (httpx.HTTPError, ValueError):
    st.error("The DocuMind API is unavailable. Start FastAPI and reload this page.")
    st.stop()

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Choose PDFs", type=["pdf"], accept_multiple_files=True,
                               key=f'pdfs_{st.session_state.upload_version}')
    if st.button("Index PDFs", disabled=not uploads, type="primary"):
        progress = st.progress(0, text="Indexing PDFs")
        outcomes = []
        for position, upload in enumerate(uploads, 1):
            try:
                if upload.size > health["max_upload_bytes"]:
                    raise ValueError("PDF exceeds the upload size limit.")
                result = request("POST", "/documents",
                                 files={"files": (upload.name, upload.getvalue(), "application/pdf")})[0]
                outcomes.append(f'{upload.name} · {result["error"] or result["status"]}')
            except (httpx.HTTPError, ValueError) as exc:
                outcomes.append(f"{upload.name} · {exc}")
            progress.progress(position / len(uploads), text=f"Processed {position} of {len(uploads)} PDFs")
        st.session_state["outcomes"] = outcomes
        st.session_state.upload_version += 1
        st.rerun()
    for outcome in st.session_state.pop("outcomes", []):
        st.text(outcome)

    for document in documents:
        with st.expander(document["name"]):
            st.caption(f'{document["pages"]} pages · {document["chunks"]} chunks')
            if st.button("Remove PDF", key=document["id"]):
                try:
                    request("DELETE", f'/documents/{document["id"]}')
                    st.session_state.conversation = []
                    st.rerun()
                except (httpx.HTTPError, ValueError) as exc:
                    st.error(str(exc))
    if documents:
        with st.expander("Reset index"):
            confirm = st.checkbox("Remove every indexed PDF")
            if st.button("Reset index", disabled=not confirm):
                try:
                    request("DELETE", "/index")
                    st.session_state.conversation = []
                    st.rerun()
                except (httpx.HTTPError, ValueError) as exc:
                    st.error(str(exc))

    st.header("Retrieval")
    mode = st.selectbox("Search method", ["hybrid", "semantic", "bm25"],
                        format_func=lambda value: {"hybrid": "Hybrid", "semantic": "Semantic", "bm25": "BM25"}[value])
    top_k = st.slider("Retrieved chunks", 1, 15, 5)
    rerank = st.checkbox("Cross-encoder reranking")
    if st.button("Clear conversation", disabled=not st.session_state.conversation):
        st.session_state.conversation = []
        st.rerun()

if health["answer_mode"] == "extractive":
    st.caption("Local extractive demo · answers quote matching source text")
else:
    st.caption("Groq-generated answers · questions and retrieved text are sent to Groq")

for question, result in st.session_state.conversation:
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        show_answer(result)

if not documents:
    st.info("Index a PDF to start. The repository includes sample documents you can try.")
question = st.chat_input("Ask about your documents", max_chars=1000, disabled=not documents)
if question and question.strip():
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        history = [{"question": previous, "answer": result["answer"]}
                   for previous, result in st.session_state.conversation[-8:]]
        try:
            with st.spinner("Finding supporting passages…"):
                result = request("POST", "/ask", json={"question": question, "history": history,
                                                      "mode": mode, "top_k": top_k, "rerank": rerank})
            show_answer(result)
            st.session_state.conversation.append((question, result))
        except (httpx.HTTPError, ValueError) as exc:
            st.error(f"Could not answer the question. {exc}")

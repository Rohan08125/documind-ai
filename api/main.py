"""FastAPI entry point for a private, single-worker DocuMind instance."""

from collections.abc import Callable
from contextlib import asynccontextmanager
import json
import logging
from time import perf_counter
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Path, Request, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from api.schemas import AskRequest, UploadResult
from src.config import Settings
from src.document_loader import DocumentError
from src.llm_provider import ProviderError
from src.models import Answer, DocumentInfo
from src.rag_pipeline import Pipeline

logger = logging.getLogger("documind")
MAX_BATCH = 8


def create_app(pipeline_factory: Callable[[Settings], Pipeline] = Pipeline,
               settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        config = settings or Settings()
        app.state.pipeline = pipeline_factory(config)
        try:
            yield
        finally:
            app.state.pipeline.close()

    app = FastAPI(title="DocuMind AI", version="1.0.0", lifespan=lifespan,
                  description="PDF indexing and evidence-grounded question answering.")

    @app.middleware("http")
    async def observe(request: Request, call_next):
        started = perf_counter()
        if request.method == "POST" and request.url.path in {"/documents", "/ask"}:
            limit = (request.app.state.pipeline.settings.max_file_bytes * MAX_BATCH + 65536
                     if request.url.path == "/documents" else 262144)
            declared = request.headers.get("content-length", "")
            if not declared.isascii() or not declared.isdecimal() or len(declared) > 12:
                return JSONResponse({"detail": "A valid Content-Length is required."}, status_code=411)
            if int(declared) > limit:
                return JSONResponse({"detail": "Request exceeds the size limit."}, status_code=413)
        response = await call_next(request)
        logger.info(json.dumps({"event": "request", "method": request.method,
                                "route": getattr(request.scope.get("route"), "path", "unmatched"),
                                "status": response.status_code,
                                "latency_ms": round((perf_counter() - started) * 1000, 2)}))
        return response

    @app.exception_handler(ProviderError)
    async def provider_error(request: Request, exc: ProviderError):
        return JSONResponse({"detail": str(exc)}, status_code=502)

    @app.get("/health")
    def health(request: Request):
        pipeline = request.app.state.pipeline
        return {"status": "ok", "answer_mode": pipeline.settings.llm_mode,
                "max_upload_bytes": pipeline.settings.max_file_bytes}

    @app.get("/documents", response_model=list[DocumentInfo])
    def documents(request: Request):
        return request.app.state.pipeline.documents()

    @app.post("/documents", response_model=list[UploadResult])
    async def upload(request: Request,
                     files: Annotated[list[UploadFile], File(min_length=1, max_length=MAX_BATCH)]):
        pipeline = request.app.state.pipeline
        results = []
        for file in files:
            filename = file.filename or "upload.pdf"
            try:
                data = await file.read(pipeline.settings.max_file_bytes + 1)
                if file.content_type not in {"application/pdf", "application/octet-stream"}:
                    raise DocumentError("Only PDF uploads are supported.")
                document, created = await run_in_threadpool(pipeline.ingest, filename, data)
                status = "indexed" if created else "duplicate"
                results.append(UploadResult(filename=filename, status=status, document=document))
            except DocumentError as exc:
                results.append(UploadResult(filename=filename, status="rejected", error=str(exc)))
            finally:
                await file.close()
        return results

    @app.post("/ask", response_model=Answer)
    def ask(body: AskRequest, request: Request):
        return request.app.state.pipeline.answer(body.question, body.history, body.mode,
                                                 body.top_k, body.rerank)

    @app.delete("/documents/{document_id}", status_code=204)
    def delete(document_id: Annotated[str, Path(pattern=r"^[a-f0-9]{64}$")], request: Request):
        if not request.app.state.pipeline.delete(document_id):
            raise HTTPException(404, "Document was not found.")

    @app.delete("/index", status_code=204)
    def reset(request: Request):
        request.app.state.pipeline.reset()

    return app


logging.getLogger("documind").setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(handler)
logger.propagate = False
app = create_app()

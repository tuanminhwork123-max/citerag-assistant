"""FastAPI application entrypoint for CiteRAG Assistant."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.ingestor import MAX_FILE_SIZE_BYTES, ingest_document, validate_filename
from app.models import AnswerResponse, AskRequest, DocumentInfo
from app.retriever import HybridIndex
from app.synthesizer import answer_question
from scripts.generate_kb_samples import MD_FILENAME, PDF_FILENAME, generate_all_samples

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env", override=False)
SAMPLES_DIR = ROOT_DIR / "samples"
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _seed_sample_documents(index: HybridIndex) -> None:
    """Ensure sample documents exist on disk and load them into the in-memory index."""
    pdf_path = SAMPLES_DIR / PDF_FILENAME
    md_path = SAMPLES_DIR / MD_FILENAME
    if not pdf_path.exists() or not md_path.exists():
        generate_all_samples(SAMPLES_DIR)

    existing_names = {doc.filename for doc in index.list_documents()}
    for sample_path in (pdf_path, md_path):
        if sample_path.name in existing_names:
            continue
        raw_bytes = sample_path.read_bytes()
        doc_info, chunks = ingest_document(raw_bytes, sample_path.name)
        index.add_document(doc_info, chunks)


def create_app() -> FastAPI:
    """Application factory creating a self-contained CiteRAG Assistant instance."""
    index = HybridIndex()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        _seed_sample_documents(application.state.index)
        yield

    application = FastAPI(
        title="CiteRAG Assistant",
        description=(
            "Hallucination-Guarded Enterprise Knowledge Base & Document Q&A Engine "
            "with Page-Preserving Chunking, Hybrid BM25 + TF-IDF Retrieval, and Inline Citations."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.index = index

    # Ensure static directory exists and mount assets
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    async def serve_frontend() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/api/health")
    async def health_check() -> dict[str, object]:
        kb_index: HybridIndex = application.state.index
        return {
            "status": "ok",
            "service": "citerag-assistant",
            "documents_indexed": len(kb_index.list_documents()),
            "chunks_indexed": kb_index.chunk_count,
            "llm_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        }

    @application.get("/api/documents", response_model=list[DocumentInfo])
    async def list_documents() -> list[DocumentInfo]:
        kb_index: HybridIndex = application.state.index
        return kb_index.list_documents()

    @application.post(
        "/api/documents/upload",
        response_model=DocumentInfo,
        status_code=status.HTTP_201_CREATED,
    )
    async def upload_document(file: UploadFile = File(...)) -> DocumentInfo:
        try:
            safe_name, _ = validate_filename(file.filename or "")
        except ValueError as exc:
            await file.close()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        chunks_buf = bytearray()
        try:
            while True:
                chunk = await file.read(65536)
                if not chunk:
                    break
                chunks_buf.extend(chunk)
                if len(chunks_buf) > MAX_FILE_SIZE_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"Uploaded file exceeds the {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB limit.",
                    )
        finally:
            await file.close()

        file_bytes = bytes(chunks_buf)
        chunks_buf.clear()

        kb_index: HybridIndex = application.state.index
        try:
            doc_info, chunks = await asyncio.to_thread(
                ingest_document, file_bytes, safe_name
            )
            return await asyncio.to_thread(kb_index.add_document, doc_info, chunks)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    @application.delete("/api/documents/{doc_id}")
    async def delete_document(doc_id: str) -> dict[str, object]:
        kb_index: HybridIndex = application.state.index
        removed = await asyncio.to_thread(kb_index.remove_document, doc_id)
        if not removed:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{doc_id}' not found.",
            )
        return {
            "deleted": True,
            "doc_id": doc_id,
            "remaining_documents": len(kb_index.list_documents()),
            "remaining_chunks": kb_index.chunk_count,
        }

    @application.post("/api/ask", response_model=AnswerResponse)
    async def ask_knowledge_base(payload: AskRequest) -> AnswerResponse:
        kb_index: HybridIndex = application.state.index
        api_key = os.getenv("GEMINI_API_KEY", "").strip() or None
        return await answer_question(
            question=payload.question,
            index=kb_index,
            top_k=payload.top_k,
            api_key=api_key,
            prefer_llm=payload.prefer_llm,
        )

    return application


app = create_app()

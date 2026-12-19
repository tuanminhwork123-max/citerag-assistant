"""Pydantic domain and API schemas for CiteRAG Assistant."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class DocumentChunk(BaseModel):
    """A single indexed text chunk tied to its exact source document and page."""

    chunk_id: str
    doc_id: str
    filename: str
    page_number: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    text: str


class DocumentInfo(BaseModel):
    """Metadata summary for an indexed knowledge base document."""

    doc_id: str
    filename: str
    page_count: int = Field(..., ge=1)
    chunk_count: int = Field(..., ge=1)
    uploaded_at: str


class Citation(BaseModel):
    """Verified inline citation pointing back to a specific document page and excerpt."""

    index: int = Field(..., ge=1)
    doc_id: str
    filename: str
    page_number: int = Field(..., ge=1)
    excerpt: str
    score: float = Field(..., ge=0.0, le=1.0)


class AskRequest(BaseModel):
    """Incoming Q&A request payload."""

    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)
    prefer_llm: bool = Field(default=False)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be empty.")
        return cleaned


class AnswerResponse(BaseModel):
    """Grounded or guardrail-abstained Q&A response with exact citations."""

    question: str
    answer: str
    abstained: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    engine: str
    citations: list[Citation]

"""Pytest verification suite for CiteRAG Assistant."""

from __future__ import annotations

import logging
from pathlib import Path

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from app.ingestor import MAX_FILE_SIZE_BYTES, ingest_document
from app.main import create_app
from app.retriever import HybridIndex
from app.synthesizer import GEMINI_ENDPOINT, answer_question
from scripts.generate_kb_samples import MD_FILENAME, PDF_FILENAME, generate_all_samples

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT_DIR / "samples"


@pytest.fixture(scope="session", autouse=True)
def ensure_samples() -> None:
    if not ((SAMPLES_DIR / PDF_FILENAME).exists() and (SAMPLES_DIR / MD_FILENAME).exists()):
        generate_all_samples(SAMPLES_DIR)


@pytest.fixture()
def client() -> TestClient:
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def test_multipage_pdf_ingestion_preserves_exact_page_numbers() -> None:
    pdf_path = SAMPLES_DIR / PDF_FILENAME
    doc_info, chunks = ingest_document(pdf_path.read_bytes(), PDF_FILENAME)

    assert doc_info.filename == PDF_FILENAME
    assert doc_info.page_count == 4
    assert doc_info.chunk_count == len(chunks)
    assert sorted({c.page_number for c in chunks}) == [1, 2, 3, 4]


def test_health_and_documents_endpoints(client: TestClient) -> None:
    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    health = health_res.json()
    assert health["status"] == "ok"
    assert health["documents_indexed"] == 2
    assert health["chunks_indexed"] >= 5

    docs_res = client.get("/api/documents")
    assert docs_res.status_code == 200
    docs = docs_res.json()
    filenames = {d["filename"] for d in docs}
    assert filenames == {PDF_FILENAME, MD_FILENAME}
    pdf_doc = next(d for d in docs if d["filename"] == PDF_FILENAME)
    assert pdf_doc["page_count"] == 4


def test_query_daily_meal_reimbursement_cap_cites_page_2(client: TestClient) -> None:
    res = client.post("/api/ask", json={"question": "daily meal reimbursement cap", "top_k": 3})
    assert res.status_code == 200
    data = res.json()

    assert data["abstained"] is False
    assert "75" in data["answer"]
    assert data["citations"], "Expected at least one grounded citation"
    top_citation = data["citations"][0]
    assert top_citation["filename"] == PDF_FILENAME
    assert top_citation["page_number"] == 2


def test_query_p1_incident_sla_cites_page_3(client: TestClient) -> None:
    res = client.post("/api/ask", json={"question": "P1 incident response SLA", "top_k": 3})
    assert res.status_code == 200
    data = res.json()

    assert data["abstained"] is False
    assert "15" in data["answer"]
    assert data["citations"]
    top_citation = data["citations"][0]
    assert top_citation["filename"] == PDF_FILENAME
    assert top_citation["page_number"] == 3


def test_query_webhook_hmac_and_retry_schedule(client: TestClient) -> None:
    res = client.post(
        "/api/ask",
        json={"question": "webhook HMAC signature header and retry schedule", "top_k": 3},
    )
    assert res.status_code == 200
    data = res.json()

    assert data["abstained"] is False
    assert "X-CloudFlow-Signature" in data["answer"]
    assert any(c["filename"] == MD_FILENAME for c in data["citations"])
    assert data["citations"][0]["filename"] == MD_FILENAME


def test_multi_topic_demo_query_cites_pages_2_and_3(client: TestClient) -> None:
    res = client.post(
        "/api/ask",
        json={
            "question": "What is the daily meal reimbursement cap and P1 incident response SLA?",
            "top_k": 3,
        },
    )
    assert res.status_code == 200
    data = res.json()

    assert data["abstained"] is False
    assert "75" in data["answer"]
    assert "15" in data["answer"]
    cited_pages = {c["page_number"] for c in data["citations"] if c["filename"] == PDF_FILENAME}
    assert {2, 3}.issubset(cited_pages)


@pytest.mark.parametrize(
    "out_of_domain_query",
    [
        "how to bake chocolate croissants in Paris",
        "What is NovaTech's cryptocurrency trading policy?",
    ],
)
def test_out_of_domain_and_entity_trap_queries_abstain(
    client: TestClient,
    out_of_domain_query: str,
) -> None:
    res = client.post("/api/ask", json={"question": out_of_domain_query, "top_k": 3})
    assert res.status_code == 200
    data = res.json()

    assert data["abstained"] is True
    assert data["citations"] == []
    assert data["engine"] == "guardrail-abstention"


def test_delete_document_removes_chunks_and_causes_abstention(client: TestClient) -> None:
    docs = client.get("/api/documents").json()
    cloudflow = next(d for d in docs if d["filename"] == MD_FILENAME)

    del_res = client.delete(f"/api/documents/{cloudflow['doc_id']}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True

    remaining_names = {d["filename"] for d in client.get("/api/documents").json()}
    assert MD_FILENAME not in remaining_names

    ask_res = client.post(
        "/api/ask",
        json={"question": "webhook HMAC signature header and retry schedule", "top_k": 3},
    )
    assert ask_res.status_code == 200
    data = ask_res.json()
    assert data["abstained"] is True
    assert data["citations"] == []


def test_empty_and_unsupported_file_uploads_rejected(client: TestClient) -> None:
    zip_res = client.post(
        "/api/documents/upload",
        files={"file": ("archive.zip", b"PK\x03\x04fakezip", "application/zip")},
    )
    assert zip_res.status_code in (400, 422)

    empty_res = client.post(
        "/api/documents/upload",
        files={"file": ("empty.md", b"", "text/markdown")},
    )
    assert empty_res.status_code in (400, 422)


def test_upload_new_markdown_and_query_immediately(client: TestClient) -> None:
    md_content = (
        "# Support Escalation Runbook\n\n"
        "Enterprise VIP tickets must be triaged within 30 minutes by the dedicated TAM squad "
        "and tracked under priority label `VIP-GOLD`.\n"
    ).encode("utf-8")

    upload_res = client.post(
        "/api/documents/upload",
        files={"file": ("Support_Escalation_Runbook.md", md_content, "text/markdown")},
    )
    assert upload_res.status_code == 201
    uploaded = upload_res.json()
    assert uploaded["filename"] == "Support_Escalation_Runbook.md"
    assert uploaded["page_count"] == 1

    ask_res = client.post(
        "/api/ask",
        json={"question": "How fast must Enterprise VIP tickets be triaged?", "top_k": 3},
    )
    assert ask_res.status_code == 200
    data = ask_res.json()
    assert data["abstained"] is False
    assert "30 minutes" in data["answer"]
    assert data["citations"][0]["filename"] == "Support_Escalation_Runbook.md"


@pytest.mark.anyio
async def test_optional_gemini_synthesis_and_guardrail_bypass_protection() -> None:
    index = HybridIndex()
    pdf_path = SAMPLES_DIR / PDF_FILENAME
    info, chunks = ingest_document(pdf_path.read_bytes(), PDF_FILENAME)
    index.add_document(info, chunks)

    with respx.mock(assert_all_called=False) as router:
        route = router.post(GEMINI_ENDPOINT).mock(
            return_value=httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": (
                                            "The daily meal reimbursement cap is USD 75 per day [1]."
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                },
            )
        )

        # 1. Out-of-domain query must abstain WITHOUT calling Gemini
        abstained_res = await answer_question(
            "What is NovaTech's cryptocurrency trading policy?",
            index=index,
            api_key="test-fake-key",
            prefer_llm=True,
        )
        assert abstained_res.abstained is True
        assert route.call_count == 0

        # 2. Grounded query calls Gemini when prefer_llm=True and api_key provided
        grounded_res = await answer_question(
            "daily meal reimbursement cap",
            index=index,
            api_key="test-fake-key",
            prefer_llm=True,
        )
        assert grounded_res.abstained is False
        assert grounded_res.engine.startswith("gemini-rag")
        assert "USD 75" in grounded_res.answer
        assert route.call_count == 1
        sent_request = route.calls[0].request
        assert sent_request.headers.get("x-goog-api-key") == "test-fake-key"
        assert "key" not in sent_request.url.params
        import json

        sent_body = json.loads(sent_request.content.decode("utf-8"))
        assert sent_body["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}


def test_upload_rejects_oversized_file_with_413(client: TestClient) -> None:
    oversized = b"a" * (MAX_FILE_SIZE_BYTES + 1)
    res = client.post(
        "/api/documents/upload",
        files={"file": ("huge.txt", oversized, "text/plain")},
    )
    assert res.status_code == 413


def test_upload_rejects_corrupted_pdf_binary_non_utf8_and_symbol_only(client: TestClient) -> None:
    bad_pdf = client.post(
        "/api/documents/upload",
        files={"file": ("broken.pdf", b"%PDF-1.4\nnot-a-valid-pdf", "application/pdf")},
    )
    assert bad_pdf.status_code == 400

    binary_txt = client.post(
        "/api/documents/upload",
        files={"file": ("bin.txt", b"hello\x00world", "text/plain")},
    )
    assert binary_txt.status_code == 400

    non_utf8 = client.post(
        "/api/documents/upload",
        files={"file": ("latin1.md", b"\xff\xfeinvalid-utf8", "text/markdown")},
    )
    assert non_utf8.status_code == 400

    symbol_only = client.post(
        "/api/documents/upload",
        files={"file": ("symbols.txt", b"--- \n a b c \n ***", "text/plain")},
    )
    assert symbol_only.status_code == 400

    # Verify index remains healthy and all existing docs can be deleted cleanly
    for doc in client.get("/api/documents").json():
        del_res = client.delete(f"/api/documents/{doc['doc_id']}")
        assert del_res.status_code == 200
    assert client.get("/api/health").json()["documents_indexed"] == 0


def test_upload_enforces_pdf_page_limit_and_corpus_caps(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.ingestor as ingestor_mod
    import app.retriever as retriever_mod

    # 1. PDF page cap (sample PDF has 4 pages)
    monkeypatch.setattr(ingestor_mod, "MAX_PDF_PAGES", 2)
    pdf_bytes = (SAMPLES_DIR / PDF_FILENAME).read_bytes()
    too_many_pages = client.post(
        "/api/documents/upload",
        files={"file": ("big_handbook.pdf", pdf_bytes, "application/pdf")},
    )
    assert too_many_pages.status_code == 400
    assert "pages" in too_many_pages.json()["detail"].lower()

    # 2. Corpus document count cap (2 sample docs already seeded)
    monkeypatch.setattr(retriever_mod, "MAX_DOCUMENTS", 2)
    over_doc_cap = client.post(
        "/api/documents/upload",
        files={
            "file": (
                "extra.txt",
                b"Additional enterprise policy about quarterly compliance reviews.",
                "text/plain",
            )
        },
    )
    assert over_doc_cap.status_code == 400
    assert "limit" in over_doc_cap.json()["detail"].lower()

    # 3. Corpus chunk count cap
    monkeypatch.setattr(retriever_mod, "MAX_DOCUMENTS", 20)
    monkeypatch.setattr(retriever_mod, "MAX_TOTAL_CHUNKS", 1)
    over_chunk_cap = client.post(
        "/api/documents/upload",
        files={
            "file": (
                "extra_chunks.txt",
                b"Enterprise retention policy for financial reconciliation records.",
                "text/plain",
            )
        },
    )
    assert over_chunk_cap.status_code == 400
    assert "limit" in over_chunk_cap.json()["detail"].lower()


def test_delete_missing_document_returns_404(client: TestClient) -> None:
    res = client.delete("/api/documents/does-not-exist")
    assert res.status_code == 404


def test_api_prose_starting_with_http_methods_is_preserved(client: TestClient) -> None:
    api_doc = (
        "# Billing API Guide\n\n"
        "GET /v2/billing returns the monthly invoice summary and tax breakdown for enterprise workspaces.\n\n"
        "```http\n"
        "GET /v2/billing HTTP/1.1\n"
        "Authorization: Bearer secret_example_token\n"
        "```\n"
    ).encode("utf-8")

    up_res = client.post(
        "/api/documents/upload",
        files={"file": ("Billing_API_Guide.md", api_doc, "text/markdown")},
    )
    assert up_res.status_code == 201

    ask_res = client.post(
        "/api/ask",
        json={"question": "What does GET /v2/billing return?", "top_k": 3},
    )
    assert ask_res.status_code == 200
    data = ask_res.json()
    assert data["abstained"] is False
    assert "monthly invoice summary" in data["answer"]
    assert "secret_example_token" not in data["answer"]


@pytest.mark.anyio
@pytest.mark.parametrize("failure_mode", ["429", "500", "timeout"])
async def test_gemini_error_falls_back_without_leaking_api_key(
    failure_mode: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_key = "AIza-SUPER-SECRET-DO-NOT-LOG-9999"
    index = HybridIndex()
    pdf_path = SAMPLES_DIR / PDF_FILENAME
    info, chunks = ingest_document(pdf_path.read_bytes(), PDF_FILENAME)
    index.add_document(info, chunks)

    with caplog.at_level(logging.WARNING, logger="app.synthesizer"):
        with respx.mock(assert_all_called=True) as router:
            if failure_mode == "429":
                route = router.post(GEMINI_ENDPOINT).mock(
                    return_value=httpx.Response(429, json={"error": {"message": "Quota exceeded"}})
                )
            elif failure_mode == "500":
                route = router.post(GEMINI_ENDPOINT).mock(
                    return_value=httpx.Response(500, text="Internal Server Error")
                )
            else:
                route = router.post(GEMINI_ENDPOINT).mock(
                    side_effect=httpx.ReadTimeout("Timed out waiting for Gemini")
                )

            res = await answer_question(
                "daily meal reimbursement cap",
                index=index,
                api_key=secret_key,
                prefer_llm=True,
            )

    assert route.call_count == 1
    sent_request = route.calls[0].request
    assert sent_request.headers.get("x-goog-api-key") == secret_key
    assert "key" not in sent_request.url.params

    assert res.abstained is False
    assert res.engine == "hybrid-extractive"
    assert "75" in res.answer
    assert caplog.records, "Expected warning log on Gemini failure"
    assert secret_key not in caplog.text


def test_oversized_code_block_long_token_and_extracted_char_cap(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.ingestor as ingestor_mod

    # 1. Oversized fenced code block and space-free token must stay chunk-bounded
    long_code = "```python\n" + ("val = compute_item()\n" * 200) + "```\n\n" + ("z" * 1800)
    _, chunks = ingest_document(long_code.encode("utf-8"), "large_snippet.md")
    assert len(chunks) > 5
    assert all(len(c.text) <= 800 for c in chunks)

    # 2. Extracted character cap rejects both text and PDF uploads over the limit
    monkeypatch.setattr(ingestor_mod, "MAX_EXTRACTED_CHARS", 500)
    too_long_txt = client.post(
        "/api/documents/upload",
        files={"file": ("long.txt", ("policy " * 120).encode("utf-8"), "text/plain")},
    )
    assert too_long_txt.status_code == 400
    assert "characters" in too_long_txt.json()["detail"].lower()

    pdf_bytes = (SAMPLES_DIR / PDF_FILENAME).read_bytes()
    too_long_pdf = client.post(
        "/api/documents/upload",
        files={"file": ("dense.pdf", pdf_bytes, "application/pdf")},
    )
    assert too_long_pdf.status_code == 400
    assert "characters" in too_long_pdf.json()["detail"].lower()


def test_prose_starting_with_section_number_is_preserved(client: TestClient) -> None:
    doc = (
        "Section 2 requires all expense reports to be submitted within 14 days.\n\n"
        "Other unrelated text about weather patterns and office plants.\n"
    ).encode("utf-8")

    up_res = client.post(
        "/api/documents/upload",
        files={"file": ("Expense_Clause.txt", doc, "text/plain")},
    )
    assert up_res.status_code == 201

    ask_res = client.post(
        "/api/ask",
        json={"question": "When must expense reports be submitted?", "top_k": 3},
    )
    assert ask_res.status_code == 200
    data = ask_res.json()
    assert data["abstained"] is False
    assert "14 days" in data["answer"]


def test_extractive_synthesis_omits_orphan_citations_on_duplicate_sentences() -> None:
    from app.models import DocumentChunk
    from app.retriever import ScoredChunk
    from app.synthesizer import _synthesize_extractive

    shared = "Hardware tokens must be rotated every 90 days for all privileged accounts."
    hit1 = ScoredChunk(
        chunk=DocumentChunk(
            chunk_id="d1-p1-c0",
            doc_id="d1",
            filename="Security_A.pdf",
            page_number=1,
            chunk_index=0,
            text=shared,
        ),
        score=0.85,
        bm25_score=0.8,
        tfidf_score=0.9,
        matched_tokens=("hardware", "token", "rotated"),
    )
    hit2 = ScoredChunk(
        chunk=DocumentChunk(
            chunk_id="d2-p2-c0",
            doc_id="d2",
            filename="Security_B.pdf",
            page_number=2,
            chunk_index=0,
            text=shared,
        ),
        score=0.80,
        bm25_score=0.75,
        tfidf_score=0.85,
        matched_tokens=("hardware", "token", "rotated"),
    )
    answer_text, citations, cited_hits = _synthesize_extractive(
        "How often must hardware tokens be rotated?",
        [hit1, hit2],
    )
    assert len(citations) == 1
    assert len(cited_hits) == 1
    assert "[1]" in answer_text
    assert "[2]" not in answer_text


def test_upload_rejects_encrypted_pdf_with_400(client: TestClient) -> None:
    import io
    from pypdf import PdfReader, PdfWriter

    reader = PdfReader(io.BytesIO((SAMPLES_DIR / PDF_FILENAME).read_bytes()))
    writer = PdfWriter()
    writer.add_page(reader.pages[0])
    writer.encrypt("top-secret-password", algorithm="RC4-128")
    buf = io.BytesIO()
    writer.write(buf)

    res = client.post(
        "/api/documents/upload",
        files={"file": ("locked.pdf", buf.getvalue(), "application/pdf")},
    )
    assert res.status_code == 400
    assert "encrypted" in res.json()["detail"].lower()

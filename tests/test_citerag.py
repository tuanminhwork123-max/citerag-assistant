"""Pytest verification suite for CiteRAG Assistant."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from app.ingestor import ingest_document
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

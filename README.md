# CiteRAG Assistant

**Hallucination-Guarded Enterprise Knowledge Base & Document Q&A Engine** with Page-Preserving PDF/Markdown Chunking, Lightweight Hybrid BM25 + TF-IDF Cosine Retrieval, Clickable Inline Page Citations (`[1] p.2`), and Strict OOV-Aware Refusal Guardrails.

![CiteRAG Assistant Workspace](docs/screenshots/dashboard.png)

## Why CiteRAG Assistant?

Most RAG prototypes fail in enterprise production for two reasons:
1. **Silent Hallucination on Missing Policies:** When an employee asks about a policy that does not exist (e.g., *"What is NovaTech's cryptocurrency trading policy?"*), naive vector search retrieves the closest unrelated paragraph containing the company name and lets the LLM fabricate an answer.
2. **Heavy Container Bloat:** Bundling PyTorch + local embedding models pushes container RAM past 1.5–2 GB, making simple internal knowledge bases expensive to host and slow to cold-start.

**CiteRAG Assistant solves both:**
- **Page-Preserving Ingestion:** Extracts text page-by-page from multi-page PDFs (`pypdf`) and section-aware Markdown/TXT files while binding every chunk to exact 1-based `page_number` metadata.
- **512 MB Cloud-Ready Hybrid Retrieval:** Fuses `rank_bm25` (`BM25Okapi`) exact lexical precision (critical for codes like `P1`, `USD 75`, `X-CloudFlow-Signature`) with `scikit-learn` unigram+bigram `TfidfVectorizer` cosine similarity — running comfortably inside **512 MB free cloud tiers** (Render, Fly.io, Cloud Run) with sub-10 ms retrieval latency and zero GPU dependency.
- **3-Stage Anti-Hallucination Guardrail:** Enforces IDF-weighted Out-of-Vocabulary (OOV) topic coverage, ubiquitous-entity filtering (so matching *"NovaTech"* + *"policy"* alone cannot trigger a response), and a calibrated confidence threshold before any synthesis runs.
- **Interactive 3-Pane Editorial Workspace:** Upload or remove documents in the left Knowledge Base pane, verify inline citations (`Grounded · Page Verified` vs `Guardrail Abstained · 0 Hallucination`) in the center thread, and click any `[1]` pill to highlight verbatim page excerpts in the right-hand Verified Source Inspector.

## Architecture & Guardrail Flow

```mermaid
flowchart LR
    A["Upload PDF / MD / TXT"] --> B["Page-Preserving Ingestor"]
    B --> C["Sentence & Section Chunker (~550 chars, ~100 overlap)"]
    C --> D["HybridIndex (BM25Okapi + TF-IDF 1-2gram Cosine)"]

    Q["User Question"] --> D
    D --> G{"3-Stage Guardrail Check"}
    G -- "OOV Coverage < 0.42 or Score < 0.26" --> R["Guardrail Abstained (0 Hallucination, No LLM Call)"]
    G -- "Verified Evidence" --> S{"Synthesis Engine"}
    S -- "Default (Zero API Key)" --> E["Hybrid-Extractive Cited Answer"]
    S -- "Optional prefer_llm=true + GEMINI_API_KEY" --> L["Gemini 2.5 Flash Grounded Synthesis"]
    E --> UI["Answer + Clickable Inline Citations [1] p.X"]
    L --> UI
```

## Why Hybrid BM25 + TF-IDF Fits 512 MB Cloud Tiers

| Dimension | Local Neural Embeddings (e.g. PyTorch + MiniLM) | CiteRAG Hybrid (BM25 + TF-IDF 1–2gram) |
| :--- | :--- | :--- |
| **Container RAM Footprint** | 1.2 GB – 2.5 GB | **~95 MB – 140 MB** (runs comfortably on 512 MB free tier) |
| **Cold Start Time** | 15 – 40 seconds | **< 2 seconds** |
| **Exact Code / Header Recall** | Often blurs `P1` vs `P2` or `X-CloudFlow-Signature` | **Exact lexical hit** via BM25 + sublinear TF-IDF |
| **Out-of-Domain Rejection** | Dense cosine similarity remains high (~0.45+) even on unrelated topics | **Explicit OOV IDF penalty** cleanly abstains on missing topics |
| **External API Cost** | Optional / Paid embedding APIs | **$0** (optional Gemini 2.5 Flash synthesis only on verified queries) |

## Quickstart (Local)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate deterministic sample enterprise documents (optional; auto-seeded on boot)
python scripts/generate_kb_samples.py

# 3. Start the server
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000` in your browser. On initial load, the workspace seeds two realistic enterprise documents (`NovaTech_Operations_Handbook_2026.pdf` with 4 distinct pages and `CloudFlow_Webhook_API_Guide.md`) and demonstrates both a multi-page grounded cited answer and a live guardrail abstention.

### Optional Gemini Synthesis
To enable optional LLM synthesis via `gemini-2.5-flash` (with automatic fallback to deterministic `hybrid-extractive` mode if unavailable):

```bash
cp .env.example .env
# Set GEMINI_API_KEY=your_key_here
```

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the 3-Pane Editorial Knowledge Workspace |
| `GET` | `/api/health` | Index health (`documents_indexed`, `chunks_indexed`, `llm_configured`) |
| `GET` | `/api/documents` | List indexed documents with page and chunk counts |
| `POST` | `/api/documents/upload` | Upload `.pdf`, `.md`, or `.txt` (max 10 MB) as `multipart/form-data` |
| `DELETE` | `/api/documents/{doc_id}` | Remove a document and immediately rebuild the hybrid index |
| `POST` | `/api/ask` | Query indexed documents (`{ "question": "...", "top_k": 3, "prefer_llm": false }`) |

### Example `POST /api/ask` Response

```json
{
  "question": "What is the daily meal reimbursement cap and P1 incident response SLA?",
  "answer": "The daily meal reimbursement cap is USD 75 per day during business trips, inclusive of breakfast, lunch, dinner, and non-alcoholic beverages [1]. A P1 critical outage affecting core availability or data integrity requires a 15-minute response acknowledgement from the primary on-call engineer and a 60-minute mitigation update published to the status page and incident channel [2].",
  "abstained": false,
  "confidence": 0.7206,
  "engine": "hybrid-extractive",
  "citations": [
    {
      "index": 1,
      "doc_id": "a1b2c3d4e5f6",
      "filename": "NovaTech_Operations_Handbook_2026.pdf",
      "page_number": 2,
      "excerpt": "Approved business travel expenses are reimbursed through the corporate expense portal when compliant with policy limits. The daily meal reimbursement cap is USD 75 per day...",
      "score": 0.492
    },
    {
      "index": 2,
      "doc_id": "a1b2c3d4e5f6",
      "filename": "NovaTech_Operations_Handbook_2026.pdf",
      "page_number": 3,
      "excerpt": "NovaTech maintains strict Production Incident SLA commitments for customer-facing services. A P1 critical outage affecting core availability or data integrity requires a 15-minute response acknowledgement...",
      "score": 0.4064
    }
  ]
}
```

## Running Tests

```bash
pytest tests -v
```

Tests verify multi-page PDF page preservation (`[1, 2, 3, 4]`), exact page-level citations (`p.2`, `p.3`, Markdown specs), multi-topic retrieval, strict abstention on out-of-domain and entity-trap queries, document deletion cleanup, malformed/empty upload rejection, and mocked Gemini synthesis + guardrail short-circuiting.

## Deploy on Render (Free 512 MB Tier)

This repository includes a production `Dockerfile` and `render.yaml` Blueprint:

1. Push this repository to GitHub.
2. In the [Render Dashboard](https://dashboard.render.com/), click **New + -> Blueprint** and connect the repository.
3. Render automatically builds the Python 3.12-slim Docker container, pre-seeds the sample knowledge base, checks `/api/health`, and exposes CiteRAG Assistant on port `8000`.
4. *(Optional)* Add `GEMINI_API_KEY` in the Render Environment tab if you want to enable the **Gemini LLM** synthesis toggle.

"""Deterministically generate realistic multi-page enterprise knowledge base samples.

Outputs:
- samples/NovaTech_Operations_Handbook_2026.pdf (4 distinct pages)
- samples/CloudFlow_Webhook_API_Guide.md (Markdown technical specification)
"""

from __future__ import annotations

import textwrap
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT_DIR / "samples"

PDF_FILENAME = "NovaTech_Operations_Handbook_2026.pdf"
MD_FILENAME = "CloudFlow_Webhook_API_Guide.md"

HANDBOOK_PAGES: list[dict[str, object]] = [
    {
        "section": "Section 1 — Remote Work & Hybrid Schedule Policy",
        "subtitle": "NovaTech Operations Handbook (2026 Edition) | Page 1",
        "paragraphs": [
            (
                "NovaTech operates a hybrid-first engineering and operations schedule designed "
                "for distributed collaboration across global time zones. Full-time employees "
                "follow a standard 3 remote days per week schedule, with Tuesday and Thursday "
                "designated as collaborative hub days for staff living within 45 km of a regional office."
            ),
            (
                "All team members must observe synchronous core hours from 10:00-15:00 UTC "
                "Monday through Friday for standups, architecture reviews, and cross-functional "
                "support handoffs. Outside core hours, schedules remain flexible as long as "
                "sprint commitments and communication SLAs are respected."
            ),
            (
                "Departments gather in person for quarterly team offsites focused on roadmap "
                "planning, customer retrospectives, and technical deep dives. Attendance dates "
                "are published at least 60 days in advance so travel can be booked under standard "
                "economy rates."
            ),
            (
                "Home office ergonomic guidelines require an adjustable chair, external monitor "
                "positioned at eye level, and dedicated desk lighting. Employees may request an "
                "ergonomic self-assessment checklist from People Operations during onboarding."
            ),
        ],
    },
    {
        "section": "Section 2 — Travel & Expense Reimbursement Limits",
        "subtitle": "NovaTech Operations Handbook (2026 Edition) | Page 2",
        "paragraphs": [
            (
                "Approved business travel expenses are reimbursed through the corporate expense "
                "portal when compliant with policy limits. The daily meal reimbursement cap is "
                "USD 75 per day during business trips, inclusive of breakfast, lunch, dinner, "
                "and non-alcoholic beverages."
            ),
            (
                "Every full-time employee receives an annual learning budget of USD 1,500 per "
                "calendar year to spend on technical books, online courses, cloud certifications, "
                "and industry conference passes. Unused learning balances do not roll over into "
                "the following fiscal year."
            ),
            (
                "New hires are eligible for a one-time new-hire laptop stipend of USD 2,500 to "
                "procure an IT-approved workstation and essential peripherals. Hardware purchased "
                "with this stipend must be enrolled in company MDM before accessing internal repositories."
            ),
            (
                "Itemized receipts are required within 14 business days of completing a trip or "
                "eligible purchase. Submissions missing itemized merchant receipts or manager "
                "cost-center codes will be returned for correction before payout."
            ),
        ],
    },
    {
        "section": "Section 3 — Production Incident SLA & On-Call Escalation",
        "subtitle": "NovaTech Operations Handbook (2026 Edition) | Page 3",
        "paragraphs": [
            (
                "NovaTech maintains strict Production Incident SLA commitments for customer-facing "
                "services. A P1 critical outage affecting core availability or data integrity "
                "requires a 15-minute response acknowledgement from the primary on-call engineer "
                "and a 60-minute mitigation update published to the status page and incident channel."
            ),
            (
                "If the primary responder does not acknowledge a P1 alert within 10 minutes, "
                "PagerDuty automatically escalates to the secondary on-call engineer and the "
                "Engineering Duty Manager. War-room bridges remain active until service metrics "
                "stabilize for 30 consecutive minutes."
            ),
            (
                "A P2 high severity incident representing degraded throughput or partial feature "
                "unavailability requires a 2-hour response SLA and regular progress updates every "
                "4 hours until resolved."
            ),
            (
                "For every P1 and P2 production incident, the incident commander must publish a "
                "blameless post-mortem within 48 hours of resolution, documenting root cause, "
                "timeline, customer impact, and tracked preventive action items."
            ),
        ],
    },
    {
        "section": "Section 4 — Data Privacy & Security Retention Policy",
        "subtitle": "NovaTech Operations Handbook (2026 Edition) | Page 4",
        "paragraphs": [
            (
                "Security and customer trust govern all data handling workflows at NovaTech. "
                "Customer audit logs are retained for 365 days in immutable append-only storage "
                "to support SOC 2 compliance, forensic review, and enterprise governance inquiries, "
                "after which logs are cryptographically purged."
            ),
            (
                "All personally identifiable information (PII) and tenant secrets must be encrypted "
                "with AES-256 at rest using KMS-managed rotating keys and protected with TLS 1.3 "
                "in transit across both public endpoints and internal service-to-service meshes."
            ),
            (
                "NovaTech enforces a strict zero production data in local developer laptops rule. "
                "Engineers must use anonymized synthetic fixtures or ephemeral staging snapshots "
                "inside isolated cloud sandboxes when reproducing customer bugs."
            ),
            (
                "Any suspected security exposure, credential leak, or unauthorized PII access "
                "must be reported immediately to the Security Operations channel within 1 hour "
                "of discovery to initiate containment."
            ),
        ],
    },
]

CLOUDFLOW_MARKDOWN = """# CloudFlow Webhook API Guide (v2.4)

## Overview
CloudFlow delivers real-time event notifications over HTTPS `POST` webhooks whenever workflow executions, billing transitions, or document indexing jobs change state. Consumers should validate signatures, enforce idempotent processing, and respect workspace rate limits.

## API Rate Limits
Each CloudFlow workspace is allotted a sustained API rate limit of **120 requests per minute** per workspace across REST and webhook management endpoints. Burst traffic exceeding 120 requests per minute receives HTTP `429 Too Many Requests` along with a `Retry-After` response header indicating the cooldown window in seconds.

## Webhook Signature Verification (HMAC-SHA256)
Every outbound webhook request includes the `X-CloudFlow-Signature` HTTP header computed as a hex-encoded HMAC-SHA256 digest of the raw UTF-8 request body signed with your workspace webhook secret.

```http
POST /webhooks/cloudflow HTTP/1.1
Content-Type: application/json
X-CloudFlow-Signature: sha256=9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08
X-Idempotency-Key: evt_01J9M4X8Q7K2P9R5T3V6W8Y0Z1
```

Always compare the computed HMAC-SHA256 digest against `X-CloudFlow-Signature` using a constant-time comparison function (`hmac.compare_digest`) to prevent timing attacks, and reject any payload whose signature fails verification with HTTP `401 Unauthorized`.

## Exponential Retry Schedule
If your webhook receiver returns a non-2xx HTTP status code or times out after 10 seconds, CloudFlow automatically retries delivery using an exponential retry schedule of **`1m, 5m, 30m, 2h`** (1 minute, 5 minutes, 30 minutes, and 2 hours after the preceding attempt). After all 4 retry attempts fail, the event is routed to the workspace Dead Letter Queue (DLQ) for manual replay.

## Idempotency & Duplicate Protection
Because network timeouts can cause duplicate webhook deliveries, CloudFlow attaches a unique `X-Idempotency-Key` header to every event delivery and preserves the exact same `X-Idempotency-Key` across retries. Store processed idempotency keys in a fast deduplication store (such as Redis or a unique database constraint) for at least 24 hours so repeated deliveries are safely acknowledged with HTTP `200 OK` without double-executing side effects.
"""


def generate_pdf(output_path: Path) -> Path:
    """Create the 4-page NovaTech Operations Handbook PDF deterministically."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(output_path), pagesize=letter, pageCompression=0)
    pdf.setTitle("NovaTech Operations Handbook 2026")
    pdf.setAuthor("NovaTech People & Engineering Operations")

    width, height = letter
    margin_x = 64

    for page_index, page in enumerate(HANDBOOK_PAGES, start=1):
        # Header banner
        pdf.setFont("Helvetica-Bold", 16)
        pdf.drawString(margin_x, height - 68, str(page["section"]))

        pdf.setFont("Helvetica", 10)
        pdf.drawString(margin_x, height - 88, str(page["subtitle"]))

        pdf.line(margin_x, height - 98, width - margin_x, height - 98)

        # Body paragraphs
        y_cursor = height - 128
        pdf.setFont("Helvetica", 11)
        for paragraph in page["paragraphs"]:  # type: ignore[union-attr]
            wrapped_lines = textwrap.wrap(str(paragraph), width=82, break_on_hyphens=False)
            for line in wrapped_lines:
                pdf.drawString(margin_x, y_cursor, line)
                y_cursor -= 17
            y_cursor -= 14

        # Footer
        pdf.setFont("Helvetica", 9)
        pdf.drawString(
            margin_x,
            46,
            f"NovaTech Internal Operations Handbook 2026 — Confidential | Page {page_index} of {len(HANDBOOK_PAGES)}",
        )
        pdf.showPage()

    pdf.save()
    return output_path


def generate_markdown(output_path: Path) -> Path:
    """Write the CloudFlow Webhook API Guide markdown specification."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(CLOUDFLOW_MARKDOWN.strip() + "\n", encoding="utf-8")
    return output_path


def generate_all_samples(target_dir: Path | None = None) -> tuple[Path, Path]:
    """Generate both sample documents if needed and return their paths."""
    out_dir = target_dir or SAMPLES_DIR
    pdf_path = generate_pdf(out_dir / PDF_FILENAME)
    md_path = generate_markdown(out_dir / MD_FILENAME)
    return pdf_path, md_path


if __name__ == "__main__":
    pdf_file, md_file = generate_all_samples()
    print(f"Generated PDF sample: {pdf_file} ({pdf_file.stat().st_size} bytes)")
    print(f"Generated MD sample:  {md_file} ({md_file.stat().st_size} bytes)")

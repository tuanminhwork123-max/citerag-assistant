# CloudFlow Webhook API Guide (v2.4)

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

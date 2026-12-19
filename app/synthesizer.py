"""Grounded answer synthesis with inline citations and optional Gemini LLM enhancement."""

from __future__ import annotations

import asyncio
import logging
import re

import httpx

from app.ingestor import is_section_heading
from app.models import AnswerResponse, Citation
from app.retriever import HybridIndex, ScoredChunk, extract_substantive_tokens, tokenize_for_bm25

logger = logging.getLogger(__name__)

ABSTENTION_MESSAGE = (
    "I could not find verified information answering this question in the indexed documents. "
    "Please upload a relevant policy or technical specification, or ask about an indexed topic."
)

GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_ENDPOINT = (
    f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
)


_PAGE_BANNER_RE = re.compile(r"(?m)^[^.!?\n]*\|\s*Page\s+\d+(?:\s+of\s+\d+)?\s*$")


def _strip_footer_noise(text: str) -> str:
    """Remove repetitive PDF page headers/footers from citation excerpts for clean UI display."""
    cleaned = _PAGE_BANNER_RE.sub("", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned


def _split_sentences(text: str) -> list[str]:
    """Split chunk text into clean readable sentences for extractive synthesis."""
    # Remove full fenced code blocks and page header/footer banners before sentence splitting
    cleaned = re.sub(r"```[\s\S]*?```", "", _strip_footer_noise(text))
    cleaned = re.sub(r"```[a-zA-Z0-9_-]*", "", cleaned)
    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    sentences: list[str] = []
    for para in paragraphs:
        # Skip pure section title lines (e.g., "Section 2 — ..." or "## API Rate Limits")
        if para.startswith("#") or is_section_heading(para):
            continue
        parts = re.split(r"(?<=[.!?])\s+", para)
        for part in parts:
            s = part.strip()
            if len(s) >= 20:
                sentences.append(s)
    return sentences


def _build_excerpt(chunk_text: str, query_tokens: set[str], max_chars: int = 360) -> str:
    """Return a clean, focused verbatim excerpt from the source chunk."""
    cleaned = _strip_footer_noise(chunk_text)
    sentences = _split_sentences(cleaned)
    if sentences:
        scored = []
        for idx, sent in enumerate(sentences):
            toks = set(tokenize_for_bm25(sent))
            overlap = len(toks & query_tokens)
            scored.append((overlap, idx, sent))
        scored.sort(key=lambda x: (-x[0], x[1]))

        best_idx = scored[0][1]
        chosen = [sentences[best_idx]]
        if best_idx > 0 and len(sentences[best_idx - 1]) + len(chosen[0]) + 1 <= max_chars:
            chosen.insert(0, sentences[best_idx - 1])
        elif (
            best_idx + 1 < len(sentences)
            and len(chosen[0]) + len(sentences[best_idx + 1]) + 1 <= max_chars
        ):
            chosen.append(sentences[best_idx + 1])

        excerpt = " ".join(chosen)
        if len(excerpt) > max_chars:
            excerpt = excerpt[:max_chars].rsplit(" ", 1)[0] + "…"
        return excerpt

    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rsplit(" ", 1)[0] + "…"


def _synthesize_extractive(
    question: str,
    hits: list[ScoredChunk],
) -> tuple[str, list[Citation], list[ScoredChunk]]:
    """Build a concise, deterministic grounded answer with inline [1], [2] citations."""
    query_tokens = set(extract_substantive_tokens(question))
    citations: list[Citation] = []
    cited_hits: list[ScoredChunk] = []
    answer_parts: list[str] = []
    used_sentences: set[str] = set()

    for hit in hits:
        chunk = hit.chunk
        sentences = _split_sentences(chunk.text)
        if not sentences:
            fallback_text = _strip_footer_noise(chunk.text)[:260].strip()
            if fallback_text:
                cite_idx = len(citations) + 1
                citations.append(
                    Citation(
                        index=cite_idx,
                        doc_id=chunk.doc_id,
                        filename=chunk.filename,
                        page_number=chunk.page_number,
                        excerpt=_build_excerpt(chunk.text, query_tokens),
                        score=hit.score,
                    )
                )
                cited_hits.append(hit)
                answer_parts.append(f"{fallback_text} [{cite_idx}]")
            continue

        # Score sentences in this chunk by substantive query token overlap
        ranked_sentences: list[tuple[int, int, str]] = []
        for s_idx, sent in enumerate(sentences):
            if sent in used_sentences:
                continue
            sent_tokens = set(tokenize_for_bm25(sent))
            overlap = len(sent_tokens & query_tokens)
            # Slight preference for sentences containing numeric policies, headers, or SLAs
            has_specifics = 1 if re.search(r"(\d+|USD|X-[A-Za-z-]+|HMAC|AES|TLS|P[12])", sent) else 0
            ranked_sentences.append((overlap * 3 + has_specifics, -s_idx, sent))

        ranked_sentences.sort(reverse=True)
        if not ranked_sentences:
            continue

        # Take up to 2 top sentences for the primary hit if only 1 citation exists,
        # otherwise 1 crisp sentence per citation to keep multi-source answers tight.
        take_count = 2 if len(hits) == 1 else 1
        picked_for_hit: list[str] = []
        for score_val, _, sent in ranked_sentences:
            if len(picked_for_hit) >= take_count:
                break
            if score_val == 0 and picked_for_hit:
                break
            used_sentences.add(sent)
            picked_for_hit.append(sent)

        if picked_for_hit:
            cite_idx = len(citations) + 1
            citations.append(
                Citation(
                    index=cite_idx,
                    doc_id=chunk.doc_id,
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                    excerpt=_build_excerpt(chunk.text, query_tokens),
                    score=hit.score,
                )
            )
            cited_hits.append(hit)
            combined = " ".join(picked_for_hit).rstrip()
            # Ensure inline citation appears cleanly at the end of the grounded statement
            if combined.endswith((".", "!", "?")):
                answer_parts.append(f"{combined[:-1]} [{cite_idx}]{combined[-1]}")
            else:
                answer_parts.append(f"{combined} [{cite_idx}].")

    if not answer_parts:
        # Defensive fallback using first hit excerpt
        first_hit = hits[0]
        first_chunk = first_hit.chunk
        first_citation = Citation(
            index=1,
            doc_id=first_chunk.doc_id,
            filename=first_chunk.filename,
            page_number=first_chunk.page_number,
            excerpt=_build_excerpt(first_chunk.text, query_tokens),
            score=first_hit.score,
        )
        citations = [first_citation]
        cited_hits = [first_hit]
        answer_text = f"{first_citation.excerpt} [1]"
    else:
        answer_text = " ".join(answer_parts)

    return answer_text, citations, cited_hits


async def _synthesize_with_gemini(
    question: str,
    citations: list[Citation],
    hits: list[ScoredChunk],
    api_key: str,
) -> str | None:
    """Call Gemini REST API with strict grounding prompt; return None on any failure."""
    context_blocks = []
    for citation, hit in zip(citations, hits):
        context_blocks.append(
            f"[{citation.index}] Source: {citation.filename} (Page {citation.page_number})\n"
            f"{_strip_footer_noise(hit.chunk.text)}"
        )
    joined_context = "\n\n".join(context_blocks)

    system_instruction = (
        "You are CiteRAG Assistant, an enterprise document Q&A engine. "
        "Answer the user's question using ONLY the verified source excerpts provided below. "
        "Cite every factual claim inline using the bracket notation [1], [2], etc. "
        "Do NOT invent facts, numbers, or policies not explicitly present in the sources. "
        "Keep the response concise (2-4 sentences)."
    )
    user_prompt = f"Verified Sources:\n{joined_context}\n\nQuestion: {question}\n\nGrounded Answer:"

    payload = {
        "system_instruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 320,
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(
                GEMINI_ENDPOINT,
                headers={"x-goog-api-key": api_key},
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            candidates = data.get("candidates") or []
            if not candidates:
                return None
            parts = candidates[0].get("content", {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts).strip()
            return text or None
    except httpx.HTTPStatusError as exc:
        logger.warning(
            "Gemini synthesis failed (%s, status=%s); falling back to hybrid-extractive.",
            type(exc).__name__,
            exc.response.status_code,
        )
        return None
    except Exception as exc:
        logger.warning(
            "Gemini synthesis failed (%s); falling back to hybrid-extractive.",
            type(exc).__name__,
        )
        return None


async def answer_question(
    question: str,
    index: HybridIndex,
    top_k: int = 3,
    api_key: str | None = None,
    prefer_llm: bool = False,
) -> AnswerResponse:
    """Retrieve grounded chunks, enforce abstention guardrail, and synthesize cited answer."""
    retrieval = await asyncio.to_thread(index.search, question, top_k=top_k)

    if retrieval.abstained or not retrieval.hits:
        return AnswerResponse(
            question=question,
            answer=ABSTENTION_MESSAGE,
            abstained=True,
            confidence=retrieval.confidence,
            engine="guardrail-abstention",
            citations=[],
        )

    extractive_answer, citations, cited_hits = _synthesize_extractive(question, retrieval.hits)

    if prefer_llm and api_key and api_key.strip():
        llm_answer = await _synthesize_with_gemini(
            question=question,
            citations=citations,
            hits=cited_hits,
            api_key=api_key.strip(),
        )
        if llm_answer:
            return AnswerResponse(
                question=question,
                answer=llm_answer,
                abstained=False,
                confidence=retrieval.confidence,
                engine=f"gemini-rag ({GEMINI_MODEL})",
                citations=citations,
            )

    return AnswerResponse(
        question=question,
        answer=extractive_answer,
        abstained=False,
        confidence=retrieval.confidence,
        engine="hybrid-extractive",
        citations=citations,
    )

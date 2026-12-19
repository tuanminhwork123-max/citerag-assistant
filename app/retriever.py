"""Lightweight Hybrid BM25 + TF-IDF Cosine Retriever with Strict Abstention Guardrails.

Designed to run comfortably inside 512 MB cloud containers (no GPU, no heavy
neural embedding models) while enforcing OOV-aware topic coverage checks so
out-of-domain and entity-trap queries cleanly abstain instead of hallucinating.
"""

from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.models import DocumentChunk, DocumentInfo

# Guardrail thresholds (calibrated for enterprise handbook / technical spec Q&A)
ABSTENTION_THRESHOLD: float = 0.26
MIN_CORPUS_COVERAGE: float = 0.42

# In-memory capacity limits to stay comfortably inside 512 MB free-tier containers
MAX_DOCUMENTS: int = 20
MAX_TOTAL_CHUNKS: int = 2000

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "please",
        "s",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "tell",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "us",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
    }
)

# Generic document meta-words that should not falsely satisfy topic grounding
# when substantive topic terms (e.g., "cryptocurrency", "trading") are absent.
GENERIC_META_TERMS: frozenset[str] = frozenset(
    {
        "policy",
        "policies",
        "guideline",
        "guidelines",
        "guide",
        "handbook",
        "manual",
        "document",
        "documents",
        "doc",
        "docs",
        "rule",
        "rules",
        "company",
        "organization",
        "internal",
        "standard",
        "info",
        "information",
        "detail",
        "details",
        "explain",
        "describe",
        "list",
        "give",
        "show",
        "find",
        "section",
        "page",
        "spec",
        "specification",
    }
)

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _normalize_token(token: str) -> str:
    """Lightweight plural normalization for lexical & coverage matching."""
    if len(token) > 4:
        if token.endswith("ies"):
            return token[:-3] + "y"
        if token.endswith("s") and not token.endswith(("ss", "us", "is")):
            return token[:-1]
    return token


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text into lowercase normalized content tokens for BM25."""
    raw = TOKEN_PATTERN.findall(text.lower())
    return [_normalize_token(t) for t in raw if len(t) >= 2 and t not in STOPWORDS]


def extract_substantive_tokens(text: str) -> list[str]:
    """Extract unique substantive topic tokens (excluding stopwords & generic meta-words)."""
    tokens = tokenize_for_bm25(text)
    filtered = [t for t in tokens if t not in GENERIC_META_TERMS]
    chosen = filtered if filtered else tokens
    # Preserve order while deduplicating
    seen: set[str] = set()
    unique: list[str] = []
    for tok in chosen:
        if tok not in seen:
            seen.add(tok)
            unique.append(tok)
    return unique


@dataclass(frozen=True)
class ScoredChunk:
    """A single retrieved chunk with its hybrid and component scores."""

    chunk: DocumentChunk
    score: float
    bm25_score: float
    tfidf_score: float
    matched_tokens: tuple[str, ...]


@dataclass(frozen=True)
class RetrievalResult:
    """Outcome of a hybrid retrieval call including abstention decision."""

    hits: list[ScoredChunk]
    abstained: bool
    confidence: float
    reason: str


@dataclass(frozen=True)
class _IndexState:
    """Immutable snapshot of indexed documents and retrieval structures."""

    documents: dict[str, DocumentInfo]
    chunks: tuple[DocumentChunk, ...]
    chunk_tokens: tuple[tuple[str, ...], ...]
    chunk_token_sets: tuple[frozenset[str], ...]
    token_df: dict[str, int]
    bm25: BM25Okapi | None
    vectorizer: TfidfVectorizer | None
    tfidf_matrix: object


class HybridIndex:
    """In-memory hybrid BM25 + TF-IDF cosine retrieval index with abstention guardrails."""

    def __init__(self) -> None:
        self._write_lock = threading.Lock()
        self._state = _IndexState(
            documents={},
            chunks=(),
            chunk_tokens=(),
            chunk_token_sets=(),
            token_df={},
            bm25=None,
            vectorizer=None,
            tfidf_matrix=None,
        )

    @staticmethod
    def _build_state(
        documents: dict[str, DocumentInfo],
        chunks: list[DocumentChunk],
    ) -> _IndexState:
        """Build a new immutable index snapshot without mutating live state."""
        chunk_tuple = tuple(chunks)
        chunk_tokens = tuple(tuple(tokenize_for_bm25(c.text)) for c in chunk_tuple)
        chunk_token_sets = tuple(frozenset(toks) for toks in chunk_tokens)

        df: dict[str, int] = {}
        for token_set in chunk_token_sets:
            for tok in token_set:
                df[tok] = df.get(tok, 0) + 1

        if not chunk_tuple:
            return _IndexState(
                documents=documents,
                chunks=chunk_tuple,
                chunk_tokens=chunk_tokens,
                chunk_token_sets=chunk_token_sets,
                token_df=df,
                bm25=None,
                vectorizer=None,
                tfidf_matrix=None,
            )

        # BM25 requires non-empty token lists; keep a sentinel if a chunk had only stopwords
        safe_corpus = [list(toks) if toks else ["__empty__"] for toks in chunk_tokens]
        bm25 = BM25Okapi(safe_corpus)

        corpus_texts = [c.text for c in chunk_tuple]
        vectorizer: TfidfVectorizer | None = None
        tfidf_matrix: object = None
        primary = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9_-]+\b",
        )
        try:
            tfidf_matrix = primary.fit_transform(corpus_texts)
            vectorizer = primary
        except ValueError:
            # Fallback if corpus contains only English stopwords or single-character tokens
            fallback = TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                token_pattern=r"(?u)\b\w+\b",
            )
            try:
                tfidf_matrix = fallback.fit_transform(corpus_texts)
                vectorizer = fallback
            except ValueError:
                vectorizer = None
                tfidf_matrix = None

        return _IndexState(
            documents=documents,
            chunks=chunk_tuple,
            chunk_tokens=chunk_tokens,
            chunk_token_sets=chunk_token_sets,
            token_df=df,
            bm25=bm25,
            vectorizer=vectorizer,
            tfidf_matrix=tfidf_matrix,
        )

    def add_document(self, doc_info: DocumentInfo, chunks: list[DocumentChunk]) -> DocumentInfo:
        """Add an ingested document and its chunks to the index atomically."""
        with self._write_lock:
            current = self._state
            if len(current.documents) >= MAX_DOCUMENTS:
                raise ValueError(
                    f"Document limit reached ({MAX_DOCUMENTS} documents max). "
                    "Remove an existing document before uploading another."
                )
            if len(current.chunks) + len(chunks) > MAX_TOTAL_CHUNKS:
                raise ValueError(
                    f"Knowledge base size limit exceeded ({MAX_TOTAL_CHUNKS} sections max). "
                    "Upload a smaller document or remove existing documents."
                )
            new_documents = dict(current.documents)
            new_documents[doc_info.doc_id] = doc_info
            new_chunks = list(current.chunks) + list(chunks)
            self._state = self._build_state(new_documents, new_chunks)
            return doc_info

    def remove_document(self, doc_id: str) -> bool:
        """Remove a document and all of its chunks from the index atomically."""
        with self._write_lock:
            current = self._state
            if doc_id not in current.documents:
                return False
            new_documents = {k: v for k, v in current.documents.items() if k != doc_id}
            new_chunks = [c for c in current.chunks if c.doc_id != doc_id]
            self._state = self._build_state(new_documents, new_chunks)
            return True

    def list_documents(self) -> list[DocumentInfo]:
        """Return all currently indexed documents in insertion order."""
        return list(self._state.documents.values())

    @property
    def chunk_count(self) -> int:
        return len(self._state.chunks)

    def search(self, query: str, top_k: int = 3) -> RetrievalResult:
        """Retrieve top_k grounded chunks or abstain cleanly when query is unsupported."""
        state = self._state
        cleaned_query = (query or "").strip()
        if (
            not cleaned_query
            or not state.chunks
            or state.bm25 is None
            or state.vectorizer is None
            or state.tfidf_matrix is None
        ):
            return RetrievalResult(
                hits=[],
                abstained=True,
                confidence=0.0,
                reason="No indexed documents available or empty query.",
            )

        query_bm25_tokens = tokenize_for_bm25(cleaned_query)
        substantive_tokens = extract_substantive_tokens(cleaned_query)
        if not substantive_tokens:
            return RetrievalResult(
                hits=[],
                abstained=True,
                confidence=0.0,
                reason="Query lacks substantive topic terms.",
            )

        num_chunks = len(state.chunks)

        # Compute IDF rarity weight per substantive query token.
        # Out-of-vocabulary tokens (df == 0) receive maximum weight so missing
        # core topic words (e.g., "cryptocurrency", "trading") strongly penalize coverage.
        def token_weight(tok: str) -> float:
            df = state.token_df.get(tok, 0)
            return math.log((num_chunks + 1.0) / (df + 1.0)) + 0.25

        total_query_weight = sum(token_weight(t) for t in substantive_tokens)
        in_vocab_tokens = [t for t in substantive_tokens if state.token_df.get(t, 0) > 0]
        corpus_coverage = (
            sum(token_weight(t) for t in in_vocab_tokens) / total_query_weight
            if total_query_weight > 0
            else 0.0
        )

        # Guardrail Stage 1: Corpus-level topic coverage check
        if not in_vocab_tokens or corpus_coverage < MIN_CORPUS_COVERAGE:
            return RetrievalResult(
                hits=[],
                abstained=True,
                confidence=round(min(0.25, corpus_coverage * 0.5), 4),
                reason=(
                    f"Insufficient topic term coverage in indexed documents "
                    f"({corpus_coverage:.2f} < {MIN_CORPUS_COVERAGE:.2f})."
                ),
            )

        # Lexical BM25 scoring
        raw_bm25_scores = np.asarray(state.bm25.get_scores(query_bm25_tokens), dtype=float)
        # TF-IDF (unigram + bigram) cosine similarity
        query_vec = state.vectorizer.transform([cleaned_query])
        tfidf_scores = cosine_similarity(query_vec, state.tfidf_matrix).ravel()

        scored_candidates: list[ScoredChunk] = []
        for idx, chunk in enumerate(state.chunks):
            chunk_set = state.chunk_token_sets[idx]
            matched = tuple(t for t in substantive_tokens if t in chunk_set)
            if not matched:
                continue

            matched_weight = sum(token_weight(t) for t in matched)
            chunk_coverage = matched_weight / total_query_weight if total_query_weight > 0 else 0.0

            bm25_raw = max(0.0, float(raw_bm25_scores[idx]))
            # Smooth saturation into [0, 1) so single-document corpora stay well-calibrated
            bm25_norm = bm25_raw / (bm25_raw + 2.5) if bm25_raw > 0.0 else 0.0
            tfidf_val = max(0.0, min(1.0, float(tfidf_scores[idx])))

            # Hybrid fusion calibrated by corpus-level OOV coverage
            raw_hybrid = 0.45 * tfidf_val + 0.30 * bm25_norm + 0.25 * chunk_coverage
            calibrated = max(0.0, min(1.0, raw_hybrid * (0.30 + 0.70 * corpus_coverage)))

            scored_candidates.append(
                ScoredChunk(
                    chunk=chunk,
                    score=round(calibrated, 4),
                    bm25_score=round(bm25_norm, 4),
                    tfidf_score=round(tfidf_val, 4),
                    matched_tokens=matched,
                )
            )

        scored_candidates.sort(key=lambda item: item.score, reverse=True)

        if not scored_candidates:
            return RetrievalResult(
                hits=[],
                abstained=True,
                confidence=0.0,
                reason="No document chunks matched the query topic.",
            )

        top_hit = scored_candidates[0]

        # Guardrail Stage 2: Ensure non-entity / specific topic support on top hit
        # Prevents matching solely on a ubiquitous company/filename token.
        ubiquitous_limit = max(2, int(num_chunks * 0.6))
        specific_matches_union: set[str] = set()
        for cand in scored_candidates[: max(top_k, 3)]:
            for tok in cand.matched_tokens:
                if state.token_df.get(tok, 0) <= ubiquitous_limit or num_chunks <= 2:
                    specific_matches_union.add(tok)

        if not specific_matches_union and top_hit.tfidf_score < 0.25:
            return RetrievalResult(
                hits=[],
                abstained=True,
                confidence=round(min(0.24, top_hit.score), 4),
                reason="Only ubiquitous entity terms matched; no specific topic evidence found.",
            )

        # Guardrail Stage 3: Calibrated hybrid confidence threshold
        if top_hit.score < ABSTENTION_THRESHOLD:
            return RetrievalResult(
                hits=[],
                abstained=True,
                confidence=round(top_hit.score, 4),
                reason=(
                    f"Top retrieval confidence ({top_hit.score:.2f}) fell below "
                    f"abstention threshold ({ABSTENTION_THRESHOLD:.2f})."
                ),
            )

        # Select top_k relevant hits while encouraging coverage of distinct query aspects
        # and suppressing redundant or weakly related padding chunks.
        floor_score = max(0.22, top_hit.score * 0.55)
        eligible = [c for c in scored_candidates if c.score >= floor_score]

        selected: list[ScoredChunk] = []
        covered_tokens: set[str] = set()
        page_covered_tokens: dict[tuple[str, int], set[str]] = {}
        remaining = list(eligible)
        needs_sort = False

        def marginal_rank(cand: ScoredChunk) -> float:
            new_tokens = [t for t in cand.matched_tokens if t not in covered_tokens]
            novelty_bonus = 0.22 * (len(new_tokens) / max(1, len(substantive_tokens)))
            return cand.score + novelty_bonus

        while remaining and len(selected) < top_k:
            if not selected:
                best = remaining.pop(0)
            else:
                if needs_sort:
                    remaining.sort(key=marginal_rank, reverse=True)
                    needs_sort = False
                best = remaining.pop(0)

                new_tokens = [t for t in best.matched_tokens if t not in covered_tokens]
                # Skip redundant sibling chunk on the same page if it adds no new tokens
                page_key = (best.chunk.doc_id, best.chunk.page_number)
                existing_page_toks = page_covered_tokens.get(page_key, set())
                if existing_page_toks and set(best.matched_tokens).issubset(existing_page_toks):
                    continue
                # Skip weak cross-document padding if all of its matched tokens are already covered
                if not new_tokens and best.score < top_hit.score * 0.75:
                    continue

            selected.append(best)
            prev_covered = len(covered_tokens)
            covered_tokens.update(best.matched_tokens)
            if len(covered_tokens) > prev_covered:
                needs_sort = True
            page_key = (best.chunk.doc_id, best.chunk.page_number)
            page_covered_tokens.setdefault(page_key, set()).update(best.matched_tokens)

        # Calibrated response confidence reflecting both top chunk strength and aspect coverage
        union_coverage = (
            sum(token_weight(t) for t in covered_tokens) / total_query_weight
            if total_query_weight > 0
            else 0.0
        )
        confidence = round(min(0.99, max(top_hit.score, 0.55 * top_hit.score + 0.45 * union_coverage)), 4)

        return RetrievalResult(
            hits=selected,
            abstained=False,
            confidence=confidence,
            reason="Grounded evidence verified.",
        )

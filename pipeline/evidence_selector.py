"""
Step 5 — Evidence Selector

After retrieval, we may have many raw chunks per claim. This module:
  1. Removes near-duplicate chunks (cosine similarity > threshold)
  2. Keeps only the top MAX_SELECTED_CHUNKS by hybrid_score
  3. Trims each chunk's text to the most relevant sentences

Returns ClaimWithEvidence objects with a pruned raw_chunks list.
"""

import logging
import os
import re
from typing import Optional

from models.schemas import ClaimWithEvidence, EvidenceChunk

logger = logging.getLogger(__name__)

MAX_SELECTED_CHUNKS = int(os.getenv("MAX_SELECTED_CHUNKS", "5"))
DEDUP_THRESHOLD = 0.92  # cosine similarity above this = near-duplicate
MAX_CHUNK_SENTENCES = 4  # max sentences to keep per chunk


def select_evidence(claims_with_evidence: list[ClaimWithEvidence]) -> list[ClaimWithEvidence]:
    """
    Prune and clean evidence chunks for each claim.
    Returns the same list structure with trimmed raw_chunks.
    """
    results = []
    for cwe in claims_with_evidence:
        selected_chunks = _select_for_claim(cwe.claim_text, cwe.raw_chunks)
        results.append(ClaimWithEvidence(
            claim_id=cwe.claim_id,
            claim_text=cwe.claim_text,
            claim_type=cwe.claim_type,
            importance=cwe.importance,
            queries=cwe.queries,
            raw_chunks=selected_chunks,
        ))
    return results


def _select_for_claim(claim_text: str, chunks: list[EvidenceChunk]) -> list[EvidenceChunk]:
    """Dedup, trim, and select the best evidence chunks for a single claim."""
    if not chunks:
        return []

    # Step 1: Remove near-duplicate chunks
    deduped = _deduplicate(chunks)

    # Step 2: Take top N by hybrid_score (already sorted from retriever)
    top_chunks = deduped[:MAX_SELECTED_CHUNKS]

    # Step 3: Trim each chunk to most relevant sentences
    trimmed = [_trim_chunk(chunk, claim_text) for chunk in top_chunks]

    logger.debug(
        "Evidence selection: %d → %d → %d chunks",
        len(chunks), len(deduped), len(trimmed)
    )
    return trimmed


def _deduplicate(chunks: list[EvidenceChunk]) -> list[EvidenceChunk]:
    """
    Remove near-duplicate chunks using cosine similarity on TF-IDF vectors.
    Keeps the first occurrence (higher-ranked chunk) when duplicates are found.
    Falls back to exact URL dedup if sklearn is unavailable.
    """
    if len(chunks) <= 1:
        return chunks

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np

        texts = [chunk.text for chunk in chunks]
        vectorizer = TfidfVectorizer(max_features=500, stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(texts)

        kept_indices = []
        for i in range(len(chunks)):
            is_dup = False
            for j in kept_indices:
                sim = cosine_similarity(tfidf_matrix[i], tfidf_matrix[j])[0][0]
                if sim >= DEDUP_THRESHOLD:
                    is_dup = True
                    break
            if not is_dup:
                kept_indices.append(i)

        return [chunks[i] for i in kept_indices]

    except ImportError:
        logger.warning("sklearn not available; falling back to URL-based dedup")
        seen_urls: set[str] = set()
        result = []
        for chunk in chunks:
            if chunk.url not in seen_urls:
                seen_urls.add(chunk.url)
                result.append(chunk)
        return result
    except Exception as e:
        logger.warning("Deduplication failed: %s. Returning all chunks.", str(e))
        return chunks


def _trim_chunk(chunk: EvidenceChunk, claim_text: str) -> EvidenceChunk:
    """
    Trim chunk text to the most relevant sentences relative to the claim.

    Strategy: Score each sentence by keyword overlap with the claim,
    keep top MAX_CHUNK_SENTENCES sentences in their original order.
    """
    text = chunk.text.strip()
    sentences = _split_sentences(text)

    if len(sentences) <= MAX_CHUNK_SENTENCES:
        return chunk  # no trimming needed

    claim_keywords = set(
        w.lower() for w in re.findall(r"\b[a-zA-Z0-9]{3,}\b", claim_text)
    )

    # Score each sentence by keyword overlap
    scored = []
    for i, sentence in enumerate(sentences):
        sent_words = set(w.lower() for w in re.findall(r"\b[a-zA-Z0-9]{3,}\b", sentence))
        overlap = len(claim_keywords & sent_words)
        scored.append((i, overlap, sentence))

    # Pick top MAX_CHUNK_SENTENCES by overlap, preserve original order
    top = sorted(scored, key=lambda x: x[1], reverse=True)[:MAX_CHUNK_SENTENCES]
    top_sorted = sorted(top, key=lambda x: x[0])  # restore original order

    trimmed_text = " ".join(s[2] for s in top_sorted)

    return EvidenceChunk(
        text=trimmed_text,
        url=chunk.url,
        source_name=chunk.source_name,
        domain_weight=chunk.domain_weight,
        bm25_score=chunk.bm25_score,
        embed_score=chunk.embed_score,
        hybrid_score=chunk.hybrid_score,
    )


def _split_sentences(text: str) -> list[str]:
    """Simple sentence splitter — splits on . ! ? followed by whitespace."""
    raw = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in raw if s.strip()]

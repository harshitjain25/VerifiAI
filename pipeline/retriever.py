"""
Step 4 — Retriever

Hybrid retrieval combining:
  A) BM25 (keyword-based, great for exact names/dates/numbers)
  B) Dense embeddings (semantic, great for paraphrases)

For each claim, runs all its search queries via Tavily/search_client,
collects raw chunks, then re-ranks them using the hybrid score formula:

  hybrid_score = domain_weight × (alpha × bm25_normalized + (1-alpha) × embed_cosine)

where alpha = 0.4 (configurable via RETRIEVAL_ALPHA env var).
"""

import logging
import os
from typing import Optional

import numpy as np

from models.schemas import ClaimWithEvidence, ClaimWithQueries, EvidenceChunk
from utils.search_client import get_search_client
from utils.trusted_sources import get_allowed_domains

logger = logging.getLogger(__name__)

RETRIEVAL_ALPHA = float(os.getenv("RETRIEVAL_ALPHA", "0.4"))
MAX_RAW_CHUNKS = int(os.getenv("MAX_RAW_CHUNKS", "10"))

# Singleton embedding model (lazy-loaded to avoid startup cost)
_embed_model = None


def retrieve_evidence(claims_with_queries: list[ClaimWithQueries]) -> list[ClaimWithEvidence]:
    """
    For each claim, search all its queries and return ranked evidence chunks.
    """
    if not claims_with_queries:
        return []

    search_client = get_search_client()
    allowed_domains = get_allowed_domains()
    results: list[ClaimWithEvidence] = []

    for cwq in claims_with_queries:
        chunks = _retrieve_for_claim(cwq, search_client, allowed_domains)

        results.append(ClaimWithEvidence(
            claim_id=cwq.claim_id,
            claim_text=cwq.claim_text,
            claim_type=cwq.claim_type,
            importance=cwq.importance,
            queries=cwq.queries,
            raw_chunks=chunks,
        ))

    return results


def _retrieve_for_claim(
    cwq: ClaimWithQueries,
    search_client,
    allowed_domains: list[str],
) -> list[EvidenceChunk]:
    """Search all queries for one claim and return hybrid-ranked chunks."""
    # Collect raw results from all queries, dedup by URL
    seen_urls: set[str] = set()
    all_chunks: list[EvidenceChunk] = []

    for query in cwq.queries:
        try:
            chunks = search_client.search(
                query=query,
                max_results=5,
                allowed_domains=allowed_domains,
            )
            for chunk in chunks:
                if chunk.url not in seen_urls:
                    seen_urls.add(chunk.url)
                    all_chunks.append(chunk)
        except Exception as e:
            logger.warning("Search failed for query '%s': %s", query, str(e))
            continue

    if not all_chunks:
        logger.info("No evidence chunks found for claim: %s", cwq.claim_text[:60])
        return []

    # BM25 re-ranking
    all_chunks = _apply_bm25(cwq.claim_text, all_chunks)

    # Dense embedding re-ranking
    all_chunks = _apply_dense_embedding(cwq.claim_text, all_chunks)

    # Compute hybrid score
    for chunk in all_chunks:
        chunk.hybrid_score = chunk.domain_weight * (
            RETRIEVAL_ALPHA * chunk.bm25_score
            + (1 - RETRIEVAL_ALPHA) * chunk.embed_score
        )

    # Sort by hybrid score descending
    all_chunks.sort(key=lambda c: c.hybrid_score, reverse=True)

    return all_chunks[:MAX_RAW_CHUNKS]


def _apply_bm25(query: str, chunks: list[EvidenceChunk]) -> list[EvidenceChunk]:
    """Score all chunks with BM25 against the claim query and normalize to [0,1]."""
    try:
        from rank_bm25 import BM25Okapi

        tokenized_corpus = [chunk.text.lower().split() for chunk in chunks]
        tokenized_query = query.lower().split()

        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(tokenized_query)

        max_score = max(scores) if scores.any() else 1.0
        if max_score == 0:
            max_score = 1.0

        for chunk, score in zip(chunks, scores):
            chunk.bm25_score = float(score / max_score)

    except ImportError:
        logger.warning("rank-bm25 not installed; BM25 scores will be 0.0")
    except Exception as e:
        logger.warning("BM25 scoring failed: %s", str(e))

    return chunks


def _apply_dense_embedding(query: str, chunks: list[EvidenceChunk]) -> list[EvidenceChunk]:
    """Score all chunks with cosine similarity against the claim query embedding."""
    try:
        model = _get_embed_model()
        if model is None:
            return chunks

        # Encode query and all chunk texts
        texts = [chunk.text for chunk in chunks]
        query_embedding = model.encode(query, convert_to_numpy=True, normalize_embeddings=True)
        chunk_embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)

        # Cosine similarity (embeddings are L2-normalized so dot product = cosine)
        scores = chunk_embeddings @ query_embedding

        for chunk, score in zip(chunks, scores):
            # Clip to [0, 1] (cosine can be negative for opposite meanings)
            chunk.embed_score = float(max(0.0, min(1.0, score)))

    except Exception as e:
        logger.warning("Dense embedding scoring failed: %s", str(e))

    return chunks


def _get_embed_model():
    """Lazy-load the sentence-transformers embedding model."""
    global _embed_model
    if _embed_model is not None:
        return _embed_model

    try:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading embedding model: all-MiniLM-L6-v2")
        _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("Embedding model loaded")
        return _embed_model
    except ImportError:
        logger.warning("sentence-transformers not installed; dense embedding disabled")
        return None
    except Exception as e:
        logger.warning("Failed to load embedding model: %s", str(e))
        return None

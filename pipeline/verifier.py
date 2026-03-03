"""
Step 6 — Verifier

Two-layer verification per claim:
  Layer 1: Embedding cosine similarity (quick filter)
            If similarity < threshold → likely NOT_ENOUGH_INFO
  Layer 2: LLM verifier with full evidence pack
            Returns verdict, confidence, explanation, citations

Returns VerificationResult per claim. Never raises — always returns
NOT_ENOUGH_INFO with confidence=0.0 if anything fails.
"""

import logging
from pathlib import Path
from typing import Optional

from models.schemas import (
    Citation,
    ClaimWithEvidence,
    EvidenceChunk,
    Verdict,
    VerificationResult,
)
from utils.llm_client import get_llm_client

logger = logging.getLogger(__name__)

_PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "verifier.txt"

_SYSTEM_PROMPT = (
    "You are a rigorous fact-checking assistant. "
    "You always respond with valid JSON only, with no additional text or markdown. "
    "Base your verdict ONLY on the provided evidence — never use prior knowledge."
)

# Minimum embedding similarity to proceed to LLM (below this → NEI directly)
_MIN_EMBED_SIMILARITY = 0.15


def verify_claims(claims_with_evidence: list[ClaimWithEvidence]) -> list[VerificationResult]:
    """
    Verify each claim against its evidence pack.
    Returns one VerificationResult per claim.
    """
    results = []
    client = get_llm_client()
    prompt_template = _load_prompt()

    for cwe in claims_with_evidence:
        result = _verify_single_claim(cwe, client, prompt_template)
        results.append(result)

    return results


def _verify_single_claim(
    cwe: ClaimWithEvidence,
    client,
    prompt_template: str,
) -> VerificationResult:
    """Verify one claim. Returns NOT_ENOUGH_INFO on any failure."""

    # ── No evidence at all ────────────────────────────────────────────────────
    if not cwe.raw_chunks:
        return _nei_result(cwe, embed_similarity=None, explanation="No evidence was retrieved for this claim.")

    # ── Layer 1: Embedding similarity check ───────────────────────────────────
    embed_sim = _max_embed_similarity(cwe.claim_text, cwe.raw_chunks)

    if embed_sim is not None and embed_sim < _MIN_EMBED_SIMILARITY:
        return _nei_result(
            cwe,
            embed_similarity=embed_sim,
            explanation=(
                f"Retrieved evidence appears unrelated to the claim "
                f"(max semantic similarity: {embed_sim:.2f})."
            ),
        )

    # ── Layer 2: LLM verification ─────────────────────────────────────────────
    evidence_block = _build_evidence_block(cwe.raw_chunks)
    user_prompt = (
        prompt_template
        .replace("{{CLAIM}}", cwe.claim_text)
        .replace("{{EVIDENCE}}", evidence_block)
    )

    try:
        raw = client.json_completion(
            user_prompt=user_prompt,
            system_prompt=_SYSTEM_PROMPT,
        )
    except Exception as e:
        logger.error("LLM call failed in verifier (claim_id=%s): %s", cwe.claim_id, str(e))
        return _nei_result(cwe, embed_similarity=embed_sim, explanation="Verification failed due to an LLM error.")

    if not raw:
        return _nei_result(cwe, embed_similarity=embed_sim, explanation="LLM returned an empty response.")

    return _parse_verification_result(cwe, raw, embed_sim)


def _parse_verification_result(
    cwe: ClaimWithEvidence,
    raw: dict,
    embed_sim: Optional[float],
) -> VerificationResult:
    """Parse LLM JSON response into a VerificationResult."""

    # Verdict
    raw_verdict = str(raw.get("verdict", "NOT_ENOUGH_INFO")).upper().strip()
    try:
        verdict = Verdict(raw_verdict)
    except ValueError:
        logger.warning("Unknown verdict '%s', defaulting to NOT_ENOUGH_INFO", raw_verdict)
        verdict = Verdict.NOT_ENOUGH_INFO

    # Confidence — clamp to [0, 1]
    try:
        confidence = float(raw.get("confidence", 0.0))
        confidence = max(0.0, min(1.0, confidence))
    except (TypeError, ValueError):
        confidence = 0.0

    # Explanation
    explanation = str(raw.get("explanation", "No explanation provided.")).strip()

    # Citations
    raw_citations = raw.get("citations", [])
    citations = []
    if isinstance(raw_citations, list):
        for c in raw_citations[:3]:
            if not isinstance(c, dict):
                continue
            url = str(c.get("url", "")).strip()
            source_name = str(c.get("source_name", "Unknown")).strip()
            snippet = str(c.get("snippet", "")).strip()
            if url or snippet:
                citations.append(Citation(url=url, source_name=source_name, snippet=snippet))

    return VerificationResult(
        claim_id=cwe.claim_id,
        claim_text=cwe.claim_text,
        claim_type=cwe.claim_type,
        importance=cwe.importance,
        verdict=verdict,
        confidence=confidence,
        explanation=explanation,
        citations=citations,
        embed_similarity=embed_sim,
    )


def _nei_result(
    cwe: ClaimWithEvidence,
    embed_similarity: Optional[float],
    explanation: str,
) -> VerificationResult:
    """Return a NOT_ENOUGH_INFO result with confidence 0."""
    return VerificationResult(
        claim_id=cwe.claim_id,
        claim_text=cwe.claim_text,
        claim_type=cwe.claim_type,
        importance=cwe.importance,
        verdict=Verdict.NOT_ENOUGH_INFO,
        confidence=0.0,
        explanation=explanation,
        citations=[],
        embed_similarity=embed_similarity,
    )


def _build_evidence_block(chunks: list[EvidenceChunk]) -> str:
    """Format evidence chunks into a readable block for the LLM prompt."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(
            f"[Source {i}] {chunk.source_name} ({chunk.url})\n{chunk.text}"
        )
    return "\n\n---\n\n".join(parts)


def _max_embed_similarity(claim_text: str, chunks: list[EvidenceChunk]) -> Optional[float]:
    """Return the maximum embed_score across all chunks, or None if unavailable."""
    scores = [c.embed_score for c in chunks if c.embed_score > 0]
    if not scores:
        return None
    return max(scores)


def _load_prompt() -> str:
    try:
        return _PROMPT_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        logger.error("Verifier prompt not found at %s", _PROMPT_PATH)
        return (
            "Does the evidence support the claim? "
            'Return JSON: {"verdict": "SUPPORTS|REFUTES|NOT_ENOUGH_INFO", '
            '"confidence": 0.0, "explanation": "...", "citations": []}\n\n'
            "CLAIM: {{CLAIM}}\nEVIDENCE: {{EVIDENCE}}"
        )

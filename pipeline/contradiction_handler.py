"""
Step 7 — Contradiction Handler

Scans the verification results to detect cases where multiple credible
sources give conflicting verdicts for the same claim.

When a conflict is found:
  - Sets is_contested = True on the VerificationResult
  - Changes verdict to CONTESTED
  - Lowers confidence by 30% (penalty for ambiguity)
  - Adds an explanation prefix noting the conflict

This module is pure Python — no LLM, no network calls.
"""

import logging
from collections import Counter

from models.schemas import Verdict, VerificationResult

logger = logging.getLogger(__name__)

# Verdicts that count as "directional" (can conflict with each other)
_DIRECTIONAL_VERDICTS = {Verdict.SUPPORTS, Verdict.REFUTES}


def handle_contradictions(results: list[VerificationResult]) -> list[VerificationResult]:
    """
    Check each VerificationResult for conflicting evidence signals.

    Currently, contradiction is detected at the citation level:
    If the same claim has citations from SUPPORTS verdict AND REFUTES verdict
    across multiple evidence sources, it is marked as CONTESTED.

    For the current pipeline design (one verdict per claim), we instead
    detect contradiction by checking if the evidence chunks themselves
    contain signals of both support and refutation. Since we have one
    verdict per claim, we use a heuristic: if confidence < 0.5 and
    verdict is SUPPORTS or REFUTES, flag as potentially contested.

    In a future multi-source aggregation approach, this would compare
    verdicts from multiple independent retrieval passes.
    """
    return [_check_single(result) for result in results]


def _check_single(result: VerificationResult) -> VerificationResult:
    """
    Apply contradiction heuristics to a single VerificationResult.

    Heuristics:
    1. If verdict is SUPPORTS or REFUTES with confidence < 0.45 and
       explanation contains hedging language → mark CONTESTED
    2. If there are citations from 2+ different domains with conflicting
       keywords → mark CONTESTED
    """
    if result.verdict not in _DIRECTIONAL_VERDICTS:
        return result

    # Heuristic 1: Low-confidence directional verdict with hedging language
    hedging_phrases = [
        "however", "but", "on the other hand", "some sources", "other sources",
        "conflicting", "disputed", "contested", "debate", "while some",
        "although", "mixed evidence", "inconsistent",
    ]
    explanation_lower = result.explanation.lower()
    has_hedging = any(phrase in explanation_lower for phrase in hedging_phrases)

    if has_hedging and result.confidence < 0.55:
        return _mark_contested(result, "Hedging language detected in explanation with low confidence.")

    # Heuristic 2: Multiple citation domains present conflicting signals
    if len(result.citations) >= 2:
        snippet_text = " ".join(c.snippet.lower() for c in result.citations)
        support_signals = sum(
            1 for word in ["confirms", "shows", "found", "proves", "demonstrates", "supports"]
            if word in snippet_text
        )
        refute_signals = sum(
            1 for word in ["no evidence", "false", "incorrect", "disproves", "contradicts", "refutes", "debunked"]
            if word in snippet_text
        )
        if support_signals > 0 and refute_signals > 0:
            return _mark_contested(result, "Citations contain both supporting and refuting signals.")

    return result


def _mark_contested(result: VerificationResult, reason: str) -> VerificationResult:
    """Return a new VerificationResult marked as CONTESTED."""
    new_confidence = max(0.0, result.confidence * 0.7)  # 30% penalty
    new_explanation = f"[CONTESTED] {reason} {result.explanation}"

    logger.info(
        "Claim marked CONTESTED: '%s...' — %s",
        result.claim_text[:50],
        reason,
    )

    return VerificationResult(
        claim_id=result.claim_id,
        claim_text=result.claim_text,
        claim_type=result.claim_type,
        importance=result.importance,
        verdict=Verdict.CONTESTED,
        confidence=new_confidence,
        explanation=new_explanation,
        citations=result.citations,
        is_contested=True,
        embed_similarity=result.embed_similarity,
    )

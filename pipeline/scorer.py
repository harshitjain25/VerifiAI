"""
Step 8 — Credibility Scorer

Converts individual claim verdicts into a single post-level credibility score.

Formula (importance-weighted, confidence-adjusted):
  weighted_sum = Σ(importance_weight × verdict_score × confidence)

  verdict_scores: SUPPORTS=+1.0, REFUTES=-1.5, NEI=0.0, CONTESTED=-0.5
  importance_weights: HIGH=3.0, MEDIUM=2.0, LOW=1.0

Normalized to [0, 100]. Label thresholds: HIGH≥70, MEDIUM≥40, LOW<40.
"""

import logging

from models.schemas import (
    CredibilityLabel,
    CredibilityScore,
    Importance,
    Verdict,
    VerdictBreakdown,
    VerificationResult,
)

logger = logging.getLogger(__name__)

_VERDICT_SCORES: dict[Verdict, float] = {
    Verdict.SUPPORTS: +1.0,
    Verdict.REFUTES: -1.5,
    Verdict.NOT_ENOUGH_INFO: 0.0,
    Verdict.CONTESTED: -0.5,
}

_IMPORTANCE_WEIGHTS: dict[Importance, float] = {
    Importance.HIGH: 3.0,
    Importance.MEDIUM: 2.0,
    Importance.LOW: 1.0,
}

_LABEL_HIGH_THRESHOLD = 70.0
_LABEL_MEDIUM_THRESHOLD = 40.0


def compute_credibility_score(results: list[VerificationResult]) -> CredibilityScore:
    """
    Compute a credibility score (0-100) and label from verification results.
    Returns a neutral MEDIUM score of 50 if there are no results.
    """
    if not results:
        return CredibilityScore(
            raw_score=0.0,
            normalized_score=50.0,
            label=CredibilityLabel.MEDIUM,
            breakdown=VerdictBreakdown(),
        )

    breakdown = _compute_breakdown(results)
    raw_score, normalized_score = _compute_score(results)
    label = _compute_label(normalized_score)

    logger.info(
        "Credibility score: %.1f/100 (%s) | supports=%d refutes=%d nei=%d contested=%d",
        normalized_score,
        label.value,
        breakdown.supports_count,
        breakdown.refutes_count,
        breakdown.not_enough_info_count,
        breakdown.contested_count,
    )

    return CredibilityScore(
        raw_score=raw_score,
        normalized_score=normalized_score,
        label=label,
        breakdown=breakdown,
    )


def _compute_score(results: list[VerificationResult]) -> tuple[float, float]:
    """Compute raw and normalized credibility scores."""
    total_weight = sum(_IMPORTANCE_WEIGHTS[r.importance] for r in results)

    if total_weight == 0:
        return 0.0, 50.0

    weighted_sum = sum(
        _IMPORTANCE_WEIGHTS[r.importance]
        * _VERDICT_SCORES[r.verdict]
        * r.confidence
        for r in results
    )

    # Theoretical min: all REFUTES with max weight and full confidence
    min_possible = _VERDICT_SCORES[Verdict.REFUTES] * total_weight  # -1.5 × total_weight
    # Theoretical max: all SUPPORTS with max weight and full confidence
    max_possible = _VERDICT_SCORES[Verdict.SUPPORTS] * total_weight  # +1.0 × total_weight

    if max_possible == min_possible:
        return weighted_sum, 50.0

    normalized = (weighted_sum - min_possible) / (max_possible - min_possible) * 100.0
    normalized = max(0.0, min(100.0, normalized))

    return weighted_sum, round(normalized, 1)


def _compute_label(normalized_score: float) -> CredibilityLabel:
    if normalized_score >= _LABEL_HIGH_THRESHOLD:
        return CredibilityLabel.HIGH
    elif normalized_score >= _LABEL_MEDIUM_THRESHOLD:
        return CredibilityLabel.MEDIUM
    else:
        return CredibilityLabel.LOW


def _compute_breakdown(results: list[VerificationResult]) -> VerdictBreakdown:
    breakdown = VerdictBreakdown()
    for r in results:
        if r.verdict == Verdict.SUPPORTS:
            breakdown.supports_count += 1
        elif r.verdict == Verdict.REFUTES:
            breakdown.refutes_count += 1
        elif r.verdict == Verdict.NOT_ENOUGH_INFO:
            breakdown.not_enough_info_count += 1
        elif r.verdict == Verdict.CONTESTED:
            breakdown.contested_count += 1
    return breakdown

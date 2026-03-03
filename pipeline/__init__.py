"""
VerifiAI Pipeline Orchestrator

Single public API: run_pipeline(text: str) -> PipelineResult

Chains all 9 pipeline modules in order:
  1. input_processor      → ProcessedInput
  2. claim_extractor      → List[Claim]
  3. query_builder        → List[ClaimWithQueries]
  4. retriever            → List[ClaimWithEvidence]
  5. evidence_selector    → List[ClaimWithEvidence] (pruned)
  6. verifier             → List[VerificationResult]
  7. contradiction_handler → List[VerificationResult] (contested flagged)
  8. scorer               → CredibilityScore
  9. bias_detector        → BiasReport
"""

import logging
import time
from datetime import datetime, timezone

from dotenv import load_dotenv

# Load .env early so all modules see the vars
load_dotenv()

from models.schemas import PipelineResult, RunMetadata
from pipeline.bias_detector import detect_bias
from pipeline.claim_extractor import extract_claims
from pipeline.contradiction_handler import handle_contradictions
from pipeline.evidence_selector import select_evidence
from pipeline.input_processor import process_input
from pipeline.query_builder import build_queries
from pipeline.retriever import retrieve_evidence
from pipeline.scorer import compute_credibility_score
from pipeline.verifier import verify_claims

logger = logging.getLogger(__name__)


def run_pipeline(text: str) -> PipelineResult:
    """
    Run the full VerifiAI fact-checking pipeline on the given text.

    Args:
        text: Raw user-provided text (tweet, news article, WhatsApp forward, etc.)

    Returns:
        PipelineResult containing all verdicts, scores, citations, and metadata.
    """
    start_time = time.monotonic()
    logger.info("=== VerifiAI Pipeline START ===")

    # ── Step 1: Input Processing ──────────────────────────────────────────────
    logger.info("[1/9] Processing input...")
    processed = process_input(text)
    logger.info("  → %d chars, %d words, language=%s", processed.char_count, processed.word_count, processed.language)

    # ── Step 2: Claim Extraction ──────────────────────────────────────────────
    logger.info("[2/9] Extracting claims...")
    claims = extract_claims(processed)
    logger.info("  → %d claims extracted", len(claims))

    if not claims:
        logger.warning("No verifiable claims found. Returning empty result.")
        return _empty_result(processed, start_time)

    # ── Step 3: Query Building ────────────────────────────────────────────────
    logger.info("[3/9] Building search queries...")
    claims_with_queries = build_queries(claims)

    # ── Step 4: Retrieval ─────────────────────────────────────────────────────
    logger.info("[4/9] Retrieving evidence...")
    claims_with_evidence = retrieve_evidence(claims_with_queries)
    total_raw_chunks = sum(len(c.raw_chunks) for c in claims_with_evidence)
    logger.info("  → %d total evidence chunks retrieved", total_raw_chunks)

    # ── Step 5: Evidence Selection ────────────────────────────────────────────
    logger.info("[5/9] Selecting best evidence...")
    claims_with_evidence = select_evidence(claims_with_evidence)

    # ── Step 6: Verification ──────────────────────────────────────────────────
    logger.info("[6/9] Verifying claims...")
    verification_results = verify_claims(claims_with_evidence)

    # ── Step 7: Contradiction Handling ───────────────────────────────────────
    logger.info("[7/9] Checking for contradictions...")
    verification_results = handle_contradictions(verification_results)

    # ── Step 8: Credibility Scoring ───────────────────────────────────────────
    logger.info("[8/9] Computing credibility score...")
    credibility_score = compute_credibility_score(verification_results)
    logger.info("  → Score: %.1f/100 (%s)", credibility_score.normalized_score, credibility_score.label.value)

    # ── Step 9: Bias Detection ────────────────────────────────────────────────
    logger.info("[9/9] Detecting bias and manipulation...")
    bias_report = detect_bias(processed)

    # ── Metadata ──────────────────────────────────────────────────────────────
    duration = time.monotonic() - start_time
    metadata = _build_metadata(claims, claims_with_evidence, duration)

    logger.info("=== VerifiAI Pipeline DONE in %.1fs ===", duration)

    return PipelineResult(
        processed_input=processed,
        claims=claims,
        verification_results=verification_results,
        credibility_score=credibility_score,
        bias_report=bias_report,
        run_metadata=metadata,
    )


def _empty_result(processed, start_time: float) -> PipelineResult:
    """Return a neutral result when no claims can be extracted."""
    from models.schemas import (
        BiasReport, CredibilityLabel, CredibilityScore,
        RiskLevel, VerdictBreakdown,
    )

    duration = time.monotonic() - start_time
    return PipelineResult(
        processed_input=processed,
        claims=[],
        verification_results=[],
        credibility_score=CredibilityScore(
            raw_score=0.0,
            normalized_score=50.0,
            label=CredibilityLabel.MEDIUM,
            breakdown=VerdictBreakdown(),
        ),
        bias_report=BiasReport(
            flags=[],
            risk_level=RiskLevel.LOW,
            flagged_words=[],
            manipulation_score=0.0,
        ),
        run_metadata=RunMetadata(
            llm_model=_get_llm_model_name(),
            embedding_model="all-MiniLM-L6-v2",
            search_provider="tavily",
            total_claims=0,
            total_evidence_chunks=0,
            run_duration_seconds=round(duration, 2),
            timestamp=datetime.now(timezone.utc).isoformat(),
        ),
    )


def _build_metadata(claims, claims_with_evidence, duration: float) -> RunMetadata:
    total_chunks = sum(len(c.raw_chunks) for c in claims_with_evidence)
    return RunMetadata(
        llm_model=_get_llm_model_name(),
        embedding_model="all-MiniLM-L6-v2",
        search_provider="tavily",
        total_claims=len(claims),
        total_evidence_chunks=total_chunks,
        run_duration_seconds=round(duration, 2),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


def _get_llm_model_name() -> str:
    import os
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    if provider == "groq":
        return "llama-3.3-70b-versatile"
    elif provider == "anthropic":
        return "claude-opus-4-6"
    return "unknown"

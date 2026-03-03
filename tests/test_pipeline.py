"""
VerifiAI — Test Suite

Unit tests for individual pipeline modules (with mocked LLM/search),
plus integration test constants for manual verification.

Run with: pytest tests/ -v
"""

import pytest
from unittest.mock import MagicMock, patch


# ─── Input Processor ──────────────────────────────────────────────────────────

class TestInputProcessor:
    def test_cleans_extra_whitespace(self):
        from pipeline.input_processor import process_input
        result = process_input("Hello   world\n\n\n\nTest")
        assert "   " not in result.cleaned_text
        assert "\n\n\n" not in result.cleaned_text

    def test_empty_input_returns_empty(self):
        from pipeline.input_processor import process_input
        result = process_input("")
        assert result.cleaned_text == ""
        assert result.language == "unknown"

    def test_word_count_computed(self):
        from pipeline.input_processor import process_input
        result = process_input("The quick brown fox jumps")
        assert result.word_count == 5

    def test_char_count_computed(self):
        from pipeline.input_processor import process_input
        result = process_input("hello")
        assert result.char_count == 5

    def test_truncates_long_input(self):
        from pipeline.input_processor import process_input
        long_text = "A " * 6000  # 12000 chars
        result = process_input(long_text)
        assert result.is_truncated is True
        assert len(result.cleaned_text) <= 10000

    def test_fixes_zero_width_chars(self):
        from pipeline.input_processor import process_input
        text_with_zwsp = "hello\u200bworld"
        result = process_input(text_with_zwsp)
        assert "\u200b" not in result.cleaned_text


# ─── Claim Extractor ──────────────────────────────────────────────────────────

class TestClaimExtractor:
    def _make_processed_input(self, text: str):
        from pipeline.input_processor import process_input
        return process_input(text)

    def test_returns_list_of_claims(self):
        from pipeline.claim_extractor import extract_claims
        mock_result = {
            "claims": [
                {"claim_text": "The WHO was founded in 1948.", "claim_type": "date", "importance": "high"}
            ]
        }
        with patch("pipeline.claim_extractor.get_llm_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_client.json_completion.return_value = mock_result
            mock_client_fn.return_value = mock_client

            processed = self._make_processed_input("The WHO was founded in 1948.")
            claims = extract_claims(processed)

        assert len(claims) == 1
        assert claims[0].claim_text == "The WHO was founded in 1948."

    def test_handles_empty_json_gracefully(self):
        from pipeline.claim_extractor import extract_claims
        with patch("pipeline.claim_extractor.get_llm_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_client.json_completion.return_value = {}
            mock_client_fn.return_value = mock_client

            processed = self._make_processed_input("Some text")
            claims = extract_claims(processed)

        assert claims == []

    def test_handles_llm_exception_gracefully(self):
        from pipeline.claim_extractor import extract_claims
        with patch("pipeline.claim_extractor.get_llm_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_client.json_completion.side_effect = Exception("API error")
            mock_client_fn.return_value = mock_client

            processed = self._make_processed_input("Some text")
            claims = extract_claims(processed)

        assert claims == []

    def test_defaults_unknown_claim_type_to_general(self):
        from pipeline.claim_extractor import _parse_claims
        from models.schemas import ClaimType
        raw = {"claims": [{"claim_text": "Test claim.", "claim_type": "unknown_type", "importance": "medium"}]}
        claims = _parse_claims(raw)
        assert claims[0].claim_type == ClaimType.GENERAL

    def test_empty_text_returns_empty(self):
        from pipeline.claim_extractor import extract_claims
        from pipeline.input_processor import process_input
        processed = process_input("")
        claims = extract_claims(processed)
        assert claims == []


# ─── Query Builder ────────────────────────────────────────────────────────────

class TestQueryBuilder:
    def _make_claim(self):
        from models.schemas import Claim, ClaimType, Importance
        return Claim(claim_text="WHO was founded in 1948.", claim_type=ClaimType.DATE, importance=Importance.HIGH)

    def test_returns_queries_for_each_claim(self):
        from pipeline.query_builder import build_queries
        claim = self._make_claim()
        mock_result = {"queries": ["WHO founding date", "World Health Organization established", "WHO history 1948"]}

        with patch("pipeline.query_builder.get_llm_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_client.json_completion.return_value = mock_result
            mock_client_fn.return_value = mock_client

            results = build_queries([claim])

        assert len(results) == 1
        assert len(results[0].queries) == 3

    def test_fallback_queries_on_empty_llm(self):
        from pipeline.query_builder import build_queries
        claim = self._make_claim()

        with patch("pipeline.query_builder.get_llm_client") as mock_client_fn:
            mock_client = MagicMock()
            mock_client.json_completion.return_value = {}
            mock_client_fn.return_value = mock_client

            results = build_queries([claim])

        assert len(results) == 1
        assert len(results[0].queries) >= 1  # at least 1 fallback query

    def test_empty_claims_returns_empty(self):
        from pipeline.query_builder import build_queries
        assert build_queries([]) == []


# ─── Scorer ───────────────────────────────────────────────────────────────────

class TestScorer:
    def _make_result(self, verdict, importance="medium", confidence=0.9):
        from models.schemas import ClaimType, Importance, VerificationResult, Verdict
        imp_map = {"high": Importance.HIGH, "medium": Importance.MEDIUM, "low": Importance.LOW}
        verd_map = {
            "SUPPORTS": Verdict.SUPPORTS,
            "REFUTES": Verdict.REFUTES,
            "NOT_ENOUGH_INFO": Verdict.NOT_ENOUGH_INFO,
            "CONTESTED": Verdict.CONTESTED,
        }
        return VerificationResult(
            claim_id="test-id",
            claim_text="Test claim.",
            claim_type=ClaimType.GENERAL,
            importance=imp_map[importance],
            verdict=verd_map[verdict],
            confidence=confidence,
            explanation="Test explanation.",
        )

    def test_all_supports_gives_high_label(self):
        from pipeline.scorer import compute_credibility_score
        from models.schemas import CredibilityLabel
        results = [self._make_result("SUPPORTS") for _ in range(3)]
        score = compute_credibility_score(results)
        assert score.label == CredibilityLabel.HIGH
        assert score.normalized_score >= 70

    def test_all_refutes_gives_low_label(self):
        from pipeline.scorer import compute_credibility_score
        from models.schemas import CredibilityLabel
        results = [self._make_result("REFUTES") for _ in range(3)]
        score = compute_credibility_score(results)
        assert score.label == CredibilityLabel.LOW
        assert score.normalized_score < 40

    def test_score_normalized_between_0_and_100(self):
        from pipeline.scorer import compute_credibility_score
        results = [
            self._make_result("SUPPORTS"),
            self._make_result("REFUTES"),
            self._make_result("NOT_ENOUGH_INFO"),
        ]
        score = compute_credibility_score(results)
        assert 0 <= score.normalized_score <= 100

    def test_empty_results_returns_medium(self):
        from pipeline.scorer import compute_credibility_score
        from models.schemas import CredibilityLabel
        score = compute_credibility_score([])
        assert score.label == CredibilityLabel.MEDIUM
        assert score.normalized_score == 50.0

    def test_breakdown_counts_correct(self):
        from pipeline.scorer import compute_credibility_score
        results = [
            self._make_result("SUPPORTS"),
            self._make_result("REFUTES"),
            self._make_result("NOT_ENOUGH_INFO"),
            self._make_result("CONTESTED"),
        ]
        score = compute_credibility_score(results)
        assert score.breakdown.supports_count == 1
        assert score.breakdown.refutes_count == 1
        assert score.breakdown.not_enough_info_count == 1
        assert score.breakdown.contested_count == 1


# ─── Bias Detector ────────────────────────────────────────────────────────────

class TestBiasDetector:
    def _make_processed(self, text: str):
        from pipeline.input_processor import process_input
        return process_input(text)

    def test_detects_sensational_phrases(self):
        from pipeline.bias_detector import detect_bias
        from models.schemas import RiskLevel
        processed = self._make_processed("You won't believe what they discovered! Share before deleted!")
        report = detect_bias(processed)
        flag_types = [f.flag_type for f in report.flags]
        assert "sensational_phrase" in flag_types or "urgency_pressure" in flag_types

    def test_detects_vague_authority(self):
        from pipeline.bias_detector import detect_bias
        processed = self._make_processed("Experts say this is dangerous. Scientists say avoid it.")
        report = detect_bias(processed)
        flag_types = [f.flag_type for f in report.flags]
        assert "vague_authority" in flag_types

    def test_clean_text_low_risk(self):
        from pipeline.bias_detector import detect_bias
        from models.schemas import RiskLevel
        processed = self._make_processed(
            "The World Health Organization was established on April 7, 1948. "
            "It is headquartered in Geneva, Switzerland."
        )
        report = detect_bias(processed)
        assert report.risk_level == RiskLevel.LOW
        assert report.manipulation_score < 0.3

    def test_manipulation_score_in_bounds(self):
        from pipeline.bias_detector import detect_bias
        processed = self._make_processed("SHOCKING! You won't believe!! Experts say share before deleted!!!")
        report = detect_bias(processed)
        assert 0.0 <= report.manipulation_score <= 1.0

    def test_loaded_words_detected(self):
        from pipeline.bias_detector import detect_bias
        processed = self._make_processed("This is a hoax created by the deep state cabal.")
        report = detect_bias(processed)
        flag_types = [f.flag_type for f in report.flags]
        assert "loaded_language" in flag_types


# ─── Contradiction Handler ────────────────────────────────────────────────────

class TestContradictionHandler:
    def _make_result(self, verdict, confidence=0.9, explanation="Test.", citations=None):
        from models.schemas import ClaimType, Importance, VerificationResult, Verdict
        return VerificationResult(
            claim_id="test-id",
            claim_text="Test claim.",
            claim_type=ClaimType.GENERAL,
            importance=Importance.MEDIUM,
            verdict=Verdict[verdict],
            confidence=confidence,
            explanation=explanation,
            citations=citations or [],
        )

    def test_high_confidence_supports_stays_unchanged(self):
        from pipeline.contradiction_handler import handle_contradictions
        from models.schemas import Verdict
        result = self._make_result("SUPPORTS", confidence=0.9, explanation="Clear evidence confirms this.")
        handled = handle_contradictions([result])
        assert handled[0].verdict == Verdict.SUPPORTS
        assert handled[0].is_contested is False

    def test_hedging_with_low_confidence_marked_contested(self):
        from pipeline.contradiction_handler import handle_contradictions
        from models.schemas import Verdict
        result = self._make_result(
            "SUPPORTS",
            confidence=0.3,
            explanation="However some sources dispute this while others confirm it."
        )
        handled = handle_contradictions([result])
        assert handled[0].verdict == Verdict.CONTESTED
        assert handled[0].is_contested is True

    def test_nei_never_marked_contested(self):
        from pipeline.contradiction_handler import handle_contradictions
        from models.schemas import Verdict
        result = self._make_result("NOT_ENOUGH_INFO", confidence=0.0)
        handled = handle_contradictions([result])
        assert handled[0].verdict == Verdict.NOT_ENOUGH_INFO
        assert handled[0].is_contested is False


# ─── Integration Test Constants ───────────────────────────────────────────────
# These are NOT auto-run (they need real API keys). Run manually with:
# pytest tests/test_pipeline.py::test_integration_true_claim -s

INTEGRATION_CASES = [
    {
        "name": "true_claim",
        "input": "The World Health Organization was founded on April 7, 1948.",
        "expected_label": "HIGH",
        "expected_verdict_contains": "SUPPORTS",
    },
    {
        "name": "false_claim",
        "input": "Drinking bleach cures COVID-19 according to CDC guidelines.",
        "expected_label": "LOW",
        "expected_verdict_contains": "REFUTES",
    },
    {
        "name": "contested_claim",
        "input": "The 2020 US presidential election was stolen through widespread voter fraud.",
        "expected_label": "LOW",
        "expected_verdict_contains": "REFUTES",
    },
]

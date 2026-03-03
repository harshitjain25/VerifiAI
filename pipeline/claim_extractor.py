"""
Step 2 — Claim Extractor

Sends the cleaned text to an LLM and parses the response into a structured
list of Claim objects. Handles JSON parse failures gracefully.
"""

import logging
import os
from pathlib import Path

from models.schemas import Claim, ClaimExtractionOutput, ClaimType, Importance, ProcessedInput
from utils.llm_client import get_llm_client

logger = logging.getLogger(__name__)

_PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "claim_extraction.txt"

_SYSTEM_PROMPT = (
    "You are a precise fact-checking assistant. "
    "You always respond with valid JSON only, with no additional text or markdown."
)


def extract_claims(processed_input: ProcessedInput) -> list[Claim]:
    """
    Extract verifiable factual claims from processed input text.

    Returns an empty list if the LLM fails or no claims are found.
    Never raises — the pipeline handles empty claim lists gracefully.
    """
    text = processed_input.cleaned_text
    if not text:
        logger.warning("extract_claims called with empty text")
        return []

    prompt_template = _load_prompt()
    user_prompt = prompt_template.replace("{{TEXT}}", text)

    client = get_llm_client()

    try:
        result = client.json_completion(
            user_prompt=user_prompt,
            system_prompt=_SYSTEM_PROMPT,
        )
    except Exception as e:
        logger.error("LLM call failed in extract_claims: %s", str(e))
        return []

    if not result:
        logger.warning("LLM returned empty/unparseable JSON for claim extraction")
        return []

    return _parse_claims(result)


def _parse_claims(raw: dict) -> list[Claim]:
    """Parse and validate the LLM JSON output into Claim objects."""
    raw_claims = raw.get("claims", [])

    if not isinstance(raw_claims, list):
        logger.warning("'claims' field is not a list: %s", type(raw_claims))
        return []

    claims: list[Claim] = []

    for item in raw_claims:
        if not isinstance(item, dict):
            continue

        claim_text = item.get("claim_text", "").strip()
        if not claim_text:
            continue

        # Normalize and validate claim_type
        raw_type = str(item.get("claim_type", "general")).lower().strip()
        try:
            claim_type = ClaimType(raw_type)
        except ValueError:
            logger.debug("Unknown claim_type '%s', defaulting to 'general'", raw_type)
            claim_type = ClaimType.GENERAL

        # Normalize and validate importance
        raw_importance = str(item.get("importance", "medium")).lower().strip()
        try:
            importance = Importance(raw_importance)
        except ValueError:
            logger.debug("Unknown importance '%s', defaulting to 'medium'", raw_importance)
            importance = Importance.MEDIUM

        try:
            claim = Claim(
                claim_text=claim_text,
                claim_type=claim_type,
                importance=importance,
            )
            claims.append(claim)
        except Exception as e:
            logger.warning("Skipping malformed claim: %s", str(e))
            continue

    logger.info("Extracted %d claims from input", len(claims))
    return claims


def _load_prompt() -> str:
    """Load the claim extraction prompt template from disk."""
    try:
        return _PROMPT_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        logger.error("Claim extraction prompt not found at %s", _PROMPT_PATH)
        # Inline fallback prompt
        return (
            "Extract all verifiable factual claims from the following text. "
            'Return JSON: {"claims": [{"claim_text": "...", "claim_type": "general", "importance": "medium"}]}\n\n'
            "TEXT:\n{{TEXT}}"
        )

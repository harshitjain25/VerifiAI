"""
Step 3 — Query Builder

For each extracted claim, uses an LLM to generate 2-3 optimized search queries.
Returns ClaimWithQueries objects that extend the base Claim with query lists.
"""

import logging
from pathlib import Path

from models.schemas import Claim, ClaimWithQueries
from utils.llm_client import get_llm_client

logger = logging.getLogger(__name__)

_PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "query_builder.txt"

_SYSTEM_PROMPT = (
    "You are a search query optimization assistant. "
    "You always respond with valid JSON only, with no additional text or markdown."
)


def build_queries(claims: list[Claim]) -> list[ClaimWithQueries]:
    """
    Generate optimized search queries for each claim.

    Each claim gets 2-3 varied search queries designed to retrieve
    authoritative evidence from different angles.
    """
    if not claims:
        return []

    prompt_template = _load_prompt()
    client = get_llm_client()
    results: list[ClaimWithQueries] = []

    for claim in claims:
        queries = _generate_queries_for_claim(claim, prompt_template, client)

        results.append(ClaimWithQueries(
            claim_id=claim.claim_id,
            claim_text=claim.claim_text,
            claim_type=claim.claim_type,
            importance=claim.importance,
            queries=queries,
        ))

    return results


def _generate_queries_for_claim(claim: Claim, prompt_template: str, client) -> list[str]:
    """Generate search queries for a single claim. Returns 1-3 query strings."""
    user_prompt = (
        prompt_template
        .replace("{{CLAIM}}", claim.claim_text)
        .replace("{{CLAIM_TYPE}}", claim.claim_type.value)
    )

    try:
        result = client.json_completion(
            user_prompt=user_prompt,
            system_prompt=_SYSTEM_PROMPT,
        )
    except Exception as e:
        logger.error("LLM call failed for query_builder (claim_id=%s): %s", claim.claim_id, str(e))
        return _fallback_queries(claim)

    if not result:
        logger.warning("Empty LLM response for query_builder, using fallback")
        return _fallback_queries(claim)

    raw_queries = result.get("queries", [])
    if not isinstance(raw_queries, list):
        return _fallback_queries(claim)

    # Filter and clean query strings
    queries = [
        str(q).strip()
        for q in raw_queries
        if q and str(q).strip()
    ][:3]  # cap at 3

    if not queries:
        return _fallback_queries(claim)

    logger.debug("Generated %d queries for claim '%s...'", len(queries), claim.claim_text[:50])
    return queries


def _fallback_queries(claim: Claim) -> list[str]:
    """
    Keyword-extraction fallback when the LLM fails.
    Extracts key words from the claim text directly.
    """
    import re
    # Remove common stop words and extract meaningful tokens
    stop_words = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "to", "of", "in", "on",
        "at", "by", "for", "with", "about", "against", "between", "into",
        "through", "during", "and", "or", "but", "if", "that", "this",
        "it", "its", "from", "as", "not",
    }
    words = re.findall(r"\b[a-zA-Z0-9]{3,}\b", claim.claim_text)
    keywords = [w for w in words if w.lower() not in stop_words][:6]
    query = " ".join(keywords)
    return [query] if query else [claim.claim_text[:80]]


def _load_prompt() -> str:
    """Load the query builder prompt template from disk."""
    try:
        return _PROMPT_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        logger.error("Query builder prompt not found at %s", _PROMPT_PATH)
        return (
            'Generate 2-3 search queries to verify this claim. '
            'Return JSON: {"queries": ["query1", "query2"]}\n\n'
            "CLAIM: {{CLAIM}}\nCLAIM TYPE: {{CLAIM_TYPE}}"
        )

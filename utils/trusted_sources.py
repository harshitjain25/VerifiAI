"""
Trusted domain whitelist with credibility weights.

Weight scale:
  1.0 — Primary authoritative sources (government, major health orgs, top wire agencies)
  0.9 — Major established news outlets, academic publishers
  0.8 — Secondary reputable sources (established regional outlets, NGOs)
  0.7 — Generally reliable but less authoritative (Wikipedia, aggregators)
"""

from typing import Optional

# ─── Domain Whitelist ─────────────────────────────────────────────────────────

TRUSTED_DOMAINS: dict[str, float] = {
    # ── International Health Organizations ────────────────────────────────────
    "who.int": 1.0,
    "cdc.gov": 1.0,
    "nih.gov": 1.0,
    "ncbi.nlm.nih.gov": 1.0,
    "pubmed.ncbi.nlm.nih.gov": 1.0,
    "fda.gov": 1.0,
    "ecdc.europa.eu": 1.0,
    "paho.org": 1.0,

    # ── US Government ─────────────────────────────────────────────────────────
    "usa.gov": 1.0,
    "congress.gov": 1.0,
    "whitehouse.gov": 1.0,
    "state.gov": 1.0,
    "justice.gov": 1.0,
    "dhs.gov": 1.0,
    "uscis.gov": 1.0,
    "travel.state.gov": 1.0,
    "irs.gov": 1.0,
    "sec.gov": 1.0,
    "ftc.gov": 1.0,
    "bls.gov": 1.0,
    "census.gov": 1.0,

    # ── International / Intergovernmental ─────────────────────────────────────
    "un.org": 1.0,
    "unicef.org": 1.0,
    "worldbank.org": 1.0,
    "imf.org": 1.0,
    "europa.eu": 1.0,
    "nato.int": 1.0,

    # ── Wire Agencies (primary sources for news) ──────────────────────────────
    "reuters.com": 1.0,
    "apnews.com": 1.0,
    "afp.com": 1.0,

    # ── Major News Outlets ────────────────────────────────────────────────────
    "bbc.com": 0.9,
    "bbc.co.uk": 0.9,
    "nytimes.com": 0.9,
    "washingtonpost.com": 0.9,
    "theguardian.com": 0.9,
    "npr.org": 0.9,
    "pbs.org": 0.9,
    "economist.com": 0.9,
    "ft.com": 0.9,
    "wsj.com": 0.9,
    "bloomberg.com": 0.9,
    "time.com": 0.9,
    "theatlantic.com": 0.9,
    "politico.com": 0.9,
    "propublica.org": 0.9,

    # ── Fact-Checking Organizations ───────────────────────────────────────────
    "factcheck.org": 1.0,
    "politifact.com": 1.0,
    "snopes.com": 0.9,
    "fullfact.org": 1.0,
    "reuters.com/fact-check": 1.0,
    "apnews.com/hub/ap-fact-check": 1.0,

    # ── Academic / Scientific ─────────────────────────────────────────────────
    "nature.com": 0.9,
    "science.org": 0.9,
    "thelancet.com": 0.9,
    "nejm.org": 0.9,
    "bmj.com": 0.9,
    "jamanetwork.com": 0.9,
    "scholar.google.com": 0.8,
    "jstor.org": 0.8,

    # ── Financial / Economic ──────────────────────────────────────────────────
    "federalreserve.gov": 1.0,
    "treasury.gov": 1.0,
    "consumerfinance.gov": 1.0,
    "investor.gov": 1.0,

    # ── Reference ────────────────────────────────────────────────────────────
    "wikipedia.org": 0.7,
    "britannica.com": 0.8,
}

# Domains explicitly blocked (even if Tavily returns them)
BLOCKED_DOMAINS: list[str] = [
    "infowars.com",
    "naturalnews.com",
    "theonion.com",
    "babylonbee.com",
    "worldnewsdailyreport.com",
    "beforeitsnews.com",
    "zerohedge.com",
    "breitbart.com",
    "dailywire.com",
    "oann.com",
    "newsmax.com",
    "rt.com",
    "sputniknews.com",
]


def get_domain_weight(url: str) -> float:
    """Return the credibility weight for a given URL's domain.

    Exact domain match first, then suffix match for subdomains.
    Returns 0.0 for blocked domains, 0.5 for unknown domains.
    """
    try:
        from urllib.parse import urlparse
        parsed = urlparse(url)
        host = parsed.netloc.lower().lstrip("www.")
    except Exception:
        return 0.5

    # Check blocklist first
    for blocked in BLOCKED_DOMAINS:
        if host == blocked or host.endswith("." + blocked):
            return 0.0

    # Exact match
    if host in TRUSTED_DOMAINS:
        return TRUSTED_DOMAINS[host]

    # Suffix match (e.g. "ncbi.nlm.nih.gov" matches "nih.gov")
    for domain, weight in TRUSTED_DOMAINS.items():
        if host.endswith("." + domain):
            return weight

    # Unknown domain — allow but with low weight
    return 0.5


def get_allowed_domains() -> list[str]:
    """Return the list of trusted domain strings for use in Tavily search."""
    return list(TRUSTED_DOMAINS.keys())


def is_trusted(url: str, min_weight: float = 0.6) -> bool:
    """Return True if the URL's domain meets the minimum credibility threshold."""
    return get_domain_weight(url) >= min_weight


def get_source_name(url: str) -> Optional[str]:
    """Return a human-readable source name derived from the domain."""
    try:
        from urllib.parse import urlparse
        host = urlparse(url).netloc.lower().lstrip("www.")
        # Strip TLD for display
        parts = host.split(".")
        if len(parts) >= 2:
            return parts[-2].upper() if len(parts[-2]) <= 4 else parts[-2].title()
        return host.title()
    except Exception:
        return None

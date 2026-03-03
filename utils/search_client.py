"""
Search client wrapping the Tavily API with a fallback to direct requests.

Returns normalized EvidenceChunk objects regardless of the underlying source.
All results are filtered against the trusted domain whitelist.
"""

import logging
import os
from typing import Optional

import requests

from models.schemas import EvidenceChunk
from utils.trusted_sources import get_domain_weight, get_source_name, is_trusted

logger = logging.getLogger(__name__)

_MAX_RESULTS_DEFAULT = 5


class SearchClient:
    """Tavily-based search client with domain filtering and fallback."""

    def __init__(self):
        self._api_key = os.getenv("TAVILY_API_KEY")
        self._tavily_client = None

        if self._api_key:
            try:
                from tavily import TavilyClient
                self._tavily_client = TavilyClient(api_key=self._api_key)
                logger.info("SearchClient: Tavily API initialized")
            except ImportError:
                logger.warning("tavily-python not installed. Falling back to direct requests.")
        else:
            logger.warning("TAVILY_API_KEY not set. Falling back to direct requests.")

    def search(
        self,
        query: str,
        max_results: int = _MAX_RESULTS_DEFAULT,
        allowed_domains: Optional[list[str]] = None,
    ) -> list[EvidenceChunk]:
        """
        Search for evidence related to a query.

        Tries Tavily first; falls back to a simple web request approach if unavailable.
        Returns EvidenceChunk objects filtered to trusted domains only.
        """
        if self._tavily_client:
            return self._tavily_search(query, max_results, allowed_domains)
        else:
            return self._fallback_search(query, max_results)

    def _tavily_search(
        self,
        query: str,
        max_results: int,
        allowed_domains: Optional[list[str]],
    ) -> list[EvidenceChunk]:
        try:
            kwargs: dict = {
                "query": query,
                "max_results": max_results + 3,  # fetch extra, filter after
                "search_depth": "advanced",
                "include_raw_content": False,
                "include_answer": False,
            }
            if allowed_domains:
                kwargs["include_domains"] = allowed_domains[:10]  # Tavily limit

            response = self._tavily_client.search(**kwargs)
            results = response.get("results", [])

            chunks = []
            for item in results:
                url = item.get("url", "")
                weight = get_domain_weight(url)

                if weight == 0.0:
                    continue  # blocked domain

                content = item.get("content", "").strip()
                if not content:
                    continue

                source = item.get("source", "") or get_source_name(url) or "Unknown"

                chunks.append(EvidenceChunk(
                    text=content,
                    url=url,
                    source_name=source,
                    domain_weight=weight,
                ))

            # Sort by domain_weight descending, take top max_results
            chunks.sort(key=lambda c: c.domain_weight, reverse=True)
            return chunks[:max_results]

        except Exception as e:
            logger.warning("Tavily search failed for query '%s': %s. Using fallback.", query, str(e))
            return self._fallback_search(query, max_results)

    def _fallback_search(self, query: str, max_results: int) -> list[EvidenceChunk]:
        """
        Minimal fallback: use DuckDuckGo HTML search and scrape snippets.
        Only used when Tavily is unavailable.
        """
        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (compatible; VerifiAI/1.0; +https://github.com/verif-ai)"
            }
            url = f"https://html.duckduckgo.com/html/?q={requests.utils.quote(query)}"
            resp = requests.get(url, headers=headers, timeout=10)
            resp.raise_for_status()

            from html.parser import HTMLParser

            class _DDGParser(HTMLParser):
                def __init__(self):
                    super().__init__()
                    self.results: list[dict] = []
                    self._current: dict = {}
                    self._in_result = False
                    self._in_snippet = False

                def handle_starttag(self, tag, attrs):
                    attrs_dict = dict(attrs)
                    if tag == "a" and "result__a" in attrs_dict.get("class", ""):
                        self._current = {"url": attrs_dict.get("href", ""), "title": ""}
                        self._in_result = True
                    elif tag == "a" and "result__snippet" in attrs_dict.get("class", ""):
                        self._in_snippet = True
                        self._current["snippet"] = ""

                def handle_data(self, data):
                    if self._in_result and "title" in self._current and not self._current["title"]:
                        self._current["title"] = data.strip()
                    if self._in_snippet:
                        self._current.setdefault("snippet", "")
                        self._current["snippet"] += data

                def handle_endtag(self, tag):
                    if tag == "a" and self._in_snippet:
                        self._in_snippet = False
                        if self._current.get("url") and self._current.get("snippet"):
                            self.results.append(dict(self._current))
                        self._current = {}
                        self._in_result = False

            parser = _DDGParser()
            parser.feed(resp.text)

            chunks = []
            for r in parser.results[:max_results * 2]:
                result_url = r.get("url", "")
                weight = get_domain_weight(result_url)
                if weight == 0.0:
                    continue
                snippet = r.get("snippet", "").strip()
                if not snippet:
                    continue
                chunks.append(EvidenceChunk(
                    text=snippet,
                    url=result_url,
                    source_name=get_source_name(result_url) or "Unknown",
                    domain_weight=weight,
                ))

            chunks.sort(key=lambda c: c.domain_weight, reverse=True)
            return chunks[:max_results]

        except Exception as e:
            logger.error("Fallback search also failed: %s", str(e))
            return []


# ─── Module-level singleton ───────────────────────────────────────────────────

_search_client_instance: Optional[SearchClient] = None


def get_search_client() -> SearchClient:
    """Return the shared SearchClient singleton (lazy-initialized)."""
    global _search_client_instance
    if _search_client_instance is None:
        _search_client_instance = SearchClient()
    return _search_client_instance

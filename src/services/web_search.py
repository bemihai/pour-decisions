"""Provider-neutral web search with a persistent, bounded cache."""

import hashlib
import json
import os
import re
import sqlite3
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from src.utils import find_project_root, get_config, logger

_CACHE_TTL_HOURS: dict[str, int] = {
    "price": 24,
    "review": 168,
    "producer": 720,
    "general": 12,
}
_RAW_CONTENT_MAX_CHARS = 20_000
_FALLBACK_TRANSACTION_CUES = (
    "price",
    "pret",
    "in stock",
    "in stoc",
    "available",
    "disponibil",
    "add to cart",
    "adauga in cos",
    "buy",
    "cumpara",
    "order",
    "comanda",
    "shop",
)
_FALLBACK_UNAVAILABLE_CUES = (
    "out of stock",
    "sold out",
    "unavailable",
    "not available",
    "stoc epuizat",
    "epuizat",
    "indisponibil",
)
_FALLBACK_CURRENCY_PATTERN = re.compile(r"(?:\b(?:ron|lei|eur|usd|gbp)\b|[€£$])", re.IGNORECASE)

_STOP_WORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "of",
        "for",
        "in",
        "and",
        "or",
        "to",
        "me",
        "what",
        "where",
        "when",
        "how",
        "who",
        "which",
        "why",
        "does",
        "do",
        "did",
        "are",
        "was",
        "were",
        "been",
        "can",
        "could",
        "would",
        "should",
        "tell",
        "about",
        "much",
        "cost",
        "i",
        "my",
    }
)


def _normalize_query(query: str) -> str:
    """Return a normalized, hash-ready representation of a search query."""
    tokens = [token for token in query.lower().split() if token not in _STOP_WORDS]
    return " ".join(sorted(tokens))


def normalize_domain(domain: str) -> str:
    """Normalize a public DNS hostname without resolving it or accepting a URL."""
    try:
        hostname = domain.strip().encode("idna").decode("ascii").lower().removesuffix(".")
    except UnicodeError as exc:
        raise ValueError("Domain must be a valid public hostname.") from exc
    labels = hostname.split(".")
    reserved_suffixes = {"localhost", "local", "internal", "test", "invalid", "example", "onion", "arpa"}
    if (
        len(hostname) > 253
        or len(labels) < 2
        or labels[-1] in reserved_suffixes
        or not re.fullmatch(r"[a-z]{2,63}|xn--[a-z0-9-]+", labels[-1])
        or any(not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in labels)
    ):
        raise ValueError("Domain must be a valid public hostname.")
    return hostname


def normalize_market(market: str) -> str:
    """Normalize a country market without silently accepting malformed input."""
    normalized = " ".join(market.split())
    if not normalized or len(normalized) > 80:
        raise ValueError("Market must be a non-empty country name of at most 80 characters.")
    if any(not (character.isalpha() or character in " -'") for character in normalized):
        raise ValueError("Market must be a country name containing only letters, spaces, hyphens, or apostrophes.")
    return normalized


def _normalized_evidence_text(value: str) -> str:
    """Return accent-insensitive lowercase text for candidate filtering."""
    decomposed = unicodedata.normalize("NFKD", value)
    return "".join(character for character in decomposed if not unicodedata.combining(character)).casefold()


def _evidence_words(value: str) -> set[str]:
    """Return normalized alphanumeric words from search-result evidence."""
    return set(re.findall(r"[a-z0-9]+", _normalized_evidence_text(value)))


def _is_public_http_url(url: str) -> bool:
    """Return whether a URL uses HTTP(S) and a valid public hostname."""
    try:
        parsed = urlsplit(url)
        return bool(
            parsed.scheme in {"http", "https"}
            and parsed.hostname
            and not parsed.username
            and not parsed.password
            and normalize_domain(parsed.hostname)
        )
    except ValueError:
        return False


def _url_matches_domain(url: str, domain: str) -> bool:
    """Allow only HTTP URLs on the requested hostname or its subdomains."""
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            return False
        hostname = normalize_domain(parsed.hostname)
    except ValueError:
        return False
    return hostname == domain or hostname.endswith("." + domain)


def _query_hash(
    query: str,
    search_type: str = "general",
    max_results: int | None = None,
    domain: str | None = None,
    market: str | None = None,
    include_raw_content: bool = False,
    extract_missing_content: bool = False,
    candidate_name: str | None = None,
    candidate_vintage: int | None = None,
) -> str:
    """Hash a normalized query together with cache-affecting parameters."""
    key = f"{_normalize_query(query)}|{search_type}|{max_results}"
    if domain is not None:
        key += f"|domain={normalize_domain(domain)}"
    if market is not None:
        key += f"|market={normalize_market(market).casefold()}"
    if include_raw_content:
        key += "|raw_content=true"
    if extract_missing_content:
        normalized_name = " ".join(sorted(_evidence_words(candidate_name or "")))
        key += f"|fallback_extract=true|candidate={normalized_name}|vintage={candidate_vintage}"
    return hashlib.sha256(key.encode()).hexdigest()


class WebSearchCache:
    """SQLite-backed cache for web search result dictionaries."""

    _CREATE_TABLE = """
        CREATE TABLE IF NOT EXISTS web_search_cache (
            query_hash    TEXT PRIMARY KEY,
            query_text    TEXT NOT NULL,
            search_type   TEXT NOT NULL,
            results_json  TEXT NOT NULL,
            created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            expires_at    TIMESTAMP NOT NULL,
            hit_count     INTEGER DEFAULT 0,
            last_access_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """
    _MIGRATIONS: list[str] = [
        "ALTER TABLE web_search_cache ADD COLUMN last_access_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP",
    ]

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._in_memory = self._db_path == ":memory:"
        if self._in_memory:
            self._db_path = "file::memory:?cache=shared"
        with self._connect() as conn:
            conn.execute(self._CREATE_TABLE)
            self._apply_migrations(conn)
        self.evict_expired()

    def _apply_migrations(self, conn: sqlite3.Connection) -> None:
        """Apply cache-table additions missing from an existing database."""
        existing_columns = {row[1] for row in conn.execute("PRAGMA table_info(web_search_cache)")}
        for ddl in self._MIGRATIONS:
            column = ddl.split("ADD COLUMN")[1].strip().split()[0]
            if column not in existing_columns:
                conn.execute(ddl)
                logger.debug("Applied cache migration: %s", ddl)

    def _connect(self) -> sqlite3.Connection:
        """Open one cache connection."""
        conn = sqlite3.connect(self._db_path, uri=self._in_memory)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _now_iso() -> str:
        """Return the current UTC time as an ISO 8601 string."""
        return datetime.now(timezone.utc).isoformat()

    def get(self, query_hash: str) -> list[dict[str, Any]] | None:
        """Return unexpired cached results, otherwise ``None``."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT results_json, expires_at FROM web_search_cache WHERE query_hash = ?",
                (query_hash,),
            ).fetchone()
        if row is None or datetime.fromisoformat(row["expires_at"]) <= datetime.now(timezone.utc):
            return None

        with self._connect() as conn:
            conn.execute(
                "UPDATE web_search_cache SET hit_count = hit_count + 1, last_access_at = ? WHERE query_hash = ?",
                (self._now_iso(), query_hash),
            )
        return json.loads(row["results_json"])

    def set(
        self,
        query_hash: str,
        query_text: str,
        search_type: str,
        results: list[dict[str, Any]],
        ttl_hours: int,
    ) -> None:
        """Insert or replace one cache entry."""
        expires_at = datetime.now(timezone.utc) + timedelta(hours=ttl_hours)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO web_search_cache
                    (query_hash, query_text, search_type, results_json, expires_at, hit_count, last_access_at)
                VALUES (?, ?, ?, ?, ?, 0, ?)
                """,
                (query_hash, query_text, search_type, json.dumps(results), expires_at.isoformat(), self._now_iso()),
            )

    def evict_expired(self) -> None:
        """Delete expired entries."""
        with self._connect() as conn:
            conn.execute("DELETE FROM web_search_cache WHERE expires_at <= ?", (self._now_iso(),))

    def evict_lru(self, max_entries: int) -> None:
        """Bound the cache by deleting least-recently-accessed entries."""
        with self._connect() as conn:
            excess = conn.execute("SELECT COUNT(*) FROM web_search_cache").fetchone()[0] - max_entries
            if excess > 0:
                conn.execute(
                    """
                    DELETE FROM web_search_cache WHERE query_hash IN (
                        SELECT query_hash FROM web_search_cache
                        ORDER BY last_access_at ASC LIMIT ?
                    )
                    """,
                    (excess,),
                )

    def clear(self) -> None:
        """Delete all cached entries."""
        with self._connect() as conn:
            conn.execute("DELETE FROM web_search_cache")
        logger.info("Web search cache cleared")


class WineWebSearchEngine:
    """Provider-neutral web search engine with integrated caching."""

    def __init__(self, cfg: Any | None = None) -> None:
        if cfg is None:
            cfg = get_config().web_search
        self._provider: str = cfg.provider
        self._max_results: int = cfg.max_results
        self._cache_enabled: bool = cfg.cache.enabled
        self._cache_max_entries: int = cfg.cache.max_entries
        self._price_extraction_max_urls = int(cfg.price_extraction.max_urls)
        self._price_extraction_timeout_seconds = float(cfg.price_extraction.timeout_seconds)
        if not 1 <= self._price_extraction_max_urls <= 10:
            raise ValueError("web_search.price_extraction.max_urls must be between 1 and 10.")
        if self._price_extraction_timeout_seconds <= 0:
            raise ValueError("web_search.price_extraction.timeout_seconds must be positive.")

        self._cache: WebSearchCache | None = None
        if self._cache_enabled:
            db_path = Path(find_project_root()) / cfg.cache.db_path
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._cache = WebSearchCache(db_path)

        self._client = self._init_client(cfg)
        logger.info("WineWebSearchEngine initialized with provider: %s", self._provider)

    def _init_client(self, cfg: Any) -> Any:
        """Instantiate the configured provider client."""
        if self._provider == "tavily":
            from tavily import TavilyClient

            key_env = cfg.tavily.api_key_env
            api_key = os.environ.get(key_env, "")
            if not api_key:
                raise ValueError(f"Tavily API key not found. Set the {key_env} environment variable.")
            return TavilyClient(api_key=api_key)
        raise ValueError(
            f"Unsupported web search provider: '{self._provider}'. "
            "Add a new branch in WineWebSearchEngine._init_client to support it."
        )

    def _search_provider(
        self,
        query: str,
        max_results: int,
        domain: str | None = None,
        market: str | None = None,
        include_raw_content: bool = False,
    ) -> list[dict[str, Any]]:
        """Execute one provider request and normalize its result dictionaries."""
        if self._provider == "tavily":
            from tavily.errors import BadRequestError

            options: dict[str, Any] = {}
            if domain is not None:
                options["include_domains"] = [domain]
            if market is not None:
                options["country"] = market
            if include_raw_content:
                options["include_raw_content"] = "markdown"
            try:
                response = self._client.search(query, max_results=max_results, **options)
            except BadRequestError as exc:
                if market is not None:
                    raise ValueError(f"Retail market '{market}' is unsupported or invalid for Tavily search.") from exc
                raise
            return [
                {
                    "title": result["title"],
                    "snippet": result["content"],
                    "url": result["url"],
                    **(
                        {
                            "page_content": (
                                result.get("raw_content")[:_RAW_CONTENT_MAX_CHARS]
                                if isinstance(result.get("raw_content"), str)
                                else None
                            )
                        }
                        if include_raw_content
                        else {}
                    ),
                }
                for result in response.get("results", [])
            ]
        return []

    @staticmethod
    def _eligible_for_price_extraction(
        result: dict[str, Any],
        candidate_name: str,
        candidate_vintage: int | None,
    ) -> bool:
        """Return whether a missing-content result warrants bounded extraction cost."""
        page_content = result.get("page_content")
        if isinstance(page_content, str) and page_content.strip():
            return False
        url = str(result.get("url", ""))
        if not _is_public_http_url(url):
            return False

        evidence = f"{result.get('title', '')} {result.get('snippet', '')}"
        evidence_text = _normalized_evidence_text(evidence)
        evidence_words = _evidence_words(evidence)
        identity_words = {word for word in _evidence_words(candidate_name) if len(word) >= 2}
        if not identity_words or not identity_words.issubset(evidence_words):
            return False
        if candidate_vintage is not None and str(candidate_vintage) not in evidence_words:
            return False
        if any(cue in evidence_text for cue in _FALLBACK_UNAVAILABLE_CUES):
            return False
        return bool(
            _FALLBACK_CURRENCY_PATTERN.search(evidence)
            or any(cue in evidence_text for cue in _FALLBACK_TRANSACTION_CUES)
        )

    def _extract_missing_price_content(
        self,
        results: list[dict[str, Any]],
        candidate_name: str,
        candidate_vintage: int | None,
    ) -> None:
        """Enrich eligible results through one fail-soft provider extraction request."""
        eligible = [
            result
            for result in results
            if self._eligible_for_price_extraction(result, candidate_name, candidate_vintage)
        ][: self._price_extraction_max_urls]
        if not eligible:
            return

        urls = [str(result["url"]) for result in eligible]
        try:
            response = self._client.extract(
                urls,
                format="markdown",
                timeout=self._price_extraction_timeout_seconds,
            )
        except Exception:
            logger.warning("Retailer-page fallback extraction failed for %d candidate(s)", len(urls), exc_info=True)
            return

        extracted_by_url = {
            str(item.get("url", "")): item.get("raw_content")
            for item in response.get("results", [])
            if isinstance(item, dict)
        }
        enriched = 0
        for result in eligible:
            raw_content = extracted_by_url.get(str(result["url"]))
            if isinstance(raw_content, str) and raw_content.strip():
                result["page_content"] = raw_content[:_RAW_CONTENT_MAX_CHARS]
                enriched += 1
        logger.info(
            "Retailer-page fallback extraction enriched %d/%d candidate(s)",
            enriched,
            len(urls),
        )

    def search(
        self,
        query: str,
        search_type: str = "general",
        max_results: int | None = None,
        domain: str | None = None,
        market: str | None = None,
        include_raw_content: bool = False,
        force_refresh: bool = False,
        extract_missing_content: bool = False,
        candidate_name: str | None = None,
        candidate_vintage: int | None = None,
    ) -> list[dict[str, Any]]:
        """Search the web, returning normalized and URL-deduplicated dictionaries."""
        if domain is not None:
            domain = normalize_domain(domain)
        if market is not None:
            market = normalize_market(market)
        if extract_missing_content and not candidate_name:
            raise ValueError("candidate_name is required when fallback extraction is enabled.")
        result_limit = max_results or self._max_results
        ttl = _CACHE_TTL_HOURS.get(search_type, _CACHE_TTL_HOURS["general"])
        query_hash = _query_hash(
            query,
            search_type,
            result_limit,
            domain,
            market,
            include_raw_content,
            extract_missing_content,
            candidate_name,
            candidate_vintage,
        )

        if self._cache_enabled and self._cache is not None and not force_refresh:
            cached = self._cache.get(query_hash)
            if cached is not None:
                logger.debug("Web search cache hit: %s", query[:60])
                return cached

        try:
            results = self._search_provider(query, result_limit, domain, market, include_raw_content)
        except Exception:
            logger.exception("Unexpected web search provider failure (%s)", self._provider)
            raise

        seen: set[str] = set()
        unique: list[dict[str, Any]] = []
        for result in results:
            url = str(result.get("url", ""))
            if domain is not None and not _url_matches_domain(url, domain):
                continue
            if url not in seen:
                seen.add(url)
                unique.append(result)

        if extract_missing_content and candidate_name:
            self._extract_missing_price_content(unique, candidate_name, candidate_vintage)

        if self._cache_enabled and self._cache is not None and (unique or force_refresh):
            self._cache.set(query_hash, query, search_type, unique, ttl)
            self._cache.evict_lru(self._cache_max_entries)

        logger.info(
            "Web search (%s, type=%s): %d results for '%s'",
            self._provider,
            search_type,
            len(unique),
            query[:60],
        )
        return unique

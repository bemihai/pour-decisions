"""Focused contract tests for the reusable web-search service."""

import subprocess
import sys
from unittest.mock import MagicMock

import pytest
from tavily.errors import BadRequestError

from src.services.web_search import WineWebSearchEngine


@pytest.fixture
def service_config(tmp_path):
    """Return a minimal service config with an isolated cache."""
    config = MagicMock()
    config.provider = "tavily"
    config.max_results = 5
    config.cache.enabled = True
    config.cache.max_entries = 100
    config.cache.db_path = str(tmp_path / "web_cache.db")
    config.price_extraction.max_urls = 3
    config.price_extraction.timeout_seconds = 10
    config.tavily.api_key_env = "TAVILY_API_KEY"
    return config


def _engine(service_config, monkeypatch) -> WineWebSearchEngine:
    """Construct a service with provider initialization replaced."""
    monkeypatch.setattr(WineWebSearchEngine, "_init_client", lambda self, cfg: MagicMock())
    return WineWebSearchEngine(service_config)


@pytest.mark.parametrize(
    ("search_type", "expected_ttl"),
    [("general", 12), ("price", 24), ("review", 168), ("producer", 720)],
)
def test_search_uses_type_specific_ttl(
    service_config,
    monkeypatch,
    search_type: str,
    expected_ttl: int,
) -> None:
    """Every supported search type must preserve its established cache TTL."""
    engine = _engine(service_config, monkeypatch)
    engine._search_provider = MagicMock(
        return_value=[{"title": "Title", "snippet": "Snippet", "url": "https://example.test/result"}]
    )
    engine._cache.set = MagicMock()

    engine.search("query", search_type=search_type, max_results=3)

    assert engine._cache.set.call_args.args[-1] == expected_ttl


def test_provider_result_has_stable_structured_shape(service_config, monkeypatch) -> None:
    """Provider output must expose title, snippet, and URL to every consumer."""
    engine = _engine(service_config, monkeypatch)
    engine._client.search.return_value = {
        "results": [{"title": "Title", "content": "Snippet", "url": "https://example.test/result"}]
    }

    assert engine._search_provider("query", 1) == [
        {"title": "Title", "snippet": "Snippet", "url": "https://example.test/result"}
    ]


def test_price_provider_forwards_market_and_returns_page_content(service_config, monkeypatch) -> None:
    """Price discovery uses Tavily country targeting and same-call retailer-page content."""
    engine = _engine(service_config, monkeypatch)
    engine._client.search.return_value = {
        "results": [
            {
                "title": "Smerenie 2022",
                "content": "Snippet",
                "raw_content": "Smerenie 2022 is in stock. EUR 39.99 per bottle.",
                "url": "https://retailer.ro/smerenie-2022",
            }
        ]
    }

    results = engine.search(
        "Smerenie 2022 wine price buy retail Romania",
        search_type="price",
        market="Romania",
        include_raw_content=True,
    )

    assert results[0]["page_content"] == "Smerenie 2022 is in stock. EUR 39.99 per bottle."
    engine._client.search.assert_called_once_with(
        "Smerenie 2022 wine price buy retail Romania",
        max_results=5,
        country="Romania",
        include_raw_content="markdown",
    )


def test_price_fallback_extracts_one_bounded_batch_and_keeps_partial_success(service_config, monkeypatch) -> None:
    """Eligible missing-content candidates share one bounded, fail-soft extraction request."""
    engine = _engine(service_config, monkeypatch)
    engine._client.search.return_value = {
        "results": [
            *[
                {
                    "title": f"Smerenie 2021 offer {index}",
                    "content": f"Pret {150 + index} lei",
                    "url": f"https://retailer{index}.ro/smerenie-2021",
                }
                for index in range(1, 5)
            ],
            {
                "title": "Smerenie 2021 existing content",
                "content": "Pret 155 lei",
                "raw_content": "same-call evidence",
                "url": "https://retailer5.ro/smerenie-2021",
            },
        ]
    }
    engine._client.extract.return_value = {
        "results": [
            {
                "url": "https://retailer1.ro/smerenie-2021",
                "raw_content": "x" * 25_000,
            },
            {
                "url": "https://retailer3.ro/smerenie-2021",
                "raw_content": "Smerenie 2021 in stock. 153 RON. 750 ml.",
            },
        ],
        "failed_results": [{"url": "https://retailer2.ro/smerenie-2021"}],
    }

    results = engine.search(
        "Smerenie 2021 wine price buy retail Romania",
        search_type="price",
        market="Romania",
        include_raw_content=True,
        extract_missing_content=True,
        candidate_name="Smerenie",
        candidate_vintage=2021,
    )

    engine._client.extract.assert_called_once_with(
        [
            "https://retailer1.ro/smerenie-2021",
            "https://retailer2.ro/smerenie-2021",
            "https://retailer3.ro/smerenie-2021",
        ],
        format="markdown",
        timeout=10.0,
    )
    assert len(results[0]["page_content"]) == 20_000
    assert results[1]["page_content"] is None
    assert results[2]["page_content"].startswith("Smerenie 2021 in stock")
    assert results[3]["page_content"] is None
    assert results[4]["page_content"] == "same-call evidence"


def test_price_fallback_skips_ineligible_candidates(service_config, monkeypatch) -> None:
    """Already disqualified candidates never consume fallback extraction capacity."""
    engine = _engine(service_config, monkeypatch)
    engine._client.search.return_value = {
        "results": [
            {"title": "Other wine 2021", "content": "150 RON", "url": "https://retailer.ro/other"},
            {"title": "Smerenie 2020", "content": "150 RON", "url": "https://retailer.ro/wrong-vintage"},
            {"title": "Smerenie 2021", "content": "Sold out 150 RON", "url": "https://retailer.ro/sold"},
            {"title": "Smerenie 2021", "content": "Product details", "url": "https://retailer.ro/no-cue"},
            {"title": "Smerenie 2021", "content": "150 RON", "url": "http://localhost/private"},
        ]
    }

    engine.search(
        "Smerenie 2021 wine price buy retail Romania",
        search_type="price",
        include_raw_content=True,
        extract_missing_content=True,
        candidate_name="Smerenie",
        candidate_vintage=2021,
    )

    engine._client.extract.assert_not_called()


def test_price_fallback_failure_preserves_unverified_results(service_config, monkeypatch) -> None:
    """A provider extraction failure cannot fail the complete price search."""
    engine = _engine(service_config, monkeypatch)
    engine._client.search.return_value = {
        "results": [
            {
                "title": "Smerenie 2021",
                "content": "Pret 155 lei",
                "url": "https://retailer.ro/smerenie-2021",
            }
        ]
    }
    engine._client.extract.side_effect = TimeoutError("fallback timed out")

    results = engine.search(
        "Smerenie 2021 wine price buy retail Romania",
        search_type="price",
        include_raw_content=True,
        extract_missing_content=True,
        candidate_name="Smerenie",
        candidate_vintage=2021,
    )

    assert results[0]["page_content"] is None


def test_price_fallback_cache_reuse_and_refresh_replacement(service_config, monkeypatch) -> None:
    """Cached enriched evidence avoids calls, while refresh replaces search and extraction evidence."""
    engine = _engine(service_config, monkeypatch)
    engine._client.search.side_effect = [
        {"results": [{"title": "Smerenie 2021", "content": "Pret 155 lei", "url": "https://retailer.ro/wine"}]},
        {"results": [{"title": "Smerenie 2021", "content": "Pret 160 lei", "url": "https://retailer.ro/wine"}]},
    ]
    engine._client.extract.side_effect = [
        {"results": [{"url": "https://retailer.ro/wine", "raw_content": "old evidence"}]},
        {"results": [{"url": "https://retailer.ro/wine", "raw_content": "fresh evidence"}]},
    ]
    options = {
        "search_type": "price",
        "include_raw_content": True,
        "extract_missing_content": True,
        "candidate_name": "Smerenie",
        "candidate_vintage": 2021,
    }

    first = engine.search("Smerenie 2021 price", **options)
    cached = engine.search("Smerenie 2021 price", **options)
    refreshed = engine.search("Smerenie 2021 price", force_refresh=True, **options)
    replaced = engine.search("Smerenie 2021 price", **options)

    assert first == cached
    assert refreshed == replaced
    assert first[0]["page_content"] == "old evidence"
    assert refreshed[0]["page_content"] == "fresh evidence"
    assert engine._client.search.call_count == 2
    assert engine._client.extract.call_count == 2


def test_market_separates_cache_entries_and_refresh_replaces_evidence(service_config, monkeypatch) -> None:
    """Markets never share cached evidence, while refresh replaces the matching entry."""
    engine = _engine(service_config, monkeypatch)
    engine._client.search.side_effect = [
        {"results": [{"title": "RO old", "content": "Old", "url": "https://retailer.ro/old"}]},
        {"results": [{"title": "FR", "content": "France", "url": "https://retailer.fr/wine"}]},
        {"results": [{"title": "RO fresh", "content": "Fresh", "url": "https://retailer.ro/fresh"}]},
    ]

    romanian = engine.search("wine price", search_type="price", market="Romania")
    assert engine.search("wine price", search_type="price", market="Romania") == romanian
    french = engine.search("wine price", search_type="price", market="France")
    refreshed = engine.search("wine price", search_type="price", market="Romania", force_refresh=True)
    assert engine.search("wine price", search_type="price", market="Romania") == refreshed

    assert romanian[0]["title"] == "RO old"
    assert french[0]["title"] == "FR"
    assert refreshed[0]["title"] == "RO fresh"
    assert engine._client.search.call_count == 3


def test_empty_refresh_replaces_stale_cached_evidence(service_config, monkeypatch) -> None:
    """An empty refresh cannot leave a disproven cached listing active."""
    engine = _engine(service_config, monkeypatch)
    engine._client.search.side_effect = [
        {"results": [{"title": "Old", "content": "Old", "url": "https://retailer.ro/old"}]},
        {"results": []},
    ]

    assert engine.search("wine price", search_type="price", market="Romania")
    assert engine.search("wine price", search_type="price", market="Romania", force_refresh=True) == []
    assert engine.search("wine price", search_type="price", market="Romania") == []
    assert engine._client.search.call_count == 2


@pytest.mark.parametrize("market", ["", "Romania/France", "Romania 2026"])
def test_invalid_market_rejected_before_provider(service_config, monkeypatch, market: str) -> None:
    """Malformed explicit markets fail instead of silently falling back."""
    engine = _engine(service_config, monkeypatch)

    with pytest.raises(ValueError, match="country name"):
        engine.search("wine price", search_type="price", market=market)

    engine._client.search.assert_not_called()


def test_provider_rejected_market_has_clear_error(service_config, monkeypatch) -> None:
    """A provider-rejected country is reported without retrying the default market."""
    engine = _engine(service_config, monkeypatch)
    engine._client.search.side_effect = BadRequestError("unsupported country")

    with pytest.raises(ValueError, match="Retail market 'Atlantis' is unsupported or invalid"):
        engine.search("wine price", search_type="price", market="Atlantis")

    engine._client.search.assert_called_once_with("wine price", max_results=5, country="Atlantis")


def test_retrieval_package_import_does_not_initialize_agent_tools() -> None:
    """The retrieval package must remain independent from agent tool initialization."""
    command = "import sys; import src.retrieval; " "raise SystemExit(1 if 'src.agents.tools' in sys.modules else 0)"

    result = subprocess.run([sys.executable, "-c", command], check=False)

    assert result.returncode == 0


@pytest.mark.parametrize("domain", ["vivino.com", " VIVINO.COM. ", "Vivino.com"])
def test_restricted_provider_forwarding_and_filtering(
    service_config: MagicMock, monkeypatch: pytest.MonkeyPatch, domain: str
) -> None:
    """Restrictions include exact hosts and subdomains but exclude lookalikes and malformed URLs."""
    engine = _engine(service_config, monkeypatch)
    urls = [
        "https://vivino.com/wine",
        "https://WWW.VIVINO.COM./wine",
        "https://shop.vivino.com/wine",
        "https://evilvivino.com/wine",
        "https://vivino.com.evil.com/wine",
        "https://elsewhere.com/vivino.com",
        "https://vivino.com@evil.com/wine",
        "https://[broken",
        "/wine",
        "javascript://vivino.com/wine",
    ]
    engine._client.search.return_value = {
        "results": [{"title": "Wine", "content": "Notes", "url": url} for url in urls]
    }
    results = engine.search("wine", domain=domain)
    assert [result["url"] for result in results] == urls[:3]
    engine._client.search.assert_called_once_with("wine", max_results=5, include_domains=["vivino.com"])


@pytest.mark.parametrize(
    "domain",
    [
        "",
        "localhost",
        "wine.local",
        "wine.localhost",
        "wine.internal",
        "wine.test",
        "wine.invalid",
        "wine.example",
        "wine.onion",
        "home.arpa",
        "127.0.0.1",
        "8.8.8.8",
        "::1",
        "[::1]",
        "https://vivino.com",
        "vivino.com/path",
        "vivino.com:443",
        "user@vivino.com",
        "*.vivino.com",
        "wine..com",
        "-wine.com",
        "wine-.com",
        "wine_name.com",
        "wine.com..",
        "a" * 64 + ".com",
        ".".join(["a" * 63] * 4),
    ],
)
def test_invalid_domain_rejected_before_provider(
    service_config: MagicMock, monkeypatch: pytest.MonkeyPatch, domain: str
) -> None:
    """Invalid and non-public hostname syntax must never reach the provider."""
    engine = _engine(service_config, monkeypatch)
    with pytest.raises(ValueError, match="public hostname"):
        engine.search("wine", domain=domain)
    engine._client.search.assert_not_called()


def test_domain_cache_identity_and_unrestricted_compatibility(
    service_config: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Equivalent hosts share results; other hosts and unrestricted requests remain isolated."""
    engine = _engine(service_config, monkeypatch)
    engine._client.search.return_value = {
        "results": [
            {"title": "A", "content": "A", "url": "https://vivino.com/wine"},
            {"title": "B", "content": "B", "url": "https://decanter.com/wine"},
        ]
    }
    assert len(engine.search("wine")) == 2
    engine._client.search.assert_called_once_with("wine", max_results=5)
    assert len(engine.search("wine", domain="vivino.com")) == 1
    assert len(engine.search("wine", domain=" VIVINO.COM. ")) == 1
    assert len(engine.search("wine", domain="decanter.com")) == 1
    assert len(engine.search("wine")) == 2
    assert engine._client.search.call_count == 3


def test_restricted_empty_results_do_not_retry(service_config: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    """Filtering everything out must not trigger an unrestricted provider request."""
    engine = _engine(service_config, monkeypatch)
    engine._client.search.return_value = {
        "results": [
            {"title": "Other", "content": "Notes", "url": "https://decanter.com/wine"},
        ]
    }
    assert engine.search("wine", domain="vivino.com") == []
    engine._client.search.assert_called_once_with("wine", max_results=5, include_domains=["vivino.com"])


def test_international_hostname_normalization() -> None:
    """Unicode and ASCII representations use the same cache identity."""
    from src.services.web_search import _query_hash, normalize_domain

    assert normalize_domain("BÜCHER.de.") == "xn--bcher-kva.de"
    assert _query_hash("wine", domain="BÜCHER.de.") == _query_hash("wine", domain="xn--bcher-kva.de")

"""LangChain wrappers for the shared wine web-search service."""

import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Annotated, Literal
from urllib.parse import urlsplit

from langchain_core.tools import tool
from pydantic import Field

from src.agents.tools.registry import (
    CostClass,
    LatencyClass,
    ToolCategory,
    ToolDefinition,
    ToolMetadata,
    ToolPrerequisite,
    ToolTier,
)
from src.services.web_search import (
    WebSearchCache,
    WineWebSearchEngine,
    _normalize_query,
    _query_hash,
    normalize_domain,
    normalize_market,
)
from src.utils import get_config, logger

_CURRENCY_AMOUNT_PATTERN = re.compile(
    r"(?:(?P<currency_before>EUR|RON|LEI|GBP|USD|€|£)\s*(?P<amount_after>\d[\d\s.,]*\d|\d)"
    r"|(?P<amount_before>\d[\d\s.,]*\d|\d)\s*(?P<currency_after>EUR|RON|LEI|GBP|USD|€|£))",
    re.IGNORECASE,
)
_PACKAGE_PATTERNS = (
    re.compile(r"(?:box|case|pack|carton)(?:\s+of)?\s+(\d{1,2})\s+bottles?", re.IGNORECASE),
    re.compile(r"(\d{1,2})[ -]bottle\s+(?:box|case|pack|carton)", re.IGNORECASE),
    re.compile(r"(\d{1,2})\s*(?:x|×)\s*\d+(?:[.,]\d+)?\s*(?:ml|cl|l)\b", re.IGNORECASE),
    re.compile(r"(?:cutie|pachet|bax|carton)(?:\s+de)?\s+(\d{1,2})\s+sticle", re.IGNORECASE),
)
_AVAILABLE_MARKERS = (
    "in stock",
    "available",
    "add to cart",
    "buy now",
    "order now",
    "in stoc",
    "disponibil",
    "adauga in cos",
    "cumpara acum",
    "comanda",
)
_UNAVAILABLE_MARKERS = (
    "out of stock",
    "sold out",
    "unavailable",
    "not available",
    "stoc epuizat",
    "epuizat",
    "indisponibil",
    "nu este disponibil",
)
_SUPPORTED_SINGLE_BOTTLE_ML = {187, 250, 375, 500, 750, 1000, 1500, 3000}
_DEPOSIT_MARKERS = ("sgr", "garantie-returnare", "sistemul garantie", "return guarantee")
_OLD_PRICE_MARKERS = ("pret vechi", "pret initial", "original price", "regular price")
_CURRENT_PRICE_MARKERS = ("pret actual", "pret curent", "pret redus", "current price", "sale price", "acum")
_CONDITIONAL_PRICE_PATTERN = re.compile(
    r"(?:cumparati|cumpara|la achizitia|buy|minimum|minim)[^\d]{0,20}\d{1,2}|\b(?:fiecare|each)\b",
    re.IGNORECASE,
)


def _normalized_words(value: str) -> set[str]:
    """Return accent-insensitive alphanumeric words for conservative identity matching."""
    decomposed = unicodedata.normalize("NFKD", value)
    ascii_value = "".join(character for character in decomposed if not unicodedata.combining(character))
    return set(re.findall(r"[a-z0-9]+", ascii_value.casefold()))


def _normalized_text(value: str) -> str:
    """Return accent-insensitive lowercase text while preserving word order."""
    decomposed = unicodedata.normalize("NFKD", value)
    return "".join(character for character in decomposed if not unicodedata.combining(character)).casefold()


def _associated_vintages(page_content: str, wine_name: str) -> set[int]:
    """Return vintages explicitly associated with the requested wine name."""
    identity = r"\W+".join(re.escape(word) for word in re.findall(r"[a-z0-9]+", _normalized_text(wine_name)))
    if not identity:
        return set()
    page_text = _normalized_text(page_content)
    after_name = rf"\b{identity}\b[^\n.]{{0,40}}?\b((?:19|20)\d{{2}})\b"
    before_name = rf"\b((?:19|20)\d{{2}})\b[^\n.]{{0,40}}?\b{identity}\b"
    return {int(year) for pattern in (after_name, before_name) for year in re.findall(pattern, page_text)}


def _parse_amount(value: str) -> Decimal | None:
    """Parse one locale-formatted monetary amount without guessing its currency."""
    compact = value.replace(" ", "").replace("\u00a0", "")
    if "," in compact and "." in compact:
        decimal_separator = "," if compact.rfind(",") > compact.rfind(".") else "."
        thousands_separator = "." if decimal_separator == "," else ","
        compact = compact.replace(thousands_separator, "").replace(decimal_separator, ".")
    elif "," in compact:
        whole, fraction = compact.rsplit(",", 1)
        compact = f"{whole.replace(',', '')}.{fraction}" if len(fraction) == 2 else compact.replace(",", "")
    elif "." in compact:
        whole, fraction = compact.rsplit(".", 1)
        compact = f"{whole.replace('.', '')}.{fraction}" if len(fraction) == 2 else compact.replace(".", "")
    try:
        return Decimal(compact)
    except InvalidOperation:
        return None


def _extract_product_currency_amounts(text: str) -> set[tuple[str, Decimal]]:
    """Extract plausible base product prices while excluding explicit secondary amounts."""
    currencies = {"€": "EUR", "£": "GBP", "LEI": "RON"}
    matches = list(_CURRENCY_AMOUNT_PATTERN.finditer(text))
    struck_spans = [match.span() for match in re.finditer(r"~~.*?~~", text, re.DOTALL)]
    base_amounts: set[tuple[str, Decimal]] = set()
    current_amounts: set[tuple[str, Decimal]] = set()

    for index, match in enumerate(matches):
        amount_text = match.group("amount_after") or match.group("amount_before")
        amount = _parse_amount(amount_text)
        if amount is None:
            continue
        currency = (match.group("currency_before") or match.group("currency_after")).upper()
        evidence = (currencies.get(currency, currency), amount)

        previous_end = matches[index - 1].end() if index > 0 else max(0, match.start() - 80)
        next_start = matches[index + 1].start() if index + 1 < len(matches) else min(len(text), match.end() + 80)
        prefix = _normalized_text(text[previous_end : match.start()])
        suffix = _normalized_text(text[match.end() : next_start])
        local_context = f"{prefix} {suffix}"

        if any(start <= match.start() < end for start, end in struck_spans):
            continue
        if any(marker in local_context for marker in _DEPOSIT_MARKERS):
            continue
        if _CONDITIONAL_PRICE_PATTERN.search(prefix) or re.search(r"\b(?:fiecare|each)\b", suffix):
            continue
        if any(marker in prefix for marker in _OLD_PRICE_MARKERS):
            continue
        if any(marker in prefix for marker in _CURRENT_PRICE_MARKERS):
            current_amounts.add(evidence)
        else:
            base_amounts.add(evidence)

    return current_amounts or base_amounts


def _public_retailer_url(url: str) -> bool:
    """Return whether a retailer candidate has a safe public HTTP source URL."""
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


def _package_quantity(page_content: str) -> tuple[int | None, str | None]:
    """Return one explicitly supported package quantity or a rejection reason."""
    quantities = {
        int(match.group(1))
        for pattern in _PACKAGE_PATTERNS
        for match in pattern.finditer(page_content)
        if int(match.group(1)) > 0
    }
    per_bottle = bool(
        re.search(r"(?:per|/)\s*bottle\b|single bottle\b|(?:per|/)\s*sticla\b|o sticla\b", page_content, re.IGNORECASE)
    )
    if per_bottle:
        quantities.add(1)
    if not quantities:
        volumes_ml: set[int] = set()
        for amount_text, unit in re.findall(r"(\d+(?:[.,]\d+)?)\s*(ml|cl|l)\b", page_content, re.IGNORECASE):
            amount = Decimal(amount_text.replace(",", "."))
            multiplier = {"ml": Decimal("1"), "cl": Decimal("10"), "l": Decimal("1000")}[unit.casefold()]
            volume_ml = int(amount * multiplier)
            if volume_ml in _SUPPORTED_SINGLE_BOTTLE_ML:
                volumes_ml.add(volume_ml)
        if len(volumes_ml) == 1:
            quantities.add(1)
    if not quantities:
        return None, "page does not state whether the price is per bottle or for a package"
    if len(quantities) > 1:
        return None, "page contains conflicting package quantities"
    return quantities.pop(), None


def _validate_retail_price_result(
    result: dict,
    wine_name: str,
    vintage: int | None,
) -> tuple[dict[str, object] | None, str | None]:
    """Validate one candidate exclusively against retailer-page evidence."""
    page_content = result.get("page_content")
    if not isinstance(page_content, str) or not page_content.strip():
        return None, "retailer-page content is unavailable"

    url = str(result.get("url", ""))
    if not _public_retailer_url(url):
        return None, "source URL is not a valid public retailer page"

    page_words = _normalized_words(page_content)
    identity_words = {word for word in _normalized_words(wine_name) if len(word) >= 2}
    if not identity_words or not identity_words.issubset(page_words):
        return None, "retailer page does not support the requested wine identity"
    if vintage is not None and str(vintage) not in page_words:
        return None, f"retailer page does not support vintage {vintage}"
    associated_vintages = _associated_vintages(page_content, wine_name)
    if vintage is not None and associated_vintages - {vintage}:
        return None, "retailer page contains conflicting vintages for the requested wine"

    normalized_page = _normalized_text(page_content)
    if any(marker in normalized_page for marker in _UNAVAILABLE_MARKERS):
        return None, "retailer page marks the offer unavailable"
    if not any(marker in normalized_page for marker in _AVAILABLE_MARKERS):
        return None, "retailer page does not support current availability"

    quantity, quantity_error = _package_quantity(page_content)
    if quantity_error is not None or quantity is None:
        return None, quantity_error

    page_amounts = _extract_product_currency_amounts(page_content)
    if not page_amounts:
        return None, "retailer page does not state an unambiguous price and currency"
    if len(page_amounts) > 1:
        return None, "retailer page contains multiple ambiguous prices or currencies"
    currency, total = next(iter(page_amounts))
    per_bottle = (total / quantity).quantize(Decimal("0.01"))

    snippet = str(result.get("snippet", ""))
    snippet_amounts = _extract_product_currency_amounts(snippet)
    supported_amounts = {(currency, total), (currency, per_bottle)}
    if snippet_amounts and not snippet_amounts.issubset(supported_amounts):
        return None, "search snippet conflicts with retailer-page pricing"

    return (
        {
            "title": str(result.get("title", wine_name)),
            "url": url,
            "currency": currency,
            "total": total,
            "quantity": quantity,
            "per_bottle": per_bottle,
        },
        None,
    )


def _format_verified_price_results(results: list[dict], wine_name: str, vintage: int | None, market: str) -> str:
    """Format only page-verified retailer offers and label every rejected candidate."""
    verified: list[dict[str, object]] = []
    rejected: list[str] = []
    for result in results:
        offer, reason = _validate_retail_price_result(result, wine_name, vintage)
        if offer is not None:
            verified.append(offer)
        else:
            rejected.append(reason or "evidence is incomplete")

    lines = [f"Applied retail market: {market}"]
    if verified:
        lines.append("Verified current retailer listings:")
        for index, offer in enumerate(verified, 1):
            quantity = int(offer["quantity"])
            currency = str(offer["currency"])
            total = Decimal(offer["total"])
            per_bottle = Decimal(offer["per_bottle"])
            if quantity == 1:
                price = f"{currency} {per_bottle:.2f} per bottle"
            else:
                price = f"{currency} {total:.2f} total for {quantity} bottles ({currency} {per_bottle:.2f} per bottle)"
            lines.extend(
                (
                    f"[{index}] {offer['title']}",
                    f"    Price: {price}",
                    "    Availability: in stock",
                    f"    Source: {offer['url']}",
                )
            )
    else:
        lines.append("No verified current retailer listings found. Do not quote a price from the rejected candidates.")

    if rejected:
        lines.append("Unverified candidates:")
        lines.extend(f"- Candidate {index}: {reason}" for index, reason in enumerate(rejected, 1))
    return "\n".join(lines)


def _format_search_results(results: list[dict], domain: str | None = None) -> str:
    """Format structured search results for agent tool output."""
    if not results:
        if domain is not None:
            return f"No web search results found on {domain} for this query."
        return "No web search results found for this query."

    lines: list[str] = []
    for index, result in enumerate(results, 1):
        lines.append(f"[{index}] {result.get('title', 'No title')}")
        lines.append(f"    {result.get('snippet', '')}")
        lines.append(f"    Source: {result.get('url', '')}")
        lines.append("")
    return "\n".join(lines).rstrip()


_engine: WineWebSearchEngine | None = None


def _get_engine() -> WineWebSearchEngine:
    """Return the lazily initialized shared service instance."""
    global _engine
    if _engine is None:
        _engine = WineWebSearchEngine()
    return _engine


@tool
def search_web_for_wine(
    query: Annotated[str, Field(description="Focused query for current wine information.")],
    search_type: Annotated[
        Literal["general", "price", "review", "producer"],
        Field(description="Search intent, used to select query handling and cache lifetime."),
    ] = "general",
    max_results: Annotated[
        int,
        Field(description="Maximum web results to return; values are clamped to 1-10."),
    ] = 5,
    domain: Annotated[
        str | None,
        Field(
            description=(
                "Optional public hostname restriction. Set it only when the user explicitly "
                "supplies a hostname; never infer one from a critic or publication name."
            )
        ),
    ] = None,
) -> str:
    """Search the web for real-time wine information.

    Use this tool when the user asks about current wine prices, availability,
    recent reviews, producer news, or any information that is not covered by
    the local wine knowledge base or the cellar database.

    Do NOT use for general wine education questions (what is tannin, how is
    Champagne made, etc.) — the RAG knowledge base answers those better.

    Args:
        query: The search query. Be specific: include wine name, vintage, and
               region when known. Examples:
               - "Chateau Margaux 2015 current price"
               - "Domaine Leflaive winemaker 2025"
               - "Bordeaux 2023 en primeur results"
        search_type: Query category — affects cache TTL. One of:
                     'general' (12 h), 'price' (24 h), 'review' (7 days),
                     'producer' (30 days). Default 'general'.
        max_results: Number of results to return (1-10). Default 5.
        domain: Optional public hostname explicitly supplied by the user, e.g. "vivino.com".
                Never invent or infer a hostname from a publication name. Use a hostname, not a URL.
                Restricts results to that hostname and its subdomains; never retry unrestricted.

    Returns:
        Numbered list of search results with title, snippet, and source URL.
        Returns a fallback message if no results are found.

    Example:
        >>> search_web_for_wine.invoke({"query": "Sassicaia 2019 release news", "search_type": "general"})
        >>> search_web_for_wine.invoke({"query": "Ridge Monte Bello winemaker", "search_type": "producer"})
    """
    try:
        if domain is not None:
            domain = normalize_domain(domain)
        domain_options = {"domain": domain} if domain is not None else {}
        max_results = min(max(max_results, 1), 10)
        suffix = {
            "price": " wine price buy retail",
            "review": " wine review score rating",
            "producer": " winery winemaker producer",
        }.get(search_type, "")
        full_query = f"{query}{suffix}".strip()
        results = _get_engine().search(full_query, search_type=search_type, max_results=max_results, **domain_options)
        return _format_search_results(results, domain)
    except Exception:
        logger.exception("Unexpected failure while searching the web for wine")
        raise


@tool
def search_wine_price(
    wine_name: Annotated[str, Field(description="Full wine name, including producer when known.")],
    vintage: Annotated[int | None, Field(description="Optional exact vintage year.")] = None,
    market: Annotated[
        str | None,
        Field(description="Optional retail country market explicitly requested by the user."),
    ] = None,
    force_refresh: Annotated[
        bool,
        Field(description="Bypass and replace the matching 24-hour cache entry when the user requests a refresh."),
    ] = False,
    domain: Annotated[
        str | None,
        Field(
            description=(
                "Optional public hostname restriction. Set it only when the user explicitly "
                "supplies a hostname; never infer one from a retailer name."
            )
        ),
    ] = None,
) -> str:
    """Search the web for current retail prices of a specific wine.

    Use this tool when the user asks how much a wine costs, whether a price is
    fair, or where to buy a wine. Prefer this over search_web_for_wine when the
    question is specifically about pricing.

    Args:
        wine_name: Full wine name including producer if known, e.g. "Opus One",
                   "Giacomo Conterno Barolo Riserva", "Chateau Petrus".
        vintage: Optional vintage year, e.g. 2018. Omit for non-vintage wines.
        market: Optional retail country market explicitly requested by the user.
                Defaults to the configured retail market (Romania).
        force_refresh: Whether to bypass and replace matching cached evidence.
                       Set only when the user requests a refresh or correction.
        domain: Optional public hostname explicitly supplied by the user, e.g. "vivino.com".
                Never invent or infer a hostname from a publication name. Use a hostname, not a URL.
                Restricts results to that hostname and its subdomains; never retry unrestricted.

    Returns:
        Numbered list of search results focused on price and availability.

    Example:
        >>> search_wine_price.invoke({"wine_name": "Sassicaia", "vintage": 2019})
        >>> search_wine_price.invoke({"wine_name": "Domaine Leflaive Batard-Montrachet", "vintage": 2020})
    """
    try:
        if domain is not None:
            domain = normalize_domain(domain)
        domain_options = {"domain": domain} if domain is not None else {}
        configured_market = str(get_config().web_search.default_market)
        selected_market = normalize_market(market if market is not None else configured_market)
        vintage_str = str(vintage) if vintage else ""
        query = f"{wine_name} {vintage_str} wine price buy retail {selected_market}".strip()
        results = _get_engine().search(
            query,
            search_type="price",
            market=selected_market,
            include_raw_content=True,
            force_refresh=force_refresh,
            extract_missing_content=True,
            candidate_name=wine_name,
            candidate_vintage=vintage,
            **domain_options,
        )
        return _format_verified_price_results(results, wine_name, vintage, selected_market)
    except Exception:
        logger.exception("Unexpected failure while searching wine prices")
        raise


@tool
def search_wine_reviews(
    wine_name: Annotated[str, Field(description="Full wine name, including producer when known.")],
    vintage: Annotated[int | None, Field(description="Optional exact vintage year.")] = None,
    reviewer: Annotated[
        str | None,
        Field(description="Optional critic or publication name; this is not a hostname."),
    ] = None,
    domain: Annotated[
        str | None,
        Field(
            description=(
                "Optional public hostname restriction. Set it only when the user explicitly "
                "supplies a hostname; never infer one from the reviewer or publication."
            )
        ),
    ] = None,
) -> str:
    """Search the web for critic reviews and scores for a specific wine.

    Use this tool when the user asks about ratings, scores, tasting notes from
    major publications, or critic opinions for a wine.

    Args:
        wine_name: Full wine name including producer if known.
        vintage: Optional vintage year.
        reviewer: Optional publication or critic name, e.g. "Wine Advocate",
                  "Vinous", "James Suckling", "Jancis Robinson", "Decanter".
                  Omit to search all sources.
        domain: Optional public hostname explicitly supplied by the user, e.g. "vivino.com".
                Never invent or infer a hostname from a publication name. Use a hostname, not a URL.
                Restricts results to that hostname and its subdomains; never retry unrestricted.

    Returns:
        Numbered list of search results focused on reviews and scores.

    Example:
        >>> search_wine_reviews.invoke({"wine_name": "Barolo Riserva Monfortino", "vintage": 2016})
        >>> search_wine_reviews.invoke({"wine_name": "Penfolds Grange", "vintage": 2018, "reviewer": "Wine Advocate"})
    """
    try:
        if domain is not None:
            domain = normalize_domain(domain)
        domain_options = {"domain": domain} if domain is not None else {}
        vintage_str = str(vintage) if vintage else ""
        reviewer_str = reviewer or ""
        query = f"{wine_name} {vintage_str} {reviewer_str} wine review score rating".strip()
        results = _get_engine().search(query, search_type="review", **domain_options)
        return _format_search_results(results, domain)
    except Exception:
        logger.exception("Unexpected failure while searching wine reviews")
        raise


TOOL_DEFINITIONS: tuple[ToolDefinition, ...] = (
    ToolDefinition(
        tool=search_web_for_wine,
        metadata=ToolMetadata(
            name="search_web_for_wine",
            category=ToolCategory.WEB_SEARCH,
            tier=ToolTier.EXTENDED,
            prerequisites=(ToolPrerequisite.WEB_SEARCH_CONFIG,),
            cost_class=CostClass.CHEAP,
            latency_class=LatencyClass.SLOW,
            idempotent=True,
            capability="Search the web for current wine information and availability.",
        ),
    ),
    ToolDefinition(
        tool=search_wine_price,
        metadata=ToolMetadata(
            name="search_wine_price",
            category=ToolCategory.WEB_SEARCH,
            tier=ToolTier.EXTENDED,
            prerequisites=(ToolPrerequisite.WEB_SEARCH_CONFIG,),
            cost_class=CostClass.CHEAP,
            latency_class=LatencyClass.SLOW,
            idempotent=True,
            capability="Search the web for current wine prices and retail availability.",
        ),
    ),
    ToolDefinition(
        tool=search_wine_reviews,
        metadata=ToolMetadata(
            name="search_wine_reviews",
            category=ToolCategory.WEB_SEARCH,
            tier=ToolTier.EXTENDED,
            prerequisites=(ToolPrerequisite.WEB_SEARCH_CONFIG,),
            cost_class=CostClass.CHEAP,
            latency_class=LatencyClass.SLOW,
            idempotent=True,
            capability="Search the web for current critic reviews and wine scores.",
        ),
    ),
)

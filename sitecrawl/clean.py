"""Turn a page's HTML into titled blocks of Markdown, using rules only."""

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from bs4 import BeautifulSoup
from markdownify import markdownify

REMOVED_TAGS = ["script", "style", "noscript", "svg", "nav", "form", "iframe", "img", "button", "template"]

# Accessibility and cookie widgets describe themselves, not the company.
WIDGET_TEXT = re.compile(
    r"accessibility (menu|adjustments|statement)|screen.reader|control-f\d+"
    r"|(accept|manage|reject).{0,20}cookies|skip to (main |primary )?(content|navigation)"
    r"|^(go to|back to) top$|this field is for validation|^\W*lorem ipsum",
    re.IGNORECASE,
)


# Invisible characters, and page-builder tags such as [vc_row] that a site failed to render.
LEFTOVER_CODE = re.compile(r"[\u200b-\u200d\ufeff]|\[/?\w+\\?_[^\]]*\]")


@dataclass
class Page:
    url: str
    title: str
    blocks: list[str]


def read_structured_data(soup):
    """Yield every object in the page's JSON-LD, including nested ones."""
    pending = []

    for script in soup.find_all("script", type="application/ld+json"):
        try:
            pending.append(json.loads(script.string or ""))
        except json.JSONDecodeError:
            continue

    while pending:
        item = pending.pop()

        if isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, dict):
            yield item
            pending.extend(value for value in item.values() if isinstance(value, (dict, list)))


def has_type(item, wanted):
    types = item.get("@type", [])
    return any(str(name).endswith(wanted) for name in (types if isinstance(types, list) else [types]))


def is_past_event(items):
    """True when the page is about events that are all over."""
    dates = [str(item.get("endDate") or item.get("startDate") or "") for item in items if has_type(item, "Event")]
    yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).date().isoformat()

    return bool(dates) and all(date and date[:10] < yesterday for date in dates)


def describe_products(items):
    """Prices are often drawn by scripts, so take them from the structured data."""
    lines = []

    for item in items:
        if not has_type(item, "Product"):
            continue

        offers = item.get("offers") or item.get("Offers") or {}
        offer = offers[0] if isinstance(offers, list) and offers else offers
        price = offer.get("price") or offer.get("lowPrice") if isinstance(offer, dict) else None

        if item.get("name") and price:
            currency = offer.get("priceCurrency", "")
            lines.append(f"{item['name']}: price {price} {currency}".strip())

    return lines


def read_page(url, html):
    """Return the page's text, or None when it should not be indexed."""
    soup = BeautifulSoup(html, "lxml")
    items = list(read_structured_data(soup))

    if is_past_event(items):
        return None

    title = soup.title.get_text(" ", strip=True) if soup.title else url
    description = soup.find("meta", attrs={"name": "description"})
    summary = (description.get("content") or "").strip() if description else ""

    for tag in soup(REMOVED_TAGS):
        tag.decompose()

    markdown = markdownify(str(soup.body or soup), heading_style="ATX", strip=["a"])
    blocks = [summary] if summary else []
    blocks += describe_products(items)

    for block in re.split(r"\n\s*\n+", markdown):
        text = re.sub(r"[ \t\xa0]+", " ", LEFTOVER_CODE.sub("", block)).strip()

        if text and not WIDGET_TEXT.search(text[:200]):
            blocks.append(text)

    return Page(url=url, title=title, blocks=blocks)

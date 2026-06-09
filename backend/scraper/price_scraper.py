"""
Price scraper — fetches product listings from Indian e-commerce stores.
Uses requests + BeautifulSoup with realistic headers and multiple fallbacks.
"""
import re
import time
import random
import logging
import requests
from bs4 import BeautifulSoup
from urllib.parse import quote_plus

log = logging.getLogger(__name__)

# Hardcoded pool of current, realistic User-Agent strings.
# Avoids fake-useragent which throws "Impersonating X is not supported" errors.
_UA_POOL = [
    # Chrome 124 on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.6367.82 Safari/537.36",
    # Chrome 123 on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/123.0.6312.122 Safari/537.36",
    # Chrome 124 on macOS
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.6367.82 Safari/537.36",
    # Edge 124 on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.6367.82 Safari/537.36 Edg/124.0.2478.51",
    # Firefox 125 on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:125.0) "
    "Gecko/20100101 Firefox/125.0",
    # Firefox 124 on macOS
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14.4; rv:124.0) "
    "Gecko/20100101 Firefox/124.0",
]

_BASE_HEADERS = {
    "Accept-Language": "en-IN,en;q=0.9,hi;q=0.8",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
    "DNT": "1",
}


def _make_headers(extra=None):
    """Build a fresh headers dict with a random UA each call."""
    h = {**_BASE_HEADERS, "User-Agent": random.choice(_UA_POOL)}
    if extra:
        h.update(extra)
    return h


def _get(url, timeout=12, extra_headers=None):
    """GET with a fresh session + randomised UA. Retries once on 503/429."""
    for attempt in range(2):
        session = requests.Session()
        session.max_redirects = 5
        try:
            r = session.get(url, headers=_make_headers(extra_headers),
                            timeout=timeout, allow_redirects=True)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 503) and attempt == 0:
                log.warning("Got %s from %s — retrying after delay", r.status_code, url)
                import time as _time
                _time.sleep(2.5)
                continue
            log.warning("GET %s returned HTTP %s", url, r.status_code)
        except Exception as e:
            log.warning("GET %s failed: %s", url, e)
        break
    return None


def _parse_price(text: str) -> str | None:
    """Extract a numeric price string from raw text."""
    if not text:
        return None
    text = text.replace("\xa0", " ").replace(",", "").strip()
    m = re.search(r'[₹$]?\s*(\d[\d,]*)', text)
    if m:
        digits = re.sub(r'\D', '', m.group(0))
        if 100 <= int(digits) <= 10_000_000:
            return "₹" + "{:,}".format(int(digits))
    return None


def _rating_float(text: str) -> float | None:
    m = re.search(r'(\d[\.,]\d)', text or "")
    if m:
        try:
            return float(m.group(1).replace(",", "."))
        except ValueError:
            pass
    return None


# ── Amazon IN ────────────────────────────────────────────────────────────────

def _scrape_amazon(query: str) -> list[dict]:
    results = []
    url = f"https://www.amazon.in/s?k={quote_plus(query)}&ref=nb_sb_noss"
    r = _get(url)
    if not r:
        return results

    soup = BeautifulSoup(r.text, "lxml")
    items = soup.select("div[data-component-type='s-search-result']")[:5]

    for item in items:
        try:
            # Title
            title_tag = item.select_one("h2 a span") or item.select_one(".a-size-medium")
            title = title_tag.get_text(strip=True) if title_tag else None
            if not title:
                continue

            # Price
            price = None
            price_whole = item.select_one(".a-price-whole")
            if price_whole:
                price_txt = price_whole.get_text(strip=True)
                price = _parse_price("₹" + price_txt)

            # Rating
            rating = None
            rating_tag = item.select_one("span.a-icon-alt") or item.select_one("[aria-label*='out of 5']")
            if rating_tag:
                rating = _rating_float(rating_tag.get("aria-label") or rating_tag.get_text())

            # Review count
            review_tag = item.select_one("span.a-size-base.s-underline-text")
            reviews = review_tag.get_text(strip=True) if review_tag else None

            # URL
            link_tag = item.select_one("h2 a")
            product_url = ("https://www.amazon.in" + link_tag["href"]) if link_tag and link_tag.get("href") else url

            if price:
                results.append({
                    "store": "Amazon",
                    "title": title[:80],
                    "price": price,
                    "rating": rating,
                    "reviews": reviews,
                    "url": product_url,
                    "logo": "amazon",
                })
        except Exception as e:
            log.debug("Amazon item parse error: %s", e)

    return results


# ── Flipkart ─────────────────────────────────────────────────────────────────

def _scrape_flipkart(query: str) -> list[dict]:
    results = []
    url = f"https://www.flipkart.com/search?q={quote_plus(query)}&otracker=search"
    r = _get(url)
    if not r:
        return results

    soup = BeautifulSoup(r.text, "lxml")

    # Flipkart changes its CSS frequently — try multiple selectors
    cards = (
        soup.select("div._1AtVbE") or
        soup.select("div.tUxRFH") or
        soup.select("div._13oc-S") or
        soup.select("div[data-id]")
    )

    for card in cards[:6]:
        try:
            title_tag = (
                card.select_one("div._4rR01T") or
                card.select_one("a.s1Q9rs") or
                card.select_one("div.KzDlHZ") or
                card.select_one("a.IRpwTa")
            )
            title = title_tag.get_text(strip=True) if title_tag else None
            if not title or len(title) < 4:
                continue

            price_tag = (
                card.select_one("div._30jeq3") or
                card.select_one("div.Nx9bqj") or
                card.select_one("div._1_WHN1")
            )
            price = _parse_price(price_tag.get_text() if price_tag else None)

            rating_tag = (
                card.select_one("div._3LWZlK") or
                card.select_one("div.XQDdHH")
            )
            rating = _rating_float(rating_tag.get_text() if rating_tag else None)

            review_tag = card.select_one("span._2_R_DZ") or card.select_one("span.Wphh3N")
            reviews = review_tag.get_text(strip=True) if review_tag else None

            link_tag = card.select_one("a[href]")
            href = link_tag["href"] if link_tag else ""
            product_url = ("https://www.flipkart.com" + href) if href.startswith("/") else href or url

            if price:
                results.append({
                    "store": "Flipkart",
                    "title": title[:80],
                    "price": price,
                    "rating": rating,
                    "reviews": reviews,
                    "url": product_url,
                    "logo": "flipkart",
                })
        except Exception as e:
            log.debug("Flipkart item parse error: %s", e)

    return results


# ── Croma ─────────────────────────────────────────────────────────────────────

def _scrape_croma(query: str) -> list[dict]:
    results = []
    url = f"https://www.croma.com/searchB?q={quote_plus(query)}%3Arelevance&text={quote_plus(query)}"
    r = _get(url)
    if not r:
        return results

    soup = BeautifulSoup(r.text, "lxml")
    cards = soup.select("li.product-item") or soup.select("div.product-item")

    for card in cards[:5]:
        try:
            title_tag = card.select_one("h3.product-title") or card.select_one("a.product-title")
            title = title_tag.get_text(strip=True) if title_tag else None
            if not title:
                continue

            price_tag = card.select_one("span.amount") or card.select_one("span[itemprop='price']")
            price = _parse_price(price_tag.get_text() if price_tag else None)

            link_tag = card.select_one("a[href]")
            href = link_tag["href"] if link_tag else ""
            product_url = ("https://www.croma.com" + href) if href.startswith("/") else href or url

            rating_tag = card.select_one("div.rating") or card.select_one("span.rating-number")
            rating = _rating_float(rating_tag.get_text() if rating_tag else None)

            if price:
                results.append({
                    "store": "Croma",
                    "title": title[:80],
                    "price": price,
                    "rating": rating,
                    "reviews": None,
                    "url": product_url,
                    "logo": "croma",
                })
        except Exception as e:
            log.debug("Croma item parse error: %s", e)

    return results


# ── Reliance Digital ──────────────────────────────────────────────────────────

def _scrape_reliance(query: str) -> list[dict]:
    results = []
    url = f"https://www.reliancedigital.in/search?q={quote_plus(query)}"
    r = _get(url)
    if not r:
        return results

    soup = BeautifulSoup(r.text, "lxml")
    cards = soup.select("div.sp__product") or soup.select("li.product-item")

    for card in cards[:4]:
        try:
            title_tag = card.select_one("p.sp__name") or card.select_one("span.product-name")
            title = title_tag.get_text(strip=True) if title_tag else None
            if not title:
                continue

            price_tag = card.select_one("span.TextWeb__Text-sc") or card.select_one("span.price")
            price = _parse_price(price_tag.get_text() if price_tag else None)

            link_tag = card.select_one("a[href]")
            href = link_tag["href"] if link_tag else ""
            product_url = ("https://www.reliancedigital.in" + href) if href.startswith("/") else url

            if price:
                results.append({
                    "store": "Reliance Digital",
                    "title": title[:80],
                    "price": price,
                    "rating": None,
                    "reviews": None,
                    "url": product_url,
                    "logo": "reliance",
                })
        except Exception as e:
            log.debug("Reliance item parse error: %s", e)

    return results


# ── Query sanitisation ────────────────────────────────────────────────────────

# Colour / finish words that appear on product packaging but hurt search accuracy
_COLOUR_FINISH_WORDS = [
    # Apple
    "natural titanium", "blue titanium", "white titanium", "black titanium",
    "midnight", "starlight", "product red", "(product)red",
    "space grey", "space gray", "silver", "gold", "alpine green",
    "sierra blue", "pacific blue", "graphite", "deep purple",
    "sky blue", "teal", "ultramarine", "desert titanium",
    # Samsung
    "phantom black", "phantom white", "phantom silver", "phantom violet",
    "cream", "lavender", "green", "light pink", "navy", "graphite",
    "titanium black", "titanium gray", "titanium violet", "titanium yellow",
    # Generic colours
    "matte black", "glossy black", "rose gold", "coral", "mint",
    "red", "blue", "white", "black", "pink", "yellow", "orange", "purple",
]

# Compile a single regex for efficiency (longest patterns first to avoid partial matches)
_COLOUR_FINISH_WORDS.sort(key=len, reverse=True)
_COLOUR_RE = re.compile(
    r'\b(?:' + '|'.join(re.escape(w) for w in _COLOUR_FINISH_WORDS) + r')\b',
    re.IGNORECASE,
)


def _build_search_query(raw_product_name: str) -> str:
    """
    Strip colour/finish words from a product name so searches return
    accurate results regardless of the colour variant shown in the image.

    Example:
        "Apple iPhone 15 Pro Natural Titanium" → "Apple iPhone 15 Pro"
    """
    cleaned = _COLOUR_RE.sub('', raw_product_name)
    # Collapse multiple spaces left by removals
    cleaned = re.sub(r'\s{2,}', ' ', cleaned).strip().rstrip(',').strip()
    return cleaned if cleaned else raw_product_name


# ── Public entry point ────────────────────────────────────────────────────────

def search_all_stores(query: str) -> dict:
    """
    Scrape all stores for `query`.
    Colour/finish words (e.g. "Natural Titanium", "Midnight") are stripped
    from the query before searching so results are not missed due to variant text.

    Returns {
        'results': [product_dict, ...],   sorted by price asc
        'errors':  {'StoreName': 'reason', ...}
    }
    """
    query = _build_search_query(query)
    log.info("Sanitised search query: '%s'", query)

    scrapers = [
        ("Amazon",          _scrape_amazon),
        ("Flipkart",        _scrape_flipkart),
        ("Croma",           _scrape_croma),
        ("Reliance Digital",_scrape_reliance),
    ]

    all_results = []
    errors = {}

    for store_name, fn in scrapers:
        try:
            items = fn(query)
            all_results.extend(items)
            log.info("%s returned %d items for query '%s'", store_name, len(items), query)
        except Exception as e:
            errors[store_name] = str(e)
            log.error("%s scrape error: %s", store_name, e)
        # Small delay between stores to be polite
        time.sleep(random.uniform(0.3, 0.8))

    # Sort by numeric price
    def price_sort_key(r):
        p = re.sub(r'[^\d]', '', r.get("price") or "99999999")
        return int(p) if p else 99999999

    all_results.sort(key=price_sort_key)
    return {"results": all_results, "errors": errors}

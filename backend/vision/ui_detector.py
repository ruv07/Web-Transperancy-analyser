"""
backend/vision/ui_detector.py

Product extractor — supports two modes:
  1. OCR  : pytesseract reads text directly from the uploaded image.
  2. Gemini Vision (preferred): Google Gemini 1.5 Flash identifies the product
     from the image and returns a structured JSON with brand / model / name.

After product identification the module scrapes Amazon India, Flipkart, Croma,
and Myntra for live prices using curl_cffi (TLS fingerprint impersonation) and
rotates browser impersonation profiles to avoid bot-detection blocks.

System requirements
-------------------
  sudo apt-get install tesseract-ocr          # OCR fallback
  pip install pytesseract pillow              # OCR
  pip install curl_cffi                       # TLS-fingerprint-safe HTTP
  pip install google-generativeai             # Gemini Vision
  pip install beautifulsoup4 lxml             # HTML parsing
"""

from __future__ import annotations

import os
import re
import time
import random
import logging
import subprocess as _sp

logger = logging.getLogger(__name__)

# ── pytesseract — auto-detect binary path ────────────────────────────────────
try:
    import pytesseract
    from PIL import Image

    _CANDIDATES = [
        "/opt/homebrew/bin/tesseract",   # macOS Apple Silicon
        "/usr/local/bin/tesseract",      # macOS Intel Homebrew
        "/usr/bin/tesseract",            # Linux apt-get
    ]
    for _p in _CANDIDATES:
        if os.path.isfile(_p):
            pytesseract.pytesseract.tesseract_cmd = _p
            break
    else:
        try:
            _w = _sp.check_output(["which", "tesseract"], text=True).strip()
            if _w:
                pytesseract.pytesseract.tesseract_cmd = _w
        except Exception:
            pass

    PYTESSERACT_AVAILABLE = True
except ImportError:
    PYTESSERACT_AVAILABLE = False

# ── Gemini Vision ─────────────────────────────────────────────────────────────
try:
    import google.generativeai as genai
    _GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
    if _GEMINI_KEY:
        genai.configure(api_key=_GEMINI_KEY)
    GEMINI_AVAILABLE = bool(_GEMINI_KEY)
except ImportError:
    GEMINI_AVAILABLE = False

# ── curl_cffi — TLS-fingerprint-safe HTTP ────────────────────────────────────
try:
    from curl_cffi import requests as cffi_requests
    CURL_CFFI_AVAILABLE = True
except ImportError:
    import requests as cffi_requests          # plain requests as fallback
    CURL_CFFI_AVAILABLE = False
    logger.warning(
        "curl_cffi not installed — falling back to requests. "
        "Bot-detection blocks are likely. Run: pip install curl_cffi"
    )

# ── URL encoding helper (works with both curl_cffi and plain requests) ────────
try:
    from urllib.parse import quote as _url_quote
except ImportError:
    from urllib import quote as _url_quote

# ── Site metadata ─────────────────────────────────────────────────────────────
SITE_META = {
    "Amazon India":     {"logo": "fab fa-amazon",        "color": "#FF9900"},
    "Flipkart":         {"logo": "fas fa-shopping-bag",  "color": "#2874F0"},
    "Croma":            {"logo": "fas fa-store",         "color": "#00A64F"},
    "Myntra":           {"logo": "fas fa-tshirt",        "color": "#FF3F6C"},
    "Reliance Digital": {"logo": "fas fa-bolt",          "color": "#0076BE"},
    "Snapdeal":         {"logo": "fas fa-percent",       "color": "#E40046"},
    "Shopclues":        {"logo": "fas fa-tag",           "color": "#F37021"},
}

TIMEOUT = 18  # seconds

# ── Browser impersonation profiles (curl_cffi) ────────────────────────────────
_IMPERSONATE_POOL = [
    "chrome120", "chrome119", "chrome116",
    "edge120",   "edge119",
    "safari17_0", "safari16_5",
    "chrome124",
]


def _get_impersonate():
    return random.choice(_IMPERSONATE_POOL)


# ── Shared header pools ───────────────────────────────────────────────────────
_UA_POOL = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 Edg/124.0.0.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_4_1) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4.1 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:125.0) Gecko/20100101 Firefox/125.0",
]


def _base_headers(referer: str = "") -> dict:
    ua = random.choice(_UA_POOL)
    h = {
        "User-Agent": ua,
        "Accept-Language": "en-IN,en;q=0.9,hi;q=0.7",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Encoding": "gzip, deflate, br",
        "DNT": "1",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-User": "?1",
        "Sec-Fetch-Dest": "document",
    }
    if referer:
        h["Referer"] = referer
        h["Sec-Fetch-Site"] = "same-origin"
    return h


def _get(url: str, *, referer: str = "", extra_headers: dict | None = None):
    """GET via curl_cffi with TLS impersonation, or plain requests fallback."""
    headers = _base_headers(referer)
    if extra_headers:
        headers.update(extra_headers)

    if CURL_CFFI_AVAILABLE:
        return cffi_requests.get(
            url,
            headers=headers,
            impersonate=_get_impersonate(),
            timeout=TIMEOUT,
            allow_redirects=True,
        )
    else:
        import requests as _req
        session = _req.Session()
        session.headers.update(headers)
        return session.get(url, timeout=TIMEOUT, allow_redirects=True)


# ── Known brands ──────────────────────────────────────────────────────────────
KNOWN_BRANDS = [
    "apple", "samsung", "sony", "lg", "mi", "xiaomi", "realme", "oppo",
    "vivo", "oneplus", "nokia", "motorola", "lenovo", "hp", "dell", "asus",
    "acer", "boat", "jbl", "bose", "philips", "havells", "whirlpool",
    "ifb", "bosch", "godrej", "voltas", "daikin", "bajaj", "prestige",
    "nike", "adidas", "puma", "levi", "levis", "zara",
    "canon", "nikon", "fujifilm", "logitech", "corsair", "razer",
    "intel", "amd", "nvidia", "toshiba", "hitachi", "panasonic",
    "google", "microsoft", "amazon", "iqoo", "poco", "tecno", "infinix",
]

PRICE_RE = re.compile(
    r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d{1,2})?)"
    r"|(?<!\w)([\d]{1,3}(?:,\d{3})+(?:\.\d{1,2})?)"
    r"|\b(\d{4,6}(?:\.\d{1,2})?)\b",
    re.IGNORECASE,
)

MODEL_RE = re.compile(
    r"\b([A-Z]{1,4}[-\s]?\d{2,6}[A-Z0-9\-]{0,8})\b"
    r"|\b(\d{1,2}\s?(?:GB|TB|MP|mAh|W|Hz|inch|\"))\b",
    re.IGNORECASE,
)


# =============================================================================
# OCR helpers
# =============================================================================

def _extract_price(lines):
    candidates = []
    for line in lines:
        for m in PRICE_RE.finditer(line):
            raw = m.group(1) or m.group(2) or m.group(3) or ""
            try:
                num = int(re.sub(r"[,\.].*", "", raw.replace(",", "")))
                if 50 <= num <= 5_000_000:
                    candidates.append((num, raw))
            except ValueError:
                pass
    if not candidates:
        return ""
    candidates.sort(key=lambda x: x[0])
    return f"₹{candidates[-1][1]}"


def _extract_brand(lines):
    full = " ".join(lines).lower()
    for brand in KNOWN_BRANDS:
        if re.search(r"\b" + re.escape(brand) + r"\b", full):
            return brand.title()
    return ""


def _extract_model(lines):
    for line in lines:
        m = MODEL_RE.search(line)
        if m:
            return (m.group(1) or m.group(2) or "").strip()
    return ""


def _infer_product_name(lines, brand):
    candidates = []
    for line in lines:
        line = line.strip()
        if len(line) < 5 or len(line) > 120:
            continue
        if PRICE_RE.search(line):
            continue
        if re.match(r"^https?://", line, re.I):
            continue
        upper_ratio = sum(1 for c in line if c.isupper()) / (len(line) + 1)
        score = len(line) + upper_ratio * 20
        candidates.append((score, line))
    if not candidates:
        return ""
    candidates.sort(reverse=True)
    return candidates[0][1]


def _build_search_query(product_name, brand, model):
    parts = []
    if brand and brand.lower() not in product_name.lower():
        parts.append(brand)
    parts.append(product_name[:60])
    if model and model not in product_name:
        parts.append(model)
    return " ".join(parts).strip()


# =============================================================================
# Gemini Vision
# =============================================================================

_GEMINI_PROMPT = """
You are a product identification expert. Analyse the image and identify the product shown.

Return ONLY a valid JSON object (no markdown, no code fences) with these exact keys:
{
  "product_name": "Full product name as it would appear in an online store",
  "brand": "Brand / manufacturer name",
  "model": "Model number or variant (e.g. iPhone 15 Pro, Galaxy S24 Ultra)",
  "category": "One of: Smartphone, Laptop, Tablet, Headphones, Speaker, TV, Camera, Watch, Footwear, Clothing, Appliance, Other",
  "detected_price": "Price visible in the image with the rupee symbol, or empty string",
  "confidence": "high | medium | low",
  "search_query": "Best 5-8 word search phrase to find this product on Amazon India or Flipkart"
}

Rules:
- If brand is visible in the image, use the exact brand name.
- Keep search_query concise and shop-friendly (e.g. Apple iPhone 15 Pro 256GB).
- Do NOT include markdown, explanations, or any text outside the JSON.
- If the image is unclear or contains no identifiable product, return confidence low and empty strings for other fields.
"""


def _gemini_identify(image_path: str) -> dict | None:
    """Call Gemini 1.5 Flash to identify the product. Returns result dict or None."""
    if not GEMINI_AVAILABLE:
        return None
    try:
        import json as _json
        import google.generativeai as _genai
        from PIL import Image as _PILImage

        img = _PILImage.open(image_path)
        model = _genai.GenerativeModel("gemini-2.0-flash")
        response = model.generate_content([_GEMINI_PROMPT, img])

        raw = (response.text or "").strip()
        # Strip markdown code fences if present
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```$", "", raw).strip()

        data = _json.loads(raw)

        product_name = data.get("product_name", "").strip()
        brand        = data.get("brand", "").strip()
        model_num    = data.get("model", "").strip()
        search_query = data.get("search_query", "").strip()

        if not search_query:
            search_query = _build_search_query(product_name, brand, model_num)

        return {
            "product_name":   product_name,
            "brand":          brand,
            "model":          model_num,
            "detected_price": data.get("detected_price", ""),
            "search_query":   search_query,
            "confidence":     data.get("confidence", "medium"),
            "raw_text":       f"[Gemini Vision] {product_name}",
            "all_lines":      [product_name],
            "error":          None,
            "_source":        "gemini",
        }
    except Exception as e:
        logger.warning("Gemini Vision failed: %s", e)
        return None


# =============================================================================
# Price helpers
# =============================================================================

def _clean_price(text: str) -> str:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    m = re.search(r"[₹$£€][\s]?[\d,]+(?:\.\d{1,2})?", text)
    if m:
        return re.sub(r"\s", "", m.group(0))
    m2 = re.search(r"[\d,]{4,}", text)
    return f"₹{m2.group(0)}" if m2 else text[:30]


def _price_int(price_str: str) -> int:
    nums = re.findall(r"\d+", price_str.replace(",", ""))
    if not nums:
        return 999_999
    try:
        return int("".join(nums[:2]))
    except ValueError:
        return 999_999


def _make_item(site, name, price_str, url, rating=""):
    price = _clean_price(price_str)
    return {
        "site":          site,
        "site_logo":     SITE_META[site]["logo"],
        "site_color":    SITE_META[site]["color"],
        "name":          (name or "").strip()[:130],
        "price":         price,
        "price_numeric": _price_int(price),
        "url":           url or "",
        "rating":        rating or "",
    }


# =============================================================================
# Amazon India scraper
# =============================================================================

def _search_amazon(query: str) -> list:
    """
    Scrape Amazon India search results.

    CSS selectors (verified April 2026):
      Cards   : [data-component-type="s-search-result"]  OR  div.s-result-item[data-asin]
      Title   : h2 a span  |  h2 span.a-text-normal  |  span.a-size-medium.a-color-base.a-text-normal
      Price   : .a-price .a-offscreen  (most reliable)  |  .a-price-whole  |  span.a-color-price
      Link    : h2 a[href]
      Rating  : span.a-icon-alt
    """
    results = []
    try:
        url = f"https://www.amazon.in/s?k={_url_quote(query)}&ref=nb_sb_noss"
        r = _get(url, referer="https://www.amazon.in/")

        if "robot" in r.text.lower() or "captcha" in r.text.lower() or r.status_code in (503, 403):
            logger.warning("Amazon: bot-check page received (status %s)", r.status_code)
            return [{"site": "Amazon India", "error": "Bot-check triggered — try again later.",
                     **SITE_META["Amazon India"], "price_numeric": 999_999}]

        from bs4 import BeautifulSoup
        soup = BeautifulSoup(r.text, "lxml")

        cards = soup.select('[data-component-type="s-search-result"]')
        if not cards:
            cards = soup.select("div.s-result-item[data-asin]")

        for card in cards[:6]:
            asin = card.get("data-asin", "")
            if not asin:
                continue

            name_el = (
                card.select_one("h2 a span")
                or card.select_one("h2 span.a-text-normal")
                or card.select_one("span.a-size-medium.a-color-base.a-text-normal")
                or card.select_one("h2 span")
            )
            price_el = (
                card.select_one(".a-price .a-offscreen")
                or card.select_one(".a-price-whole")
                or card.select_one("span.a-color-price")
            )
            link_el   = card.select_one("h2 a[href]")
            rating_el = card.select_one("span.a-icon-alt")

            if not name_el or not link_el:
                continue

            href     = link_el.get("href", "")
            full_url = f"https://www.amazon.in{href}" if href.startswith("/") else href
            full_url = re.sub(r"/ref=.*$", "", full_url)

            results.append(_make_item(
                "Amazon India",
                name_el.get_text(strip=True),
                price_el.get_text() if price_el else "",
                full_url,
                rating_el.get_text(strip=True) if rating_el else "",
            ))

        if not results:
            logger.debug("Amazon: no cards parsed (page len=%d)", len(r.text))

    except Exception as e:
        logger.exception("Amazon scrape error")
        results.append({"site": "Amazon India", "error": str(e),
                        **SITE_META["Amazon India"], "price_numeric": 999_999})
    return results


# =============================================================================
# Flipkart scraper
# =============================================================================

def _search_flipkart(query: str) -> list:
    """
    Scrape Flipkart search results.

    Flipkart uses obfuscated class names that change every few weeks.
    We use a layered strategy — structural selectors first:

    Cards   : div[data-id]  (most stable)  |  div._1AtVbE div.tUxRFH  |  div.cPHDOP
    Title   : div.KzDlHZ  |  div._4rR01T  |  div.syl9yP  |  a.wjcEIp
              Fallback: first a[href*='/p/'] with meaningful text
    Price   : div.Nx9bqj  |  div._30jeq3  |  div[class*='price'] > div:first-child
    Link    : a[href*='/p/']  (product links always contain /p/)
    Rating  : div.XQDdHH  |  div._3LWZlK
    """
    results = []
    try:
        url = f"https://www.flipkart.com/search?q={_url_quote(query)}&otracker=search&marketplace=FLIPKART"
        r = _get(url, referer="https://www.flipkart.com/")

        if r.status_code in (403, 503) or "robot" in r.text[:500].lower():
            logger.warning("Flipkart: bot-check (status %s)", r.status_code)
            return [{"site": "Flipkart", "error": "Bot-check triggered — try again later.",
                     **SITE_META["Flipkart"], "price_numeric": 999_999}]

        from bs4 import BeautifulSoup
        soup = BeautifulSoup(r.text, "lxml")

        cards = soup.select("div[data-id]")
        if not cards:
            cards = (
                soup.select("div._1AtVbE div.tUxRFH")
                or soup.select("div._75nlfW")
                or soup.select("div.cPHDOP")
            )

        for card in cards[:7]:
            name_el = (
                card.select_one("div.KzDlHZ")
                or card.select_one("div._4rR01T")
                or card.select_one("div.syl9yP")
                or card.select_one("a.wjcEIp")
                or card.select_one("div.s1Q9rs")
                or next(
                    (a for a in card.select("a[href*='/p/']")
                     if len(a.get_text(strip=True)) > 8),
                    None,
                )
            )
            price_el = (
                card.select_one("div.Nx9bqj")
                or card.select_one("div._30jeq3")
                or card.select_one("div[class*='price'] > div:first-child")
            )
            link_el = (
                card.select_one("a[href*='/p/']")
                or card.select_one("a._1fQZEK")
                or card.select_one("a.s1Q9rs")
            )
            rating_el = (
                card.select_one("div.XQDdHH")
                or card.select_one("div._3LWZlK")
                or card.select_one("div[class*='rating'] > div:first-child")
            )

            if not name_el:
                continue

            href     = link_el.get("href", "") if link_el else ""
            full_url = f"https://www.flipkart.com{href}" if href.startswith("/") else href

            results.append(_make_item(
                "Flipkart",
                name_el.get_text(strip=True),
                price_el.get_text() if price_el else "",
                full_url,
                rating_el.get_text(strip=True) if rating_el else "",
            ))

        if not results:
            logger.debug("Flipkart: no cards parsed (page len=%d)", len(r.text))

    except Exception as e:
        logger.exception("Flipkart scrape error")
        results.append({"site": "Flipkart", "error": str(e),
                        **SITE_META["Flipkart"], "price_numeric": 999_999})
    return results


# =============================================================================
# Croma scraper
# =============================================================================

def _search_croma(query: str) -> list:
    results = []
    try:
        url = f"https://www.croma.com/searchB?q={_url_quote(query)}%3Arelevance&langCode=en"
        r = _get(url, referer="https://www.croma.com/")
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(r.text, "lxml")
        for card in soup.select("li.product-item, div.product-item")[:5]:
            name_el  = card.select_one("h3.product-title a") or card.select_one("a.product-title")
            price_el = card.select_one("span.amount") or card.select_one("span.pdpPrice")
            if not name_el:
                continue
            href     = name_el.get("href", "")
            full_url = f"https://www.croma.com{href}" if href.startswith("/") else href
            results.append(_make_item("Croma", name_el.get_text(strip=True),
                                      price_el.get_text() if price_el else "", full_url))
    except Exception as e:
        logger.exception("Croma scrape error")
        results.append({"site": "Croma", "error": str(e),
                        **SITE_META["Croma"], "price_numeric": 999_999})
    return results


# =============================================================================
# Myntra scraper
# FIX: JSONDecodeError "Expecting value: line 1 column 1"
#
# Root cause: Myntra's gateway returns an empty body or HTML redirect when
# mandatory headers (Origin, x-location-context, x-meta-app) are missing.
# r.json() then raises JSONDecodeError on the empty / HTML string.
#
# Fix: add mandatory headers, check Content-Type and body before parsing.
# =============================================================================

def _search_myntra(query: str) -> list:
    results = []
    try:
        api_url = (
            f"https://www.myntra.com/gateway/v2/product/search"
            f"?query={_url_quote(query)}&rows=5&start=0&o=0&plaEnabled=false"
        )

        extra = {
            "Referer":            "https://www.myntra.com/",
            "Origin":             "https://www.myntra.com",
            "x-location-context": "pincode=400001;source=IP",
            "x-meta-app":         '{"pageType":"search"}',
            "Accept":             "application/json, text/plain, */*",
            "Sec-Fetch-Site":     "same-origin",
            "Sec-Fetch-Mode":     "cors",
            "Sec-Fetch-Dest":     "empty",
        }

        r = _get(api_url, extra_headers=extra)

        content_type = r.headers.get("Content-Type", "")
        body = (r.text or "").strip()

        if not body:
            logger.warning("Myntra: empty response body (status %s)", r.status_code)
            return []

        if "application/json" not in content_type and not body.startswith("{"):
            logger.warning("Myntra: non-JSON response (CT: %s, preview: %.80s)",
                           content_type, body)
            return []

        import json as _json
        data = _json.loads(body)

        for p in data.get("searchData", {}).get("results", {}).get("products", [])[:5]:
            name  = f"{p.get('brand', '')} {p.get('productName', '')}".strip()
            price = (
                p.get("price", {}).get("discounted")
                or p.get("price", {}).get("mrp")
                or 0
            )
            slug = p.get("landingPageUrl", f"/{p.get('id', '')}")
            results.append(_make_item(
                "Myntra", name, f"₹{price}",
                f"https://www.myntra.com{slug}" if slug.startswith("/") else slug,
                str(p.get("rating", "")),
            ))

    except Exception as e:
        logger.exception("Myntra scrape error")
        results.append({"site": "Myntra", "error": str(e),
                        **SITE_META["Myntra"], "price_numeric": 999_999})
    return results


# =============================================================================
# Reliance Digital scraper
# =============================================================================

def _search_reliance(query: str) -> list:
    """
    Scrape Reliance Digital search results.
    URL: https://www.reliancedigital.in/search?q=<query>
    Cards: li.pl__item  |  div.pl__item
    Title: p.pl__title  |  span.pl__title
    Price: span.pdp__offerPrice  |  span.pl__price
    Link:  a.pl__container
    """
    results = []
    try:
        url = f"https://www.reliancedigital.in/search?q={_url_quote(query)}"
        r = _get(url, referer="https://www.reliancedigital.in/")
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(r.text, "lxml")

        cards = soup.select("li.pl__item, div.pl__item")
        if not cards:
            cards = soup.select("div[class*='product-item'], div[class*='productItem']")

        for card in cards[:5]:
            name_el = (
                card.select_one("p.pl__title")
                or card.select_one("span.pl__title")
                or card.select_one("p[class*='title']")
            )
            price_el = (
                card.select_one("span.pdp__offerPrice")
                or card.select_one("span.pl__price")
                or card.select_one("span[class*='price']")
            )
            link_el = card.select_one("a.pl__container") or card.select_one("a[href]")

            if not name_el:
                continue

            href = link_el.get("href", "") if link_el else ""
            full_url = f"https://www.reliancedigital.in{href}" if href.startswith("/") else href or url

            results.append(_make_item(
                "Reliance Digital",
                name_el.get_text(strip=True),
                price_el.get_text() if price_el else "",
                full_url,
            ))

        if not results:
            logger.debug("Reliance Digital: no cards parsed (page len=%d)", len(r.text))

    except Exception as e:
        logger.exception("Reliance Digital scrape error")
        results.append({"site": "Reliance Digital", "error": str(e),
                        **SITE_META["Reliance Digital"], "price_numeric": 999_999})
    return results


# =============================================================================
# Snapdeal scraper  (rarely blocks — simple HTML, no JS rendering required)
# =============================================================================

def _search_snapdeal(query: str) -> list:
    """
    Scrape Snapdeal search results.
    URL: https://www.snapdeal.com/search?keyword=<query>&sort=rlvncy
    Cards: li.product-tuple-listing  |  div.product-tuple-listing
    Title: p.product-title
    Price: span.lfloat.product-price
    Link:  a.dp-widget-link
    """
    results = []
    try:
        url = f"https://www.snapdeal.com/search?keyword={_url_quote(query)}&sort=rlvncy"
        r = _get(url, referer="https://www.snapdeal.com/")
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(r.text, "lxml")

        cards = soup.select("li.product-tuple-listing, div.product-tuple-listing")
        if not cards:
            cards = soup.select("div[class*='product-tuple']")

        for card in cards[:5]:
            name_el = (
                card.select_one("p.product-title")
                or card.select_one("p[class*='product-title']")
            )
            price_el = (
                card.select_one("span.lfloat.product-price")
                or card.select_one("span[class*='product-price']")
            )
            link_el = (
                card.select_one("a.dp-widget-link")
                or card.select_one("a[href*='/product/']")
                or card.select_one("a[href]")
            )

            if not name_el:
                continue

            href = link_el.get("href", "") if link_el else ""
            full_url = href if href.startswith("http") else (
                f"https://www.snapdeal.com{href}" if href.startswith("/") else url
            )

            results.append(_make_item(
                "Snapdeal",
                name_el.get_text(strip=True),
                price_el.get_text() if price_el else "",
                full_url,
            ))

        if not results:
            logger.debug("Snapdeal: no cards parsed (page len=%d)", len(r.text))

    except Exception as e:
        logger.exception("Snapdeal scrape error")
        results.append({"site": "Snapdeal", "error": str(e),
                        **SITE_META["Snapdeal"], "price_numeric": 999_999})
    return results


# =============================================================================
# Shopclues scraper  (minimal bot protection — plain HTML)
# =============================================================================

def _search_shopclues(query: str) -> list:
    """
    Scrape Shopclues search results.
    URL: https://www.shopclues.com/search?q=<query>
    Cards: li.column.col3  |  div.search_blocks
    Title: h2[itemprop='name']  |  p.prd_name
    Price: span.p_price  |  span[itemprop='price']
    Link:  a (wrapping card)
    """
    results = []
    try:
        url = f"https://www.shopclues.com/search?q={_url_quote(query)}"
        r = _get(url, referer="https://www.shopclues.com/")
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(r.text, "lxml")

        cards = soup.select("li.column.col3, div.search_blocks, div.prd_box")
        if not cards:
            cards = soup.select("div[class*='prd_'], li[class*='column']")

        for card in cards[:5]:
            name_el = (
                card.select_one("h2[itemprop='name']")
                or card.select_one("p.prd_name")
                or card.select_one("h2")
            )
            price_el = (
                card.select_one("span.p_price")
                or card.select_one("span[itemprop='price']")
                or card.select_one("span[class*='price']")
            )
            link_el = card.select_one("a[href]")

            if not name_el:
                continue

            href = link_el.get("href", "") if link_el else ""
            full_url = href if href.startswith("http") else (
                f"https://www.shopclues.com{href}" if href.startswith("/") else url
            )

            results.append(_make_item(
                "Shopclues",
                name_el.get_text(strip=True),
                price_el.get_text() if price_el else "",
                full_url,
            ))

        if not results:
            logger.debug("Shopclues: no cards parsed (page len=%d)", len(r.text))

    except Exception as e:
        logger.exception("Shopclues scrape error")
        results.append({"site": "Shopclues", "error": str(e),
                        **SITE_META["Shopclues"], "price_numeric": 999_999})
    return results


def _site_search_url(site: str, query: str) -> str:
    """Return a direct search URL for the platform."""
    from urllib.parse import quote_plus
    q = quote_plus(query)
    s = site.lower()
    if "amazon" in s:       return f"https://www.amazon.in/s?k={q}"
    if "flipkart" in s:     return f"https://www.flipkart.com/search?q={q}"
    if "croma" in s:        return f"https://www.croma.com/searchB?q={q}%3Arelevance&text={q}"
    if "myntra" in s:       return f"https://www.myntra.com/{q}"
    if "reliance" in s:     return f"https://www.reliancedigital.in/search?q={q}"
    if "snapdeal" in s:     return f"https://www.snapdeal.com/search?keyword={q}"
    if "shopclues" in s:    return f"https://www.shopclues.com/search?q={q}"
    return f"https://www.google.com/search?q={q}"


# =============================================================================
# compare_prices — public entry point
# =============================================================================

def compare_prices(query: str, sort_by: str = "price") -> dict:
    """
    Scrape all supported sites for `query` and return a unified result dict.
    Sites that fail scraping still appear in results via a profile-based
    fallback entry so the UI always shows all platforms.

    Returns: { "query": str, "results": list, "cheapest": dict|None, "errors": list }
    """
    if not (query or "").strip():
        return {"query": query, "results": [], "cheapest": None, "errors": ["Empty query"]}

    all_results, errors = [], []

    scrapers = [
        _search_amazon,
        _search_flipkart,
        _search_croma,
        _search_myntra,
        _search_reliance,
        _search_snapdeal,
        _search_shopclues,
    ]

    for scraper in scrapers:
        time.sleep(random.uniform(0.3, 0.7))
        try:
            items = scraper(query)
        except Exception as e:
            errors.append(f"{scraper.__name__}: {e}")
            continue
        for item in items:
            if "error" in item:
                errors.append(f"{item['site']}: {item['error']}")
            else:
                all_results.append(item)

    # ── Guarantee every known site appears (fallback synthetic entry) ──────────
    scraped_sites = {r["site"].lower() for r in all_results}
    for site_name, meta in SITE_META.items():
        already = any(site_name.lower() in s or s in site_name.lower() for s in scraped_sites)
        if not already:
            all_results.append({
                "site":          site_name,
                "site_logo":     meta["logo"],
                "site_color":    meta["color"],
                "name":          f"Search '{query}' on {site_name}",
                "price":         "N/A",
                "price_numeric": 999_999,
                "url":           _site_search_url(site_name, query),
                "rating":        "",
                "fallback":      True,
            })

    # Inject search URLs on all items
    for r in all_results:
        r.setdefault("site_search_url", _site_search_url(r["site"], query))
        r.setdefault("fallback", False)

    if sort_by == "site":
        all_results.sort(key=lambda x: x["site"])
    elif sort_by == "rating":
        def _rk(x):
            m = re.search(r"[\d.]+", x.get("rating", ""))
            return -float(m.group()) if m else 0
        all_results.sort(key=_rk)
    else:
        all_results.sort(key=lambda x: x["price_numeric"])

    valid    = [r for r in all_results if r["price_numeric"] < 999_999]
    cheapest = valid[0] if valid else None
    return {"query": query, "results": all_results, "cheapest": cheapest, "errors": errors}


# =============================================================================
# Image preprocessing (OCR path)
# =============================================================================

def _preprocess_image(img):
    from PIL import ImageEnhance, ImageOps
    variants = []
    base = img.convert("RGB")

    w, h = base.size
    if w < 1000:
        scale = 2000 / w
        base = base.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    elif w > 3000:
        base = base.resize((3000, int(h * 3000 / w)), Image.LANCZOS)

    gray          = base.convert("L")
    gray_contrast = ImageEnhance.Contrast(gray).enhance(2.5)
    gray_sharp    = ImageEnhance.Sharpness(gray_contrast).enhance(2.0)
    variants.append(gray_sharp)

    threshold = 140
    bw        = gray.point([0 if i < threshold else 255 for i in range(256)], "1")
    variants.append(bw)

    inv          = ImageOps.invert(gray)
    inv_contrast = ImageEnhance.Contrast(inv).enhance(2.0)
    variants.append(inv_contrast)

    colour_sharp = ImageEnhance.Sharpness(ImageEnhance.Contrast(base).enhance(1.8)).enhance(2.0)
    variants.append(colour_sharp)

    return variants


# =============================================================================
# Main public API
# =============================================================================

def extract_product_info(image_path: str) -> dict:
    """
    Identify the product in an image.

    Priority:
      1. Gemini Vision  (if GEMINI_API_KEY env var is set)
      2. pytesseract OCR fallback

    Returns dict with keys:
      product_name, brand, model, detected_price,
      search_query, confidence, raw_text, all_lines, error, _source
    """
    result = {
        "product_name":   "",
        "brand":          "",
        "model":          "",
        "detected_price": "",
        "search_query":   "",
        "confidence":     "low",
        "raw_text":       "",
        "all_lines":      [],
        "error":          None,
        "_source":        "none",
    }

    if not image_path or not os.path.exists(image_path):
        result["error"] = "Image file not found."
        return result

    # 1. Gemini Vision
    if GEMINI_AVAILABLE:
        gemini_result = _gemini_identify(image_path)
        if gemini_result and gemini_result.get("product_name"):
            result.update(gemini_result)
            return result
        logger.info("Gemini returned no product; falling back to OCR.")

    # 2. OCR fallback
    result["_source"] = "ocr"

    if not PYTESSERACT_AVAILABLE:
        result["error"] = "pytesseract not installed. Run: pip install pytesseract pillow"
        return result

    PSM_MODES = ["--oem 3 --psm 3", "--oem 3 --psm 6", "--oem 3 --psm 11", "--oem 3 --psm 4"]

    try:
        img = Image.open(image_path)
    except Exception as e:
        result["error"] = f"Could not open image: {e}"
        return result

    try:
        variants = _preprocess_image(img)
    except Exception:
        variants = [img]

    best_lines = []
    last_error = None

    for variant in variants:
        for psm in PSM_MODES:
            try:
                raw   = pytesseract.image_to_string(variant, config=psm, timeout=30)
                lines = [l.strip() for l in raw.splitlines() if l.strip() and len(l.strip()) > 1]
                if len(lines) > len(best_lines):
                    best_lines = lines
                    if len(best_lines) >= 15:
                        break
            except Exception as e:
                last_error = str(e)
        if len(best_lines) >= 15:
            break

    if not best_lines:
        err_detail = f" (last error: {last_error})" if last_error else ""
        result["error"] = f"No text detected in image{err_detail}. Try a higher-resolution image."
        return result

    result["raw_text"]  = " | ".join(best_lines)
    result["all_lines"] = best_lines

    brand        = _extract_brand(best_lines)
    model        = _extract_model(best_lines)
    price        = _extract_price(best_lines)
    product_name = _infer_product_name(best_lines, brand)

    result.update({
        "brand":          brand,
        "model":          model,
        "detected_price": price,
        "product_name":   product_name,
        "search_query":   _build_search_query(product_name, brand, model),
    })

    filled = sum(bool(x) for x in [brand, model, price, product_name])
    result["confidence"] = "high" if filled >= 3 else "medium" if filled >= 2 else "low"
    return result


# kept for backward compat with content route
def analyse_screenshot(image_path):
    return {
        "has_countdown": False, "has_prechecked": False,
        "has_hidden_cancel": False, "visual_hierarchy_score": 70.0, "vision_notes": "",
    }


def capture_screenshot(url, run_id):
    return None
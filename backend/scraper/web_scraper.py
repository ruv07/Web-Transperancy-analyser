"""
Web content fetcher — downloads a URL and extracts clean text.
"""
import re
import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-IN,en;q=0.9",
}


def fetch_page(url: str, timeout: int = 15) -> dict:
    """
    Fetch a URL and return:
    {
        'url': str,
        'title': str,
        'raw_text': str,
        'cleaned_text': str,
        'word_count': int,
        'error': str | None,
    }
    """
    result = {"url": url, "title": "", "raw_text": "", "cleaned_text": "", "word_count": 0, "error": None}
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout, allow_redirects=True)
        r.raise_for_status()
    except requests.exceptions.Timeout:
        result["error"] = "Request timed out"
        return result
    except requests.exceptions.ConnectionError:
        result["error"] = "Could not connect to URL"
        return result
    except requests.exceptions.HTTPError as e:
        result["error"] = f"HTTP {r.status_code}"
        return result
    except Exception as e:
        result["error"] = str(e)
        return result

    soup = BeautifulSoup(r.text, "lxml")

    # Title
    title_tag = soup.find("title")
    result["title"] = title_tag.get_text(strip=True)[:200] if title_tag else ""

    # Remove noise tags
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript",
                     "iframe", "svg", "img", "button", "input", "select"]):
        tag.decompose()

    raw_text = soup.get_text(separator=" ", strip=True)
    # Clean whitespace
    cleaned = re.sub(r'\s+', ' ', raw_text).strip()
    # Remove very short tokens (noise)
    cleaned = re.sub(r'\b\w{1}\b', '', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()

    result["raw_text"]    = raw_text[:50_000]
    result["cleaned_text"] = cleaned[:50_000]
    result["word_count"]  = len(cleaned.split())
    return result

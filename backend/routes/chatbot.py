"""
Chatbot Blueprint — /chatbot/
Provides an AI-powered chat interface backed by:
  • ANN neural network (local) for URL analysis + manipulation scoring
  • Real page text fetching for better ANN accuracy
"""
import re
import logging
import traceback
import urllib.request
import urllib.error
from html.parser import HTMLParser

from flask import Blueprint, request, jsonify
from flask_login import login_required

log = logging.getLogger(__name__)

chatbot_bp = Blueprint("chatbot", __name__)

# ── Intent detection ─────────────────────────────────────────────────────────

URL_RE = re.compile(
    r'https?://[^\s<>"\)\]\}]+|(?:www\.)[^\s<>"\)\]\}]+|'
    r'(?:amazon|flipkart|myntra|croma|nykaa|meesho|snapdeal|ajio|tatacliq|reliancedigital)'
    r'\.[a-z]{2,}(?:/[^\s<>"\)\]\}]*)?|'
    r'[a-zA-Z0-9][a-zA-Z0-9\-]*(?:\.[a-zA-Z0-9][a-zA-Z0-9\-]*)+\.[a-z]{2,}'
    r'(?:/[^\s<>"\)\]\}]*)?'
)

PRICE_QUERY_RE = re.compile(
    r'\b(price|cost|cheap|expensive|buy|purchase|deal|offer|discount|₹|inr|rs\.?)\b', re.I
)

MANIPULATION_QUERY_RE = re.compile(
    r'\b(manipulat|dark\s*pattern|trick|scam|fake|urgent|transparent|trustworth|honest|legit|safe)\b',
    re.I
)


def _normalise_url(url: str) -> str:
    """Ensure URL has a scheme."""
    url = url.strip().rstrip('.,!?)"]\'')
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    return url


def _detect_intent(text: str):
    """Return ('url_analysis', url) | ('price_query', url) | ('general', None)"""
    urls = URL_RE.findall(text)
    url  = _normalise_url(urls[0]) if urls else None

    if url and (PRICE_QUERY_RE.search(text) or MANIPULATION_QUERY_RE.search(text)):
        return "url_full_analysis", url
    elif url:
        return "url_analysis", url
    elif PRICE_QUERY_RE.search(text):
        return "price_query", None
    elif MANIPULATION_QUERY_RE.search(text):
        return "manipulation_query", None
    else:
        return "general", None


# ── Simple HTML text extractor ────────────────────────────────────────────────

class _TextExtractor(HTMLParser):
    SKIP = {'script', 'style', 'head', 'meta', 'noscript'}
    def __init__(self):
        super().__init__()
        self._skip = False
        self._parts = []
    def handle_starttag(self, tag, attrs):
        if tag.lower() in self.SKIP:
            self._skip = True
    def handle_endtag(self, tag):
        if tag.lower() in self.SKIP:
            self._skip = False
    def handle_data(self, data):
        if not self._skip:
            t = data.strip()
            if t:
                self._parts.append(t)
    def get_text(self):
        return ' '.join(self._parts)


def _fetch_page_text(url: str, max_chars: int = 3000) -> str:
    """Fetch page HTML and extract visible text (best-effort, non-fatal)."""
    try:
        req = urllib.request.Request(
            url,
            headers={
                'User-Agent': (
                    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                    'AppleWebKit/537.36 (KHTML, like Gecko) '
                    'Chrome/124.0.0.0 Safari/537.36'
                ),
                'Accept': 'text/html,application/xhtml+xml,*/*;q=0.8',
                'Accept-Language': 'en-IN,en;q=0.9',
            }
        )
        with urllib.request.urlopen(req, timeout=6) as resp:
            raw = resp.read(80_000).decode('utf-8', errors='ignore')
        parser = _TextExtractor()
        parser.feed(raw)
        return parser.get_text()[:max_chars]
    except Exception as e:
        log.debug("Page fetch failed for %s: %s", url, e)
        return ""


# ── Response builders ─────────────────────────────────────────────────────────

def _analyse_url(url: str, user_text: str) -> dict:
    """Run ANN + optional live page fetch on a URL and return structured chat response."""
    from backend.models.ann_model import analyse_url_with_ann

    # Try to fetch real page content for better feature extraction
    page_text = _fetch_page_text(url)
    if not page_text:
        # Fall back to whatever the user typed as context
        page_text = user_text

    result = analyse_url_with_ann(url, page_text, "")

    ms   = result["manipulation_score"]
    ts   = result["transparency_score"]
    risk = result["risk_label"]
    conf = result["confidence"]

    if risk == "High":
        verdict_emoji = "🔴"
        verdict_text  = "HIGH MANIPULATION RISK"
        summary = (f"Strong manipulation signals detected with {conf.lower()} confidence. "
                   f"This page uses urgency tactics, deceptive pricing, or trust-eroding patterns. "
                   f"We strongly recommend verifying prices independently.")
    elif risk == "Medium":
        verdict_emoji = "🟡"
        verdict_text  = "MODERATE RISK"
        summary = (f"Some manipulation signals found. Proceed with caution — "
                   f"compare prices on other platforms before purchasing.")
    else:
        verdict_emoji = "🟢"
        verdict_text  = "LOW RISK / TRANSPARENT"
        summary = (f"This URL appears relatively transparent. "
                   f"Minimal dark-pattern signals detected.")

    fetched_note = " (live page scanned)" if page_text and page_text != user_text else " (URL-only analysis)"

    top_features = "\n".join(
        f"  • {k}: {round(v * 100, 1)}% influence"
        for k, v in list(result["feature_importance"].items())[:3]
    )

    pa = result["price_analysis"]
    best = result.get("best_site") or {}
    graph = result.get("graph_data") or {}
    site_count = len(graph.get("site_comparison") or [])
    flags = (result.get("rule_signals") or {}).get("flags") or []
    pattern_names = []
    for flag in flags:
        name = flag.get("pattern_type")
        if name and name not in pattern_names:
            pattern_names.append(name)

    best_line = ""
    if best.get("site_name"):
        best_line = (
            f"\n**Best Site:** **{best['site_name']}** "
            f"(Manipulation {best.get('manipulation_score', '—')}/100 · "
            f"Transparency {best.get('transparency_score', '—')}/100)\n"
        )

    graph_line = ""
    if site_count:
        graph_line = f"\n**All Platform Manipulation Scores:** {site_count} site bars are shown below.\n"

    pattern_line = (
        "\n**Dark Patterns Found:** " + ", ".join(pattern_names) + "\n"
        if pattern_names else
        "\n**Dark Patterns Found:** None from rule scan\n"
    )

    message = (
        f"{verdict_emoji} **{verdict_text}**\n\n"
        f"**URL:** `{result.get('analysed_url', url)[:80]}{'…' if len(result.get('analysed_url', url)) > 80 else ''}`{fetched_note}\n\n"
        f"**ANN Scores:**\n"
        f"  • Manipulation Score: **{ms}/100**\n"
        f"  • Transparency Score: **{ts}/100**\n"
        f"  • Risk Level: **{risk}** (Confidence: {conf})\n"
        f"{best_line}"
        f"{graph_line}"
        f"{pattern_line}\n"
        f"**Price Analysis:**\n"
        f"  • Detected Price: {pa['detected_price']}\n"
        f"  • Price Inflation Risk: {pa['price_inflated_risk']}\n"
        f"  • Price Mentions Found: {pa['price_mentions_in_text']}\n\n"
        f"**Top ANN Feature Signals:**\n{top_features}\n\n"
        f"**Summary:** {summary}\n\n"
        f"*Model: 4-layer ANN · 18 features · Pure NumPy*"
    )

    return {
        "type": "url_analysis",
        "message": message,
        "data": result,
        "url": url,
    }


def _price_query() -> dict:
    return {
        "type": "price_query",
        "message": (
            "📊 **Price Analysis Help**\n\n"
            "To analyse pricing manipulation on a URL, send me the link and I'll:\n"
            "  • Run our **ANN model** to score manipulation probability\n"
            "  • Scan the live page for inflated 'original' prices & fake discounts\n"
            "  • Detect hidden cost patterns\n"
            "  • Check price transparency signals\n\n"
            "**Example:** `analyse https://flipkart.com/product`\n"
            "**Or just paste:** `amazon.in/dp/B09XXXXX`"
        ),
        "data": None,
    }


def _manipulation_query() -> dict:
    return {
        "type": "info",
        "message": (
            "🧠 **How Our ANN Detects Manipulation**\n\n"
            "Our **Artificial Neural Network** uses 18 engineered features:\n\n"
            "**URL Features:**\n"
            "  • Domain trust score, risky TLDs (.xyz, .tk, .click)\n"
            "  • Dark keyword density in URL path\n"
            "  • Discount/price patterns in URL\n"
            "  • URL entropy, subdomain count\n\n"
            "**Content Features (live page scan):**\n"
            "  • Urgency language (countdown timers, 'only X left')\n"
            "  • Dark pattern keyword density\n"
            "  • Fake discount frequency\n"
            "  • Price mention count\n\n"
            "**Architecture:** 4-layer ANN\n"
            "  Input(18) → Dense(64,ReLU) → Dense(32,ReLU) → Dense(16,ReLU) → Sigmoid\n\n"
            "Send me any URL to analyse it instantly!"
        ),
        "data": None,
    }


def _general_response(text: str) -> dict:
    text_lower = text.lower()

    if any(w in text_lower for w in ["hello", "hi", "hey", "start", "help"]):
        msg = (
            "👋 **Welcome to WTA Chatbot!**\n\n"
            "I'm powered by a custom **ANN (Artificial Neural Network)** "
            "trained to detect web manipulation and dark patterns.\n\n"
            "**What I can do:**\n"
            "  🔍 Analyse any URL for manipulation score\n"
            "  💰 Assess price transparency and inflation\n"
            "  🧠 Explain how dark patterns work\n"
            "  📊 Show ANN feature analysis\n\n"
            "**Try:** Paste any product URL like `amazon.in/dp/B09XXX`"
        )
    elif any(w in text_lower for w in ["what", "how", "explain", "tell", "about"]):
        msg = (
            "🤖 **About This Chatbot**\n\n"
            "I use a **custom ANN** (no external ML libraries — pure NumPy) "
            "trained on manipulation pattern data from:\n"
            "  • WTA dark-pattern database (MANIPULATION_DATABASE)\n"
            "  • Kaggle `krishuppal/dark-patterns` dataset triggers\n"
            "  • Platform manipulation profiles (Amazon, Flipkart, Myntra…)\n\n"
            "**Capabilities:**\n"
            "  • URL manipulation scoring (0-100)\n"
            "  • Live page scanning for dark patterns\n"
            "  • Price inflation detection\n"
            "  • Feature importance breakdown\n"
            "  • Risk classification: High / Medium / Low"
        )
    elif any(w in text_lower for w in ["score", "accuracy", "train", "model", "neural", "ann"]):
        msg = (
            "🔬 **ANN Model Details**\n\n"
            "**Architecture:**\n"
            "  Input(18) → Dense(64, ReLU) → Dropout(0.3)\n"
            "  → Dense(32, ReLU) → Dropout(0.2)\n"
            "  → Dense(16, ReLU) → Dense(1, Sigmoid)\n\n"
            "**Training:**\n"
            "  • 200 labelled samples (balanced: manipulative + transparent)\n"
            "  • Optimiser: SGD + Momentum (lr=0.01, β=0.9, L2 regularisation)\n"
            "  • Loss: Binary Cross-Entropy\n"
            "  • Epochs: 300, Mini-batch size: 16\n\n"
            "**18 Features:** URL structure, domain trust, keyword density, "
            "urgency signals, discount patterns, price signals, TLD risk, URL entropy"
        )
    else:
        msg = (
            "💬 I can help you analyse web pages for manipulation and dark patterns.\n\n"
            "**Quick commands:**\n"
            "  • Paste any URL → instant ANN analysis\n"
            "  • `how does it work` → model explanation\n"
            "  • `price analysis` → price manipulation info\n"
            "  • `dark patterns` → what the ANN detects\n\n"
            "Example: `analyse amazon.in/dp/B09XXXXX`"
        )

    return {"type": "general", "message": msg, "data": None}


# ── Route ─────────────────────────────────────────────────────────────────────

@chatbot_bp.route("/ping")
@login_required
def ping():
    """GET /chatbot/ping — verifies ANN loads correctly. Returns 200 JSON."""
    try:
        from backend.models.ann_model import _get_model, analyse_url_with_ann
        _get_model()
        test = analyse_url_with_ann("https://flipkart.com", "", "")
        return jsonify({
            "status": "ok",
            "ann_ready": True,
            "test_score": test["manipulation_score"],
        })
    except Exception as exc:
        log.error("ANN ping failed: %s\n%s", exc, traceback.format_exc())
        return jsonify({"status": "error", "detail": str(exc)}), 500


@chatbot_bp.route("/chat", methods=["POST"])
@login_required
def chat():
    """
    POST /chatbot/chat
    Body: { "message": "..." }
    Returns: { "reply": "...", "type": "...", "data": {...} }
    """
    try:
        body = request.get_json(force=True, silent=True) or {}
        user_text = (body.get("message") or "").strip()

        if not user_text:
            return jsonify({"reply": "Please enter a message.", "type": "error", "data": None}), 400

        intent, url = _detect_intent(user_text)

        if intent in ("url_analysis", "url_full_analysis"):
            result = _analyse_url(url, user_text)
        elif intent == "price_query":
            result = _price_query()
        elif intent == "manipulation_query":
            result = _manipulation_query()
        else:
            result = _general_response(user_text)

        return jsonify({
            "reply": result["message"],
            "type":  result["type"],
            "data":  result.get("data"),
        })

    except Exception as exc:
        log.error("Chatbot /chat error: %s\n%s", exc, traceback.format_exc())
        from flask import current_app
        detail = str(exc) if current_app.debug else "Internal error."
        return jsonify({
            "reply": f"⚠️ Server error: {detail}",
            "type":  "error",
            "data":  None,
        }), 500

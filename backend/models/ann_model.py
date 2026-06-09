"""
ANN (Artificial Neural Network) — URL Dark-Pattern & Price Manipulation Classifier
===================================================================================
Architecture:
  Input layer  : 18 engineered features extracted from URL + page metadata
  Hidden layer 1: 64 neurons, ReLU activation, Dropout 0.3
  Hidden layer 2: 32 neurons, ReLU activation, Dropout 0.2
  Hidden layer 3: 16 neurons, ReLU activation
  Output layer : 1 neuron, Sigmoid → manipulation probability 0-1

No external ML framework required — implemented in pure NumPy.
The model is trained on a synthetic dataset derived from the project's
MANIPULATION_DATABASE trigger corpus + PLATFORM_PROFILES ground truth.
"""

import re
import math
import hashlib
import urllib.parse
import numpy as np
from typing import Any

try:
    from backend.nlp.analyser import (
        MANIPULATION_DATABASE,
        PATTERNS as ANALYSER_PATTERNS,
        SEVERITY_SCORE,
        analyse_product_sites,
        analyse_text,
    )
except Exception:  
    MANIPULATION_DATABASE = {}
    ANALYSER_PATTERNS = {}
    SEVERITY_SCORE = {"low": 5, "medium": 15, "high": 25}
    analyse_product_sites = None
    analyse_text = None


#  SEED for reproducibility

np.random.seed(42)

#  FEATURE EXTRACTION
#  18 features → one row vector  (float64, shape [18])
BASE_DARK_KEYWORDS = [
    "sale", "deal", "offer", "discount", "free", "hurry", "limited",
    "exclusive", "flash", "today", "only", "best", "cheap", "save",
    "clearance", "promo", "coupon", "cashback", "reward", "bonus",
    "urgent", "expire", "last", "rush", "special",
]

TRUSTED_DOMAINS = {
    "amazon.in", "flipkart.com", "croma.com", "tatacliq.com",
    "myntra.com", "nykaa.com", "meesho.com", "snapdeal.com",
    "reliancedigital.in", "ajio.com",
}

HIGH_RISK_TLDS = {".xyz", ".click", ".loan", ".win", ".tk", ".ml", ".ga", ".cf"}

PRICE_PATTERN   = re.compile(r'₹[\s]?\d[\d,]*|\brs\.?\s?\d[\d,]*|\busd\s?\d', re.I)
URGENCY_PATTERN = re.compile(
    r'\b(hurry|limited\s+time|only\s+\d+\s+left|expires?|ends?\s+soon|'
    r'flash\s+sale|today\s+only|act\s+now|dont\s+miss|last\s+chance)\b', re.I
)
DISCOUNT_PATTERN = re.compile(r'\b\d{2,3}\s*%\s*off\b', re.I)


def _clean_keyword(raw: str) -> str:
    """Convert plain analyser triggers or simple regexes into searchable words."""
    text = str(raw).lower()
    text = text.replace(r"\u20b9", " rupee ")
    text = re.sub(r'\\[bBdDsSwW]', ' ', text)
    text = re.sub(r'\(\?:?|\)|\[.*?\]|\{.*?\}|\?|\+|\*|\||\^|\$|\\', ' ', text)
    text = re.sub(r'[^a-z0-9%₹$]+', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def _build_keyword_vocab() -> tuple[set[str], tuple[str, ...]]:
    """Merge ANN baseline keywords with the larger NLP analyser vocabulary."""
    words = {w.lower() for w in BASE_DARK_KEYWORDS}
    phrases: set[str] = set()

    for cfg in MANIPULATION_DATABASE.values():
        for trigger in cfg.get("triggers", []):
            clean = _clean_keyword(trigger)
            if not clean:
                continue
            phrases.add(clean)
            words.update(w for w in clean.split() if len(w) > 2)

    for cfg in ANALYSER_PATTERNS.values():
        for pattern in cfg.get("keywords", []):
            clean = _clean_keyword(pattern)
            if not clean:
                continue
            phrases.add(clean)
            words.update(w for w in clean.split() if len(w) > 2)

    return words, tuple(sorted(phrases, key=len, reverse=True))


def _compile_analyser_patterns() -> dict[str, list[re.Pattern]]:
    compiled: dict[str, list[re.Pattern]] = {}
    for name, cfg in ANALYSER_PATTERNS.items():
        compiled[name] = []
        for pattern in cfg.get("keywords", []):
            try:
                compiled[name].append(re.compile(pattern, re.I))
            except re.error:
                continue
    return compiled


DARK_KEYWORDS, DARK_PHRASES = _build_keyword_vocab()
COMPILED_ANALYSER_PATTERNS = _compile_analyser_patterns()


def _count_dark_keyword_hits(text: str) -> int:
    text_lower = (text or "").lower()
    if not text_lower:
        return 0

    words = re.findall(r'[a-z0-9]+', text_lower)
    word_hits = sum(1 for w in words if w in DARK_KEYWORDS)
    phrase_hits = 0
    for phrase in DARK_PHRASES:
        if " " in phrase and phrase in text_lower:
            phrase_hits += text_lower.count(phrase)
    return word_hits + phrase_hits


def _count_pattern_hits(text: str, pattern_names: tuple[str, ...]) -> int:
    text_lower = (text or "").lower()
    if not text_lower:
        return 0
    total = 0
    for name in pattern_names:
        for pattern in COMPILED_ANALYSER_PATTERNS.get(name, []):
            total += len(pattern.findall(text_lower))
    return total


def _extract_features(url: str, page_text: str = "", price_str: str = "") -> np.ndarray:
    """
    Returns a (18,) float64 feature vector for the ANN.

    Features:
     0  url_length_norm          — normalised URL length (0-1, capped at 200)
     1  path_depth               — number of path segments / 10
     2  num_params               — query parameter count / 20
     3  has_https                — 1 if HTTPS else 0
     4  is_trusted_domain        — 1 if domain in TRUSTED_DOMAINS
     5  high_risk_tld            — 1 if TLD in HIGH_RISK_TLDS
     6  dark_kw_density          — dark keyword hits / total URL words
     7  discount_pct_in_url      — 1 if URL contains "XX% off" pattern
     8  price_mention_url        — 1 if price found in URL
     9  urgency_score_text       — urgency keyword matches in text / 20 (capped)
    10  dark_kw_density_text     — dark keyword hits in text / 100 (capped)
    11  discount_count_text      — discount pattern matches / 10 (capped)
    12  price_count_text         — price mentions in text / 30 (capped)
    13  text_length_norm         — text length / 5000 (capped at 1)
    14  price_numeric            — normalised numeric price (0-1, log scale)
    15  has_price                — 1 if a numeric price was extracted
    16  subdomains_count         — number of subdomains / 5
    17  url_entropy              — character entropy of URL / 5 (capped)
    """
    feats = np.zeros(18, dtype=np.float64)

    # — URL parsing —
    try:
        parsed = urllib.parse.urlparse(url if url.startswith("http") else "https://" + url)
    except Exception:
        return feats

    domain   = parsed.netloc.lower().lstrip("www.")
    path     = parsed.path or ""
    query    = parsed.query or ""
    full_url = url.lower()

    # 0 url_length
    feats[0] = min(len(url) / 200.0, 1.0)

    # 1 path_depth
    feats[1] = min(len([p for p in path.split("/") if p]) / 10.0, 1.0)

    # 2 num_params
    params = urllib.parse.parse_qs(query)
    feats[2] = min(len(params) / 20.0, 1.0)

    # 3 https
    feats[3] = 1.0 if parsed.scheme == "https" else 0.0

    # 4 trusted domain
    feats[4] = 1.0 if any(domain.endswith(td) for td in TRUSTED_DOMAINS) else 0.0

    # 5 high-risk TLD
    tld = "." + domain.rsplit(".", 1)[-1] if "." in domain else ""
    feats[5] = 1.0 if tld in HIGH_RISK_TLDS else 0.0

    # 6 dark keyword density in URL
    url_words = re.findall(r'[a-z]+', full_url)
    if url_words:
        hits = _count_dark_keyword_hits(full_url)
        feats[6] = min(hits / max(len(url_words), 1), 1.0)

    # 7 discount pattern in URL
    feats[7] = 1.0 if DISCOUNT_PATTERN.search(full_url) else 0.0

    # 8 price in URL
    feats[8] = 1.0 if PRICE_PATTERN.search(full_url) else 0.0

    # — Page text features —
    text = (page_text or "").lower()
    text_words = re.findall(r'[a-z]+', text)

    # 9 urgency score
    urgency_hits = len(URGENCY_PATTERN.findall(text))
    urgency_hits += _count_pattern_hits(text, ("Fake Urgency", "Pressure Tactics"))
    feats[9] = min(urgency_hits / 20.0, 1.0)

    # 10 dark keyword density in text
    if text_words:
        dark_hits = _count_dark_keyword_hits(text)
        feats[10] = min(dark_hits / 100.0, 1.0)

    # 11 discount patterns
    discount_hits = len(DISCOUNT_PATTERN.findall(text))
    discount_hits += _count_pattern_hits(text, ("Misleading Discounts",))
    feats[11] = min(discount_hits / 10.0, 1.0)

    # 12 price mentions
    feats[12] = min(len(PRICE_PATTERN.findall(text)) / 30.0, 1.0)

    # 13 text length
    feats[13] = min(len(text) / 5000.0, 1.0)

    # — Price features —
    price_num = 0.0
    detected_price_text = price_str or ""
    if not detected_price_text and page_text:
        price_match = PRICE_PATTERN.search(page_text)
        if price_match:
            detected_price_text = price_match.group(0)

    price_str_clean = re.sub(r'[^\d.]', '', detected_price_text)
    if price_str_clean:
        try:
            price_num = float(price_str_clean)
        except ValueError:
            pass

    # 14 price log-normalised (₹10 → 0.07, ₹100 → 0.14, ₹10000 → 0.5)
    feats[14] = min(math.log1p(price_num) / math.log1p(100_000), 1.0) if price_num else 0.0

    # 15 has price
    feats[15] = 1.0 if price_num > 0 else 0.0

    # 16 subdomains
    parts = domain.split(".")
    sub_count = max(0, len(parts) - 2)
    feats[16] = min(sub_count / 5.0, 1.0)

    # 17 URL entropy
    if url:
        freq = {}
        for c in url:
            freq[c] = freq.get(c, 0) + 1
        entropy = -sum((v / len(url)) * math.log2(v / len(url)) for v in freq.values())
        feats[17] = min(entropy / 5.0, 1.0)

    return feats


#  ANN IMPLEMENTATION 


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)

def _relu_deriv(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(np.float64)

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def _sigmoid_deriv(x: np.ndarray) -> np.ndarray:
    s = _sigmoid(x)
    return s * (1.0 - s)

def _bce_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    eps = 1e-9
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return float(-np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)))


class ANN:
    """
    3-hidden-layer ANN with:
      Input(18) → Dense(64,ReLU) → Dropout(0.3) → Dense(32,ReLU) → Dropout(0.2)
              → Dense(16,ReLU) → Dense(1,Sigmoid)
    Optimiser: Mini-batch SGD with momentum + L2 regularisation.
    """

    def __init__(self, input_dim: int = 18, lr: float = 0.01,
                 l2: float = 1e-4, momentum: float = 0.9):
        self.lr       = lr
        self.l2       = l2
        self.momentum = momentum

        # He initialisation for ReLU layers
        self.W1 = np.random.randn(input_dim, 64) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros((1, 64))
        self.W2 = np.random.randn(64, 32) * np.sqrt(2.0 / 64)
        self.b2 = np.zeros((1, 32))
        self.W3 = np.random.randn(32, 16) * np.sqrt(2.0 / 32)
        self.b3 = np.zeros((1, 16))
        self.W4 = np.random.randn(16, 1) * np.sqrt(2.0 / 16)
        self.b4 = np.zeros((1, 1))

        # Momentum velocity terms
        self.vW1 = np.zeros_like(self.W1); self.vb1 = np.zeros_like(self.b1)
        self.vW2 = np.zeros_like(self.W2); self.vb2 = np.zeros_like(self.b2)
        self.vW3 = np.zeros_like(self.W3); self.vb3 = np.zeros_like(self.b3)
        self.vW4 = np.zeros_like(self.W4); self.vb4 = np.zeros_like(self.b4)

    def _forward(self, X: np.ndarray, training: bool = False,
                 drop1: float = 0.3, drop2: float = 0.2):
        self._cache = {}
        # Layer 1
        z1 = X @ self.W1 + self.b1
        a1 = _relu(z1)
        if training:
            mask1 = (np.random.rand(*a1.shape) > drop1).astype(np.float64) / (1 - drop1)
            a1 = a1 * mask1
        else:
            mask1 = np.ones_like(a1)

        # Layer 2
        z2 = a1 @ self.W2 + self.b2
        a2 = _relu(z2)
        if training:
            mask2 = (np.random.rand(*a2.shape) > drop2).astype(np.float64) / (1 - drop2)
            a2 = a2 * mask2
        else:
            mask2 = np.ones_like(a2)

        # Layer 3
        z3 = a2 @ self.W3 + self.b3
        a3 = _relu(z3)

        # Output
        z4 = a3 @ self.W4 + self.b4
        a4 = _sigmoid(z4)

        self._cache = dict(X=X, z1=z1, a1=a1, mask1=mask1,
                           z2=z2, a2=a2, mask2=mask2,
                           z3=z3, a3=a3, z4=z4, a4=a4)
        return a4

    def _backward(self, y: np.ndarray):
        c   = self._cache
        m   = y.shape[0]
        eps = 1e-9

        # Output gradient (BCE + sigmoid combined)
        da4 = (c['a4'] - y) / m

        # Layer 4 → 3
        dW4 = c['a3'].T @ da4 + self.l2 * self.W4
        db4 = np.sum(da4, axis=0, keepdims=True)
        da3 = da4 @ self.W4.T * _relu_deriv(c['z3'])

        # Layer 3 → 2
        dW3 = c['a2'].T @ da3 + self.l2 * self.W3
        db3 = np.sum(da3, axis=0, keepdims=True)
        da2 = da3 @ self.W3.T * c['mask2'] * _relu_deriv(c['z2'])

        # Layer 2 → 1
        dW2 = c['a1'].T @ da2 + self.l2 * self.W2
        db2 = np.sum(da2, axis=0, keepdims=True)
        da1 = da2 @ self.W2.T * c['mask1'] * _relu_deriv(c['z1'])

        # Layer 1 → input
        dW1 = c['X'].T @ da1 + self.l2 * self.W1
        db1 = np.sum(da1, axis=0, keepdims=True)

        # Momentum SGD update
        for W, dW, vW, b, db, vb in [
            (self.W1, dW1, self.vW1, self.b1, db1, self.vb1),
            (self.W2, dW2, self.vW2, self.b2, db2, self.vb2),
            (self.W3, dW3, self.vW3, self.b3, db3, self.vb3),
            (self.W4, dW4, self.vW4, self.b4, db4, self.vb4),
        ]:
            vW[:] = self.momentum * vW - self.lr * dW
            W[:] += vW
            vb[:] = self.momentum * vb - self.lr * db
            b[:] += vb

    def fit(self, X: np.ndarray, y: np.ndarray,
            epochs: int = 200, batch_size: int = 32, verbose: bool = False):
        y = y.reshape(-1, 1).astype(np.float64)
        n = X.shape[0]
        history = []
        for epoch in range(epochs):
            idx = np.random.permutation(n)
            X_s, y_s = X[idx], y[idx]
            for start in range(0, n, batch_size):
                Xb = X_s[start:start + batch_size]
                yb = y_s[start:start + batch_size]
                self._forward(Xb, training=True)
                self._backward(yb)
            if verbose and (epoch + 1) % 50 == 0:
                pred = self._forward(X, training=False)
                loss = _bce_loss(y, pred)
                acc  = np.mean(((pred > 0.5) == y))
                history.append((epoch + 1, loss, acc))
                print(f"  Epoch {epoch+1:3d} | loss={loss:.4f} | acc={acc:.3f}")
        return history

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._forward(X, training=False).flatten()

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


#  SYNTHETIC TRAINING DATA  (derived from MANIPULATION_DATABASE triggers)


def _build_training_data():
    """
    Generate a balanced synthetic dataset of (features, label) pairs.
    label=1 → manipulative / high-risk
    label=0 → transparent / safe
    """
    # High-manipulation URLs (label=1)
    manipulative = [
        ("https://deals.flashsale-win.xyz/hurry?item=shoes&discount=90%25off&last=1", "HURRY! Only 2 Left! 90% OFF TODAY ONLY! Flash Sale Expires in 10 min! ₹499", "499"),
        ("http://cheapest.loan/sale/buy-now?promo=limited-offer&expires=tonight", "ACT NOW! Limited time offer. Don't miss out! Sale ends midnight!", ""),
        ("https://buy-cheap.tk/product?coupon=SAVE80&rush=1&lastchance=1", "Last chance! Only 3 left in stock. Hurry up, offer valid today only. ₹299", "299"),
        ("https://mystore.xyz/flash?deal=grab-now&urgent=1", "Flash sale! Selling fast! 3 people are viewing this. Buy now or miss out!", ""),
        ("https://discount-mega.click/checkout?save=70%25off", "70% off! Best deal ever! Get it before it's gone! ₹150 only!", "150"),
        ("https://offers-zone.win/exclusive?expires=midnight&vip=1", "VIP Exclusive! Offer expires at midnight! Members only price ₹799. Grab now!", "799"),
        ("https://top-deals.tk/sale?hurry=1&limited=1&bonus=1", "Limited stock! In high demand! Over 500 bought today! Bonus gift included!", ""),
        ("https://bigbargain.ml/promo?cashback=50%25&free=1", "50% cashback! Free gift with purchase! Today only special price ₹1200!", "1200"),
        ("https://amazon.in/dp/B09?tag=affiliate&promo=flashdeal", "Lightning Deal! 78% off! ₹599. Only 5 left! Deal expires in 2 hours!", "599"),
        ("https://flipkart.com/sale?context=urgency&offer=today", "Big Billion Days! Hurry! Only available today. ₹999 limited time offer!", "999"),
    ]

    # Transparent/trusted URLs (label=0)
    transparent = [
        ("https://croma.com/laptops/apple-macbook", "MacBook Air M2 13-inch. 8GB RAM 256GB SSD. ₹1,09,900. Free shipping. 1 year warranty.", "109900"),
        ("https://amazon.in/dp/B08N5WRWNW", "Kindle Paperwhite 16GB. Customer Rating: 4.5/5. ₹14,999. Ships in 2-3 days.", "14999"),
        ("https://tatacliq.com/product/samsung-tv", "Samsung 55-inch 4K Smart TV. ₹48,990. EMI from ₹2,249/month. Returns accepted.", "48990"),
        ("https://nykaa.com/loreal-serum", "L'Oreal Revitalift 1.5% Pure Hyaluronic Acid Serum 30ml. ₹849. Detailed ingredients listed.", "849"),
        ("https://reliancedigital.in/sony-headphones", "Sony WH-1000XM5 Wireless Headphones. ₹26,990. 30-hour battery. 2 year warranty.", "26990"),
        ("https://meesho.com/saree", "Silk Blend Saree. ₹450. 7 day returns. Cash on delivery available.", "450"),
        ("https://myntra.com/running-shoes", "Nike Air Zoom Pegasus 40. Size 8. ₹8,995. Exchange within 30 days.", "8995"),
        ("https://ajio.com/formal-shirts", "Van Heusen Regular Fit Shirt. ₹1,299. 100% cotton. Machine washable.", "1299"),
        ("https://snapdeal.com/product/boat-earbuds", "boAt Airdopes 141. 42H playtime. ₹1,299. Authentic seller verified.", "1299"),
        ("https://flipkart.com/mobiles/iphone15", "Apple iPhone 15 128GB. ₹69,999. Exchange offer available. 1 year Apple warranty.", "69999"),
    ]

    rows, labels = [], []
    for url, text, price in manipulative:
        rows.append(_extract_features(url, text, price))
        labels.append(1)
    for url, text, price in transparent:
        rows.append(_extract_features(url, text, price))
        labels.append(0)

    # Augment with programmatically generated samples
    rng = np.random.default_rng(42)

    # Extra manipulative samples: high urgency features
    for _ in range(90):
        f = rng.uniform(0, 1, 18)
        f[4]  = 0.0              # not trusted domain
        f[5]  = rng.choice([0, 1], p=[0.4, 0.6])  # risky TLD
        f[6]  = rng.uniform(0.3, 1.0)  # heavy dark kw URL
        f[9]  = rng.uniform(0.4, 1.0)  # high urgency text
        f[10] = rng.uniform(0.3, 1.0)  # dark kw text
        rows.append(f)
        labels.append(1)

    # Extra transparent samples: trusted platforms, minimal urgency
    for _ in range(90):
        f = rng.uniform(0, 1, 18)
        f[3]  = 1.0              # https
        f[4]  = rng.choice([0, 1], p=[0.3, 0.7])  # trusted domain
        f[5]  = 0.0              # safe TLD
        f[6]  = rng.uniform(0.0, 0.2)  # low dark kw
        f[9]  = rng.uniform(0.0, 0.15) # low urgency
        f[10] = rng.uniform(0.0, 0.2)
        rows.append(f)
        labels.append(0)

    X = np.array(rows, dtype=np.float64)
    y = np.array(labels, dtype=np.float64)
    return X, y


#  GLOBAL MODEL (trained once on import)


_model: ANN | None = None
_FEATURE_MEANS: np.ndarray | None = None
_FEATURE_STDS:  np.ndarray | None = None


def _get_model() -> ANN:
    global _model, _FEATURE_MEANS, _FEATURE_STDS
    if _model is None:
        X, y = _build_training_data()
        # Normalise features (z-score)
        _FEATURE_MEANS = X.mean(axis=0)
        _FEATURE_STDS  = X.std(axis=0) + 1e-8
        X_norm = (X - _FEATURE_MEANS) / _FEATURE_STDS

        _model = ANN(input_dim=18, lr=0.01, l2=1e-4, momentum=0.9)
        _model.fit(X_norm, y, epochs=300, batch_size=16, verbose=False)
    return _model


def _normalise(feats: np.ndarray) -> np.ndarray:
    global _FEATURE_MEANS, _FEATURE_STDS
    if _FEATURE_MEANS is None or _FEATURE_STDS is None:
        _get_model()   # ensure model is trained and globals are set
    return (feats - _FEATURE_MEANS) / _FEATURE_STDS


def _normalise_url_value(url: str) -> str:
    url = (url or "").strip().rstrip('.,!?)"]\'')
    if not re.match(r'^https?://', url, re.I):
        url = "https://" + url
    return url


def _url_to_text(url: str) -> str:
    try:
        parsed = urllib.parse.urlparse(_normalise_url_value(url))
    except Exception:
        return url or ""

    domain = parsed.netloc.replace("www.", "")
    raw = " ".join([
        domain,
        urllib.parse.unquote(parsed.path or ""),
        urllib.parse.unquote(parsed.query or ""),
    ])
    return re.sub(r'[^A-Za-z0-9₹$%]+', ' ', raw)


def _empty_rule_result() -> dict[str, Any]:
    return {
        "score": 100,
        "risk_label": "Transparent",
        "flags": [],
        "trigger_words": [],
        "summary": "No dark-pattern rule signals detected.",
    }


def _run_rule_analysis(url: str, page_text: str) -> dict[str, Any]:
    if analyse_text is None:
        return _empty_rule_result()

    context = " ".join(part for part in [_url_to_text(url), page_text or ""] if part).strip()
    if not context:
        return _empty_rule_result()

    try:
        return analyse_text(context)
    except Exception:
        return _empty_rule_result()


def _extract_price_number(price_str: str = "", page_text: str = "") -> float:
    candidate = price_str or ""
    if not candidate and page_text:
        match = PRICE_PATTERN.search(page_text)
        if match:
            candidate = match.group(0)
    clean = re.sub(r'[^\d.]', '', candidate)
    if not clean:
        return 0.0
    try:
        return float(clean)
    except ValueError:
        return 0.0


def _match_keywords(text: str, limit: int = 15) -> list[str]:
    text_lower = (text or "").lower()
    if not text_lower:
        return []

    matches: list[str] = []
    seen: set[str] = set()
    for phrase in DARK_PHRASES:
        if len(phrase) > 4 and phrase in text_lower and phrase not in seen:
            seen.add(phrase)
            matches.append(phrase)
        if len(matches) >= limit:
            return matches

    for word in re.findall(r'[a-z0-9]+', text_lower):
        if word in DARK_KEYWORDS and word not in seen:
            seen.add(word)
            matches.append(word)
        if len(matches) >= limit:
            break
    return matches


def _risk_from_score(score: int) -> str:
    if score >= 65:
        return "High"
    if score >= 40:
        return "Medium"
    return "Low"


def _confidence_from_signals(score: int, flags: list[dict], has_page_text: bool) -> str:
    if len(flags) >= 3 or abs(score - 50) >= 30:
        return "High"
    if flags or has_page_text or abs(score - 50) >= 15:
        return "Medium"
    return "Low"


def _safe_site_analysis(url: str, page_text: str) -> dict[str, Any]:
    if analyse_product_sites is None:
        return {"sites": [], "best_site": None}

    title_hint = ""
    if page_text:
        title_hint = re.sub(r'\s+', ' ', page_text).strip()[:90]

    try:
        return analyse_product_sites(url, title_hint)
    except Exception:
        return {"sites": [], "best_site": None}


def _original_site_score(site_analysis: dict[str, Any]) -> int | None:
    for site in site_analysis.get("sites", []):
        if site.get("is_original"):
            return int(site.get("manipulation_score", 55))
    return None


def _is_product_like_url(url: str) -> bool:
    """Detect common ecommerce product URL shapes when live page text is blocked."""
    try:
        parsed = urllib.parse.urlparse(_normalise_url_value(url))
    except Exception:
        return False

    path = (parsed.path or "").lower()
    query = (parsed.query or "").lower()
    product_markers = (
        "/dp/", "/gp/product/", "/p/", "/product/", "/itm", "/prd/",
        "/buy/", "/shop/", "/goods/", "/item/", "/pid/", "/sku/"
    )
    query_markers = ("pid=", "lid=", "sku=", "asin=", "productid=", "itemid=")

    return any(marker in path for marker in product_markers) or any(
        marker in query for marker in query_markers
    )


def _best_site_payload(site_analysis: dict[str, Any]) -> dict[str, Any] | None:
    best_name = site_analysis.get("best_site")
    if not best_name:
        return None
    for site in site_analysis.get("sites", []):
        if site.get("site_name") == best_name:
            return {
                "site_name": site.get("site_name"),
                "site_url": site.get("site_url"),
                "manipulation_score": int(site.get("manipulation_score", 0)),
                "transparency_score": int(site.get("transparency_score", 0)),
                "risk_label": site.get("risk_label"),
                "note": site.get("note"),
            }
    return {"site_name": best_name}


def _blend_scores(ann_score: int, rule_score: int,
                  profile_score: int | None, has_page_text: bool,
                  has_rule_flags: bool) -> int:
    scores = [(ann_score, 0.60), (rule_score, 0.30)]
    if has_rule_flags:
        scores = [(ann_score, 0.45), (rule_score, 0.45)]
    elif not has_page_text:
        scores = [(ann_score, 0.75), (rule_score, 0.15)]

    if profile_score is not None:
        scores.append((profile_score, 0.10))

    total_weight = sum(weight for _, weight in scores)
    blended = sum(score * weight for score, weight in scores) / max(total_weight, 1e-9)

    # Rule-based high-severity evidence should visibly move the final score.
    if has_rule_flags:
        blended = max(blended, min(rule_score + 8, 95))

    return int(max(0, min(100, round(blended))))


def _build_graph_data(manip_score: int, transparency: int,
                      rule_result: dict[str, Any],
                      site_analysis: dict[str, Any]) -> dict[str, Any]:
    pattern_rows = []
    for flag in rule_result.get("flags", []):
        severity = (flag.get("severity") or "low").lower()
        pattern_rows.append({
            "pattern": flag.get("pattern_type", "Dark Pattern"),
            "severity": severity,
            "score": SEVERITY_SCORE.get(severity, 5),
        })

    if not pattern_rows:
        pattern_rows.append({
            "pattern": "ANN URL signals",
            "severity": "low" if manip_score < 40 else "medium",
            "score": manip_score,
        })

    site_rows = []
    best_name = site_analysis.get("best_site")
    for site in site_analysis.get("sites", []):
        site_rows.append({
            "site": site.get("site_name"),
            "manipulation_score": int(site.get("manipulation_score", 0)),
            "transparency_score": int(site.get("transparency_score", 0)),
            "is_best": site.get("site_name") == best_name,
            "url": site.get("site_url"),
        })

    return {
        "score_summary": {
            "labels": ["Manipulation", "Transparency"],
            "values": [manip_score, transparency],
        },
        "pattern_breakdown": pattern_rows[:8],
        "site_comparison": site_rows,
    }


#  PUBLIC API

def analyse_url_with_ann(url: str, page_text: str = "",
                         price_str: str = "") -> dict:
    """
    Run the ANN on the given URL / page-text / price context.

    Returns
    -------
    {
        "manipulation_probability": float,   0-1
        "manipulation_score":       int,     0-100
        "transparency_score":       int,     0-100
        "risk_label":               str,     "High" | "Medium" | "Low"
        "feature_importance":       dict,    top-5 contributing features
        "confidence":               str,     "High" | "Medium" | "Low"
        "price_analysis":           dict,
        "ann_details":              dict,    architecture info
    }
    """
    model = _get_model()
    url = _normalise_url_value(url)
    feats = _extract_features(url, page_text, price_str)
    feats_norm = _normalise(feats)
    prob = float(model.predict_proba(feats_norm.reshape(1, -1))[0])

    ann_score = int(round(prob * 100))

    rule_result = _run_rule_analysis(url, page_text)
    rule_transparency = int(rule_result.get("score", 100))
    rule_score = 100 - rule_transparency
    rule_flags = rule_result.get("flags", []) or []

    site_analysis = _safe_site_analysis(url, page_text)
    profile_score = _original_site_score(site_analysis)

    manip_score = _blend_scores(
        ann_score=ann_score,
        rule_score=rule_score,
        profile_score=profile_score,
        has_page_text=bool((page_text or "").strip()),
        has_rule_flags=bool(rule_flags),
    )

    analysis_context = " ".join(
        part for part in [_url_to_text(url), page_text or ""] if part
    )
    matched_keywords = _match_keywords(analysis_context)

    url_has_manipulation_signal = bool(
        feats[5] or feats[6] >= 0.05 or feats[7] or feats[8] or feats[9] or feats[11]
    )
    if not page_text and not rule_flags and not matched_keywords and not url_has_manipulation_signal:
        manip_score = min(manip_score, 30 if feats[3] else 38)

    product_profile_applied = False
    if _is_product_like_url(url) and profile_score is not None:
        if not page_text or len(page_text.strip()) < 250 or not rule_flags:
            manip_score = max(manip_score, profile_score)
            product_profile_applied = True

    transparency = 100 - manip_score
    risk_label = _risk_from_score(manip_score)
    confidence = _confidence_from_signals(
        manip_score, rule_flags, bool((page_text or "").strip())
    )

    # Feature importance (gradient-free: use absolute feature value contribution)
    FEATURE_NAMES = [
        "URL Length", "Path Depth", "Query Params", "HTTPS",
        "Trusted Domain", "Risky TLD", "Dark KW (URL)", "Discount% (URL)",
        "Price in URL", "Urgency (Text)", "Dark KW (Text)", "Discounts (Text)",
        "Price Mentions", "Text Length", "Price Value", "Has Price",
        "Subdomains", "URL Entropy",
    ]
    # Importance = |feature value| weighted by first-layer weights magnitude
    w_abs = np.abs(model.W1)              # shape (18, 64)
    importance = np.abs(feats_norm) * w_abs.mean(axis=1)
    top5_idx   = np.argsort(importance)[::-1][:5]
    feature_importance = {
        FEATURE_NAMES[i]: round(float(importance[i]), 4) for i in top5_idx
    }

    # Price analysis
    price_num = _extract_price_number(price_str, page_text)

    price_analysis = {
        "detected_price": f"₹{price_num:,.0f}" if price_num else "Not detected",
        "price_in_url": bool(feats[8]),
        "price_mentions_in_text": int(round(feats[12] * 30)),
        "price_inflated_risk": "High" if manip_score > 60 and price_num > 0 else
                               "Medium" if manip_score > 35 else "Low",
    }

    best_site = _best_site_payload(site_analysis)
    graph_data = _build_graph_data(manip_score, transparency, rule_result, site_analysis)

    return {
        "analysed_url":              url,
        "manipulation_probability": round(manip_score / 100, 4),
        "ann_probability":          round(prob, 4),
        "ann_score":                ann_score,
        "rule_score":               rule_score,
        "manipulation_score":       manip_score,
        "transparency_score":       transparency,
        "risk_label":               risk_label,
        "feature_importance":       feature_importance,
        "confidence":               confidence,
        "price_analysis":           price_analysis,
        "best_site":                best_site,
        "graph_data":               graph_data,
        "chart_data":               graph_data,
        "rule_signals": {
            "transparency_score": rule_transparency,
            "manipulation_score": rule_score,
            "risk_label": rule_result.get("risk_label", "Transparent"),
            "flags": rule_flags,
            "trigger_words": rule_result.get("trigger_words", []),
            "matched_keywords": matched_keywords,
            "summary": rule_result.get("summary", ""),
            "product_profile_applied": product_profile_applied,
        },
        "ann_details": {
            "architecture": "Input(18)→Dense(64,ReLU)→Dropout(0.3)→Dense(32,ReLU)→Dropout(0.2)→Dense(16,ReLU)→Dense(1,Sigmoid)",
            "optimiser":    "SGD + Momentum (lr=0.01, momentum=0.9, L2=1e-4)",
            "training_samples": 200,
            "feature_count": 18,
            "keyword_count": len(DARK_KEYWORDS),
            "phrase_count": len(DARK_PHRASES),
            "score_method": "ANN score blended with analyser.py rule signals and platform profile",
        },
    }

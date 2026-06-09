"""
OCR module — robust text extraction using Google Gemini Vision API.
Uses gemini-1.5-flash for reliable product name extraction from marketing images.
Falls back to pytesseract if Gemini is unavailable.
"""
import re
import os
import base64
import json
import logging
from io import BytesIO
from PIL import Image

log = logging.getLogger(__name__)

PRICE_PATTERNS = [
    r'₹\s*[\d,]+',
    r'Rs\.?\s*[\d,]+',
    r'INR\s*[\d,]+',
    r'\$\s*[\d,]+',
]

# ── Gemini Vision OCR ─────────────────────────────────────────────────────────

def _pil_to_base64(img: Image.Image) -> str:
    """Convert a PIL image to base64-encoded JPEG string."""
    buf = BytesIO()
    rgb = img.convert("RGB")
    rgb.save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _gemini_ocr(img: Image.Image) -> dict | None:
    """
    Send image to Gemini Vision API and extract structured product info.
    Returns parsed dict or None on failure.
    """
    try:
        import google.generativeai as genai

        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            log.warning("No GEMINI_API_KEY or GOOGLE_API_KEY found in environment.")
            return None

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.0-flash")

        buf = BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=95)
        image_bytes = buf.getvalue()

        prompt = """You are an OCR engine specialised in product marketing images.
Analyse the image carefully and extract all visible text.

Respond ONLY with a valid JSON object — no markdown, no code fences, no explanation.
Use exactly these keys:

{
  "product_name": "<full product name including Pro/Max/Ultra/Plus suffix e.g. Apple iPhone 15 Pro>",
  "brand": "<brand name e.g. Apple, Samsung, Sony>",
  "all_text_lines": ["<every line of text visible in the image>"],
  "price": "<price string if visible e.g. 134900 or null if not visible>",
  "confidence": "<high | medium | low>"
}

Rules:
- product_name must be the complete commercial name as printed on the product/packaging
- Do NOT include colour/finish words (Natural Titanium, Midnight, Starlight, Space Grey, Deep Purple, etc.) in product_name unless they are the only way to identify the model
- If you cannot identify a product name, use null
- brand should be just the brand name with correct capitalisation
- all_text_lines should list every line of text you can read, top to bottom
- price should be null if no price is shown
- confidence: high = very sure of the product name; medium = mostly sure; low = guessing"""

        image_part = {
            "mime_type": "image/jpeg",
            "data": base64.b64encode(image_bytes).decode("utf-8"),
        }

        response = model.generate_content([prompt, image_part])
        raw_text = response.text.strip()

        # Strip any accidental markdown fences
        raw_text = re.sub(r'^```(?:json)?\s*', '', raw_text)
        raw_text = re.sub(r'\s*```$', '', raw_text)

        parsed = json.loads(raw_text)
        return parsed

    except json.JSONDecodeError as e:
        log.error("Gemini returned non-JSON response: %s", e)
        return None
    except Exception as e:
        log.error("Gemini OCR failed: %s", e)
        return None


# ── pytesseract fallback ──────────────────────────────────────────────────────

def _tesseract_fallback(img: Image.Image) -> dict:
    """Fallback OCR using pytesseract."""
    try:
        import pytesseract
        from PIL import ImageEnhance

        w, h = img.size
        scale = max(1, 2400 // max(w, h))
        resized = img.resize((w * scale, h * scale), Image.LANCZOS)

        grey = resized.convert("L")
        grey = ImageEnhance.Contrast(grey).enhance(2.0)
        grey = ImageEnhance.Sharpness(grey).enhance(2.0)

        best = ""
        for cfg in ["--oem 3 --psm 6", "--oem 3 --psm 11", "--oem 3 --psm 3"]:
            try:
                result = pytesseract.image_to_string(grey, config=cfg, lang="eng").strip()
                if len(result) > len(best):
                    best = result
            except Exception:
                pass

        lines = [l.strip() for l in best.splitlines()
                 if len(re.sub(r'[^a-zA-Z0-9]', '', l.strip())) >= 2]
        all_text = " ".join(lines)

        price_in_image = None
        for pat in PRICE_PATTERNS:
            m = re.search(pat, all_text, re.IGNORECASE)
            if m:
                price_in_image = m.group(0).strip()
                break

        brand = "Unknown"
        BRAND_KEYWORDS = {
            "Apple": ["apple", "iphone", "ipad", "macbook", "airpods"],
            "Samsung": ["samsung", "galaxy"],
            "Sony": ["sony", "xperia", "playstation"],
            "OnePlus": ["oneplus"],
            "Xiaomi": ["xiaomi", "redmi", "poco"],
            "Realme": ["realme"],
            "Oppo": ["oppo"],
            "Vivo": ["vivo"],
            "Motorola": ["motorola", "moto"],
            "Asus": ["asus"],
            "Dell": ["dell"],
            "Lenovo": ["lenovo", "thinkpad"],
        }
        txt_lower = all_text.lower()
        for b, kws in BRAND_KEYWORDS.items():
            if any(kw in txt_lower for kw in kws):
                brand = b
                break

        product_name = lines[0] if lines else "Unknown Product"

        alnum_ratio = sum(c.isalnum() for c in best) / max(len(best), 1)
        score = sum(1 for c in best if c.isalnum()) / max(len(best.split()), 1)
        if score >= 10 and alnum_ratio >= 0.4:
            confidence = "high"
        elif score >= 4 or alnum_ratio >= 0.25:
            confidence = "medium"
        else:
            confidence = "low"

        return {
            "raw": best,
            "lines": lines,
            "product_name": product_name,
            "brand": brand,
            "confidence": confidence,
            "price_in_image": price_in_image,
            "_source": "tesseract_fallback",
        }
    except Exception as e:
        log.error("Tesseract fallback also failed: %s", e)
        return {
            "raw": "",
            "lines": [],
            "product_name": "Unknown Product",
            "brand": "Unknown",
            "confidence": "low",
            "price_in_image": None,
            "_source": "error",
        }


# ── Public entry point ────────────────────────────────────────────────────────

def extract_text(img: Image.Image) -> dict:
    """
    Main OCR entry point. Tries Gemini Vision first, falls back to pytesseract.

    Returns:
        {
          'raw': str,            joined text from all_text_lines
          'lines': [str],        list of visible text lines
          'product_name': str,   full product name as seen in image
          'brand': str,
          'confidence': str,     'high' | 'medium' | 'low'
          'price_in_image': str | None,
        }
    """
    gemini_result = _gemini_ocr(img)

    if gemini_result:
        lines = gemini_result.get("all_text_lines") or []
        if not isinstance(lines, list):
            lines = []

        product_name = gemini_result.get("product_name") or "Unknown Product"
        if not product_name or product_name in ("null", "None"):
            product_name = "Unknown Product"

        brand = gemini_result.get("brand") or "Unknown"
        if not brand or brand in ("null", "None"):
            brand = "Unknown"

        price_raw = gemini_result.get("price")
        price_in_image = None
        if price_raw and str(price_raw) not in ("null", "None", ""):
            price_in_image = str(price_raw)

        confidence = gemini_result.get("confidence", "medium")
        if confidence not in ("high", "medium", "low"):
            confidence = "medium"

        raw = "\n".join(lines)

        log.info("Gemini OCR succeeded: product='%s' brand='%s' confidence='%s'",
                 product_name, brand, confidence)

        return {
            "raw": raw,
            "lines": lines,
            "product_name": product_name,
            "brand": brand,
            "confidence": confidence,
            "price_in_image": price_in_image,
            "_source": "gemini",
        }

    log.warning("Falling back to pytesseract OCR")
    return _tesseract_fallback(img)

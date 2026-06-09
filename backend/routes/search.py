"""
backend/routes/search.py
Product Search — live price comparison across Amazon, Flipkart, Croma, Myntra.
 includes per-result dark-pattern / manipulation scoring (same engine as Content Analyser).
"""
import re
import logging
from datetime import datetime

from flask import Blueprint, render_template, request, redirect, url_for, flash
from flask_login import login_required, current_user

from backend.vision.ui_detector import compare_prices
from backend.nlp.analyser import analyse_text, PATTERNS, SEVERITY_SCORE
from app import get_db

log = logging.getLogger(__name__)
search_bp = Blueprint("search", __name__)

# ── Per-platform base manipulation profiles ──────────────────────────────────
# manipulation_score = 100 - transparency_score
# These are the base scores; we add extra penalty if live text triggers patterns.
PLATFORM_PROFILES = {
    "Amazon India": {
        "transparency": 68, "delivery": "1–5 days",
        "note": "Verified reviews; sponsored listings and inflated 'was' prices present.",
        "base_flags": [
            {"pattern_type": "Misleading Discounts", "severity": "medium",
             "description": "Displays inflated 'original' prices to exaggerate savings.",
             "evidence": "was ₹ / M.R.P labels"},
            {"pattern_type": "Misdirection", "severity": "low",
             "description": "Pre-selected add-ons and sponsored placement.",
             "evidence": "sponsored / recommended"},
        ],
    },
    "Flipkart": {
        "transparency": 62, "delivery": "2–6 days",
        "note": "Good deals; countdown timers and pre-ticked add-ons present.",
        "base_flags": [
            {"pattern_type": "Fake Urgency", "severity": "high",
             "description": "Creates artificial time pressure to rush purchase decisions.",
             "evidence": "hurry / limited time offer"},
            {"pattern_type": "Hidden Costs", "severity": "medium",
             "description": "Handling fee added late in checkout.",
             "evidence": "handling fee"},
        ],
    },
    "Croma": {
        "transparency": 74, "delivery": "2–7 days",
        "note": "Authorised retailer; clear transparent pricing, minimal dark patterns.",
        "base_flags": [],
    },
    "Myntra": {
        "transparency": 55, "delivery": "3–8 days",
        "note": "Fashion-focused; heavy sale countdown usage and inflated MRPs.",
        "base_flags": [
            {"pattern_type": "Fake Urgency", "severity": "medium",
             "description": "Creates artificial time pressure to rush purchase decisions.",
             "evidence": "sale ends / hurry"},
            {"pattern_type": "Misleading Discounts", "severity": "medium",
             "description": "Displays inflated 'original' prices to exaggerate savings.",
             "evidence": "MRP / was ₹"},
        ],
    },
    "Meesho": {
        "transparency": 22, "delivery": "5–10 days",
        "note": "Heavy social-proof popups, fake urgency timers, and inflated MRPs.",
        "base_flags": [
            {"pattern_type": "Fake Urgency", "severity": "high",
             "description": "Creates artificial time pressure to rush purchase decisions.",
             "evidence": "only X left / hurry"},
            {"pattern_type": "Social Proof Manipulation", "severity": "medium",
             "description": "Uses fabricated or inflated social signals to influence behaviour.",
             "evidence": "X people bought / trending"},
            {"pattern_type": "Misleading Discounts", "severity": "medium",
             "description": "Displays inflated 'original' prices to exaggerate savings.",
             "evidence": "was ₹ / X% off"},
        ],
    },
    "Reliance Digital": {
        "transparency": 65, "delivery": "2–5 days",
        "note": "Mostly transparent; occasional pre-selected warranties.",
        "base_flags": [
            {"pattern_type": "Misdirection", "severity": "low",
             "description": "Pre-selected warranty and accessories.",
             "evidence": "pre-selected / automatically added"},
        ],
    },
}

_DEFAULT_PROFILE = {
    "transparency": 55, "delivery": "3–7 days",
    "note": "No specific profile available; moderate manipulation assumed.",
    "base_flags": [],
}


def _profile_for(site: str) -> dict:
    for key, val in PLATFORM_PROFILES.items():
        if key.lower() in site.lower() or site.lower() in key.lower():
            return val
    return _DEFAULT_PROFILE


def _score_product(product: dict) -> dict:
    """
    Takes a scraped product dict and enriches it with full manipulation analysis.
    Uses:
      1. Platform base profile (known practices)
      2. Live dark-pattern scan on product title + price text via analyser.PATTERNS
    Returns enriched dict with manipulation_score, transparency_score, risk_label, flags.
    """
    profile = _profile_for(product.get("site", ""))
    base_transparency = profile["transparency"]
    base_manipulation = 100 - base_transparency

    # Run live text analysis on title + any visible text
    live_text = " ".join(filter(None, [
        product.get("name", ""),
        product.get("price", ""),
        product.get("rating", ""),
    ]))

    # Score live text using same PATTERNS as analyser.py
    live_penalty = 0
    live_flags = []
    text_lower = live_text.lower()
    for pattern_type, cfg in PATTERNS.items():
        severity = cfg["severity"]
        for kw_pat in cfg["keywords"]:
            matches = re.findall(kw_pat, text_lower)
            if matches:
                evidence = matches[0] if isinstance(matches[0], str) else matches[0][0]
                live_flags.append({
                    "pattern_type": pattern_type,
                    "severity": severity,
                    "description": _describe(pattern_type),
                    "evidence": str(evidence)[:200],
                })
                live_penalty += SEVERITY_SCORE[severity]
                break

    # Combine: base + live (cap live bonus at 20 so base profile dominates)
    live_penalty = min(live_penalty, 20)
    total_manipulation = min(base_manipulation + live_penalty, 95)
    transparency_score = 100 - total_manipulation

    # All flags = base + live (deduplicated by pattern_type)
    seen_types = set()
    all_flags = []
    for f in profile["base_flags"] + live_flags:
        if f["pattern_type"] not in seen_types:
            seen_types.add(f["pattern_type"])
            all_flags.append(f)

    if transparency_score >= 70:
        risk_label = "Transparent"
    elif transparency_score >= 50:
        risk_label = "Moderate"
    else:
        risk_label = "High Manipulation"

    site_name   = product.get("site", "")
    product_url = product.get("url", "")
    # Fallback to site search URL if no direct product URL
    direct_link = product_url if product_url and product_url.startswith("http") else ""

    return {
        **product,
        "platform":           site_name,
        "product_title":      product.get("name", ""),
        "product_url":        product_url,
        "direct_link":        direct_link,
        "price":              product.get("price_numeric", 0),
        "currency":           "INR",
        "delivery_days":      int(profile["delivery"].split("–")[0]),
        "delivery_label":     profile["delivery"],
        "transparency_score": transparency_score,
        "manipulation_score": total_manipulation,
        "risk_label":         risk_label,
        "rating":             _parse_rating(product.get("rating", "")),
        "flags":              all_flags,
        "platform_note":      profile["note"],
        "traits":             profile["note"],
    }


def _describe(pattern_type: str) -> str:
    descs = {
        "Fake Urgency":              "Creates artificial time pressure to rush purchase decisions.",
        "Social Proof Manipulation": "Uses fabricated or inflated social signals to influence behaviour.",
        "Hidden Costs":              "Conceals fees until late in the checkout process.",
        "Misleading Discounts":      "Displays inflated 'original' prices to exaggerate savings.",
        "Forced Continuity":         "Enrols users in paid subscriptions after a free trial without clear notice.",
        "Confirm Shaming":           "Uses guilt-inducing language on opt-out buttons.",
        "Roach Motel":               "Makes it easy to sign up but very difficult to cancel.",
        "Misdirection":              "Pre-selects options or highlights choices that benefit the seller.",
    }
    return descs.get(pattern_type, "Potentially manipulative design pattern detected.")


def _parse_rating(r):
    m = re.search(r"[\d.]+", str(r or ""))
    try:
        return float(m.group()) if m else 0.0
    except ValueError:
        return 0.0


def _site_search_url(site: str, query: str) -> str:
    """Return a direct search URL for a given platform and query."""
    from urllib.parse import quote_plus
    q = quote_plus(query)
    site_l = site.lower()
    if "amazon" in site_l:
        return f"https://www.amazon.in/s?k={q}"
    if "flipkart" in site_l:
        return f"https://www.flipkart.com/search?q={q}"
    if "croma" in site_l:
        return f"https://www.croma.com/searchB?q={q}%3Arelevance&text={q}"
    if "myntra" in site_l:
        return f"https://www.myntra.com/{q}"
    if "meesho" in site_l:
        return f"https://www.meesho.com/search?q={q}"
    if "reliance" in site_l:
        return f"https://www.reliancedigital.in/search?q={q}"
    return f"https://www.google.com/search?q={q}+site:{site_l}"


def _deduplicate_by_site(products: list) -> list:
    """Keep only the best (lowest manipulation) product per unique site."""
    seen = {}
    for p in products:
        site = p.get("platform") or p.get("site", "Unknown")
        if site not in seen:
            seen[site] = p
        else:
            # Keep the one with lower manipulation score (more transparent)
            if p.get("manipulation_score", 100) < seen[site].get("manipulation_score", 100):
                seen[site] = p
    return list(seen.values())


def _save_run(product_query, category):
    try:
        db  = get_db()
        cur = db.cursor()
        cur.execute("""INSERT INTO analysis_runs
                       (user_id, url, analysis_type, status,
                        product_name, product_category, created_at)
                       VALUES (%s,%s,'content','processing',%s,%s,%s)""",
                    (current_user.id, f"search://{product_query}",
                     product_query, category, datetime.now()))
        db.commit()
        return cur.lastrowid
    except Exception as e:
        log.warning("DB run insert skipped: %s", e)
        return None


def _save_results(run_id, products):
    if not run_id:
        return
    try:
        db  = get_db()
        cur = db.cursor()
        for p in products:
            cur.execute("""INSERT INTO product_results
                           (run_id, platform, product_title, product_url,
                            price, currency, delivery_days,
                            transparency_score, rating)
                           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                        (run_id,
                         p.get("platform", ""),
                         p.get("product_title", ""),
                         p.get("product_url", ""),
                         p.get("price", 0),
                         "INR",
                         p.get("delivery_days", 3),
                         p.get("transparency_score", 50),
                         p.get("rating", 0.0)))
        cur.execute("UPDATE analysis_runs SET status='done', completed_at=%s WHERE id=%s",
                    (datetime.now(), run_id))
        db.commit()
    except Exception as e:
        log.warning("DB results save skipped: %s", e)


@search_bp.route("/", methods=["GET", "POST"])
@login_required
def product_search():
    if request.method == "GET":
        run_id = request.args.get("run_id")
        run    = None
        if run_id:
            try:
                db  = get_db()
                cur = db.cursor()
                cur.execute("SELECT * FROM analysis_runs WHERE id=%s AND user_id=%s",
                            (run_id, current_user.id))
                run = cur.fetchone()
            except Exception:
                pass
        return render_template("search/search.html", run=run)

    product_query = request.form.get("product_query", "").strip()
    sort_by       = request.form.get("sort_by", "manipulation_score")
    category      = request.form.get("category", "General")

    if not product_query:
        flash("Please enter a product name to search.", "warning")
        return redirect(url_for("search.product_search"))

    # Live scrape
    scraper_sort = "price"
    price_data   = compare_prices(product_query, sort_by=scraper_sort)
    raw_results  = price_data.get("results", [])
    errors       = price_data.get("errors", [])

    # Enrich every scraped result with manipulation analysis
    enriched = [_score_product(p) for p in raw_results]

    # Deduplicate: keep only one (best) result per unique site
    enriched = _deduplicate_by_site(enriched)

    # Guarantee ALL known platforms appear — fill gaps with profile-based synthetic entries
    scraped_platforms = {p.get("platform", "").lower() for p in enriched}
    for platform_name, profile in PLATFORM_PROFILES.items():
        already_present = any(
            platform_name.lower() in sp or sp in platform_name.lower()
            for sp in scraped_platforms
        )
        if not already_present:
            base_manip  = 100 - profile["transparency"]
            base_transp = profile["transparency"]
            risk = "Transparent" if base_transp >= 70 else "Moderate" if base_transp >= 50 else "High Manipulation"
            enriched.append({
                "platform":           platform_name,
                "product_title":      f"Search '{product_query}' on {platform_name}",
                "product_url":        "",
                "direct_link":        "",
                "price":              0,
                "currency":           "INR",
                "delivery_days":      int(profile["delivery"].split("–")[0]),
                "delivery_label":     profile["delivery"],
                "transparency_score": base_transp,
                "manipulation_score": base_manip,
                "risk_label":         risk,
                "rating":             0.0,
                "flags":              profile["base_flags"],
                "platform_note":      profile["note"],
                "traits":             profile["note"],
                "scraped":            False,
            })

    # Inject direct search URLs for all platforms
    for p in enriched:
        p["site_search_url"] = _site_search_url(p.get("platform", ""), product_query)
        if not p.get("direct_link"):
            p["direct_link"] = p["site_search_url"]
        if "scraped" not in p:
            p["scraped"] = True

    # Sort
    sort_map = {
        "manipulation_score": lambda x: x["manipulation_score"],
        "transparency_score": lambda x: -x["transparency_score"],
        "rating":             lambda x: -x["rating"],
        "delivery_days":      lambda x: x["delivery_days"],
    }
    enriched.sort(key=sort_map.get(sort_by, sort_map["manipulation_score"]))

    # Best pick = highest transparency
    best = max(enriched, key=lambda x: x["transparency_score"]) if enriched else None

    run_id = _save_run(product_query, category)
    _save_results(run_id, enriched)

    return render_template(
        "search/results.html",
        run={
            "id":               run_id,
            "product_name":     product_query,
            "product_category": category,
        },
        products=enriched,
        cheapest=price_data.get("cheapest"),
        best=best,
        sort_by=sort_by,
        parse_errors=errors,
    )


@search_bp.route("/results/<int:run_id>")
@login_required
def search_results(run_id):
    run = None
    try:
        db  = get_db()
        cur = db.cursor()
        cur.execute("SELECT * FROM analysis_runs WHERE id=%s AND user_id=%s",
                    (run_id, current_user.id))
        run = cur.fetchone()
    except Exception:
        pass

    if not run:
        flash("Search not found.", "warning")
        return redirect(url_for("search.product_search"))

    sort_by  = request.args.get("sort_by", "transparency_score")
    sort_map = {
        "price":              "price ASC",
        "price_desc":         "price DESC",
        "delivery_days":      "delivery_days ASC",
        "transparency_score": "transparency_score DESC",
        "manipulation_score": "transparency_score ASC",
        "rating":             "rating DESC",
    }
    order = sort_map.get(sort_by, "transparency_score DESC")

    products = []
    try:
        db  = get_db()
        cur = db.cursor()
        cur.execute(f"SELECT * FROM product_results WHERE run_id=%s ORDER BY {order}",
                    (run_id,))
        rows = cur.fetchall() or []
        for r in rows:
            ts   = r.get("transparency_score", 50)
            manip = 100 - ts
            prof = _profile_for(r.get("platform", ""))
            products.append({
                **r,
                "site":           r.get("platform", ""),
                "name":           r.get("product_title", ""),
                "url":            r.get("product_url", ""),
                "price_numeric":  r.get("price", 0),
                "manipulation_score": manip,
                "transparency_score": ts,
                "risk_label": "Transparent" if ts >= 70 else "Moderate" if ts >= 50 else "High Manipulation",
                "flags":          prof["base_flags"],
                "platform_note":  prof["note"],
                "delivery_label": prof["delivery"],
                "delivery_days":  r.get("delivery_days", 3),
                "direct_link":    r.get("product_url", ""),
                "site_search_url": _site_search_url(r.get("platform", ""), run.get("product_name", "") if run else ""),
            })
    except Exception as e:
        log.warning("Results fetch error: %s", e)

    best = max(products, key=lambda x: x["transparency_score"]) if products else None

    return render_template(
        "search/results.html",
        run=run,
        products=products,
        cheapest=None,
        best=best,
        sort_by=sort_by,
        parse_errors=[],
    )


@search_bp.route("/api/chart/<int:run_id>")
@login_required
def chart_data(run_id):
    from flask import jsonify
    products = []
    try:
        db  = get_db()
        cur = db.cursor()
        cur.execute("""SELECT platform, price, delivery_days, transparency_score, rating
                       FROM product_results WHERE run_id=%s
                       ORDER BY transparency_score DESC""", (run_id,))
        products = cur.fetchall() or []
    except Exception:
        pass
    return jsonify({"products": list(products)})

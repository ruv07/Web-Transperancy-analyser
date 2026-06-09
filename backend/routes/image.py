"""
backend/routes/image.py
Image Analyser — Gemini Vision OCR + multi-site live price comparison.
"""
import os
import re
import uuid
import json
from datetime import datetime

from flask import Blueprint, render_template, request, flash, redirect, url_for, current_app
from flask_login import login_required, current_user

from backend.vision.ui_detector import extract_product_info, compare_prices
from backend.nlp.analyser import PATTERNS, SEVERITY_SCORE
from app import get_db

import logging
log = logging.getLogger(__name__)

image_bp = Blueprint("image", __name__)

ALLOWED_EXT = {"png", "jpg", "jpeg", "webp", "bmp", "tiff", "gif"}


def _allowed(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def _save_to_db(run_id, save_path, score, label, ocr, search_q, price_results):
    try:
        db  = get_db()
        cur = db.cursor()
        cur.execute("""UPDATE analysis_runs
                       SET status='done', transparency_score=%s, risk_label=%s, completed_at=%s
                       WHERE id=%s""",
                    (score, label, datetime.now(), run_id))
        payload = json.dumps({
            "ocr": ocr,
            "search_query": search_q,
            "price_summary": {
                "result_count": len(price_results),
            },
        }, ensure_ascii=False)
        cur.execute("""INSERT INTO image_analysis
                       (run_id, screenshot_path,
                        has_countdown, has_prechecked, has_hidden_cancel,
                        visual_hierarchy_score, vision_notes)
                       VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                    (run_id, save_path, False, False, False, score, payload))
        db.commit()
    except Exception as e:
        log.warning("DB save skipped: %s", e)


@image_bp.route("/analyse", methods=["GET"])
@login_required
def analyse_form():
    return render_template("image/analyse.html")


@image_bp.route("/analyse", methods=["POST"])
@login_required
def analyse_post():
    if "image" not in request.files and "screenshot" not in request.files:
        flash("No file uploaded.", "danger")
        return redirect(url_for("image.analyse_form"))

    file = request.files.get("image") or request.files.get("screenshot")
    if not file or not file.filename or not _allowed(file.filename):
        flash("Please upload a valid image (PNG, JPG, WEBP …).", "danger")
        return redirect(url_for("image.analyse_form"))

    upload_dir = current_app.config.get("UPLOAD_FOLDER",
                     os.path.join("backend", "vision", "screenshots"))
    os.makedirs(upload_dir, exist_ok=True)
    ext       = file.filename.rsplit(".", 1)[1].lower()
    safe_name = f"{uuid.uuid4().hex}.{ext}"
    save_path = os.path.join(upload_dir, safe_name)
    file.save(save_path)

    site_label   = (request.form.get("site_label", "").strip() or "Uploaded Image")
    manual_query = request.form.get("manual_query", "").strip()
    sort_by      = request.form.get("sort_by", "price")

    # Create analysis run
    run_id = None
    try:
        db  = get_db()
        cur = db.cursor()
        cur.execute("""INSERT INTO analysis_runs
                       (user_id, url, analysis_type, status, created_at)
                       VALUES (%s,%s,'image','processing',%s)""",
                    (current_user.id, f"upload://{site_label}", datetime.now()))
        db.commit()
        run_id = cur.lastrowid
    except Exception as e:
        log.warning("DB run insert skipped: %s", e)

    # OCR / Gemini Vision
    try:
        ocr = extract_product_info(save_path)
    except Exception as e:
        flash(f"Vision error: {e}", "danger")
        return redirect(url_for("image.analyse_form"))

    # Determine search query
    search_q = (
        manual_query
        or ocr.get("search_query")
        or ocr.get("product_name")
        or site_label
    )

    # Validate query isn't garbage
    def _is_valid(q):
        if not q or len(q.strip()) < 4:
            return False
        if not re.search(r'[A-Za-z]{3}', q):
            return False
        alnum = sum(c.isalnum() or c == " " for c in q)
        return (alnum / len(q)) >= 0.5

    if not _is_valid(search_q):
        search_q = ""

    # Live price comparison
    price_data = {"results": [], "cheapest": None, "errors": []}
    if search_q:
        try:
            price_data = compare_prices(search_q, sort_by=sort_by)
        except Exception as e:
            price_data["errors"].append(str(e))

    # Manipulation score — derived from dark-pattern scan of OCR text
    cheapest = price_data.get("cheapest")
    ocr_text = " ".join(filter(None, [
        ocr.get("product_name", ""),
        ocr.get("all_text", ""),
        ocr.get("detected_price", ""),
        " ".join(ocr.get("key_specs", []) if isinstance(ocr.get("key_specs"), list) else [str(ocr.get("key_specs", ""))]),
    ])).lower()

    manipulation_penalty = 0
    detected_flags = []
    for pattern_type, cfg in PATTERNS.items():
        severity = cfg["severity"]
        for kw_pat in cfg["keywords"]:
            matches = re.findall(kw_pat, ocr_text)
            if matches:
                evidence = matches[0] if isinstance(matches[0], str) else matches[0][0]
                detected_flags.append({
                    "pattern_type": pattern_type,
                    "severity": severity,
                    "evidence": str(evidence)[:200],
                })
                manipulation_penalty += SEVERITY_SCORE[severity]
                break

    base_manip = 25  # baseline if no patterns found
    manipulation_score = min(base_manip + manipulation_penalty, 95)
    score = round(float(manipulation_score), 1)
    label = ("High Manipulation" if manipulation_score > 65
             else "Moderate Manipulation" if manipulation_score > 40
             else "Low Manipulation")

    if run_id:
        _save_to_db(run_id, save_path, score, label, ocr, search_q, price_data["results"])

    return render_template(
        "image/result.html",
        run={"id": run_id, "url": f"upload://{site_label}",
             "manipulation_score": score, "risk_label": label},
        ocr=ocr,
        detected_flags=detected_flags,
        price_results=price_data["results"],
        cheapest=cheapest,
        sort_by=sort_by,
        parse_errors=price_data.get("errors", []),
    )


@image_bp.route("/result/<int:run_id>")
@login_required
def result(run_id):
    run = None
    try:
        db  = get_db()
        cur = db.cursor()
        cur.execute("SELECT * FROM analysis_runs WHERE id=%s AND user_id=%s",
                    (run_id, current_user.id))
        run = cur.fetchone()
    except Exception as e:
        log.debug("DB fetch skipped: %s", e)

    if not run:
        flash("Analysis not found.", "warning")
        return redirect(url_for("dashboard.home"))

    vision_row = None
    try:
        db  = get_db()
        cur = db.cursor()
        cur.execute("SELECT * FROM image_analysis WHERE run_id=%s", (run_id,))
        vision_row = cur.fetchone()
    except Exception:
        pass

    ocr_data, search_q = {}, ""
    if vision_row and vision_row.get("vision_notes"):
        try:
            stored   = json.loads(vision_row["vision_notes"])
            ocr_data = stored.get("ocr", {})
            search_q = stored.get("search_query", "")
        except (json.JSONDecodeError, TypeError):
            pass

    sort_by = request.args.get("sort", "manipulation")
    price_results, cheapest, parse_errors = [], None, []
    if search_q:
        pd            = compare_prices(search_q, sort_by=sort_by)
        price_results = pd.get("results", [])
        cheapest      = pd.get("cheapest")
        parse_errors  = pd.get("errors", [])

    # Re-compute manipulation score from stored OCR data
    ocr_text = " ".join(filter(None, [
        ocr_data.get("product_name", ""),
        ocr_data.get("all_text", ""),
        ocr_data.get("detected_price", ""),
        " ".join(ocr_data.get("key_specs", []) if isinstance(ocr_data.get("key_specs"), list) else []),
    ])).lower()

    import re as _re
    manipulation_penalty = 0
    detected_flags = []
    for pattern_type, cfg in PATTERNS.items():
        severity = cfg["severity"]
        for kw_pat in cfg["keywords"]:
            matches = _re.findall(kw_pat, ocr_text)
            if matches:
                evidence = matches[0] if isinstance(matches[0], str) else matches[0][0]
                detected_flags.append({
                    "pattern_type": pattern_type,
                    "severity": severity,
                    "evidence": str(evidence)[:200],
                })
                manipulation_penalty += SEVERITY_SCORE[severity]
                break

    base_manip = 25
    manipulation_score = min(base_manip + manipulation_penalty, 95)
    manip_label = ("High Manipulation" if manipulation_score > 65
                   else "Moderate Manipulation" if manipulation_score > 40
                   else "Low Manipulation")

    # Inject manipulation_score into run dict
    run_dict = dict(run) if run else {}
    run_dict["manipulation_score"] = manipulation_score
    run_dict["risk_label"] = manip_label

    return render_template(
        "image/result.html",
        run=run_dict,
        ocr=ocr_data,
        detected_flags=detected_flags,
        price_results=price_results,
        cheapest=cheapest,
        sort_by=sort_by,
        parse_errors=parse_errors,
    )


@image_bp.route("/history")
@login_required
def history():
    rows = []
    try:
        db  = get_db()
        cur = db.cursor()
        cur.execute("""SELECT id, url, transparency_score, risk_label, created_at
                       FROM analysis_runs
                       WHERE user_id=%s AND analysis_type='image'
                       ORDER BY created_at DESC LIMIT 50""",
                    (current_user.id,))
        rows = cur.fetchall() or []
    except Exception as e:
        log.debug("History fetch skipped: %s", e)
    return render_template("image/history.html", rows=rows)

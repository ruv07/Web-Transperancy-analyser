"""
Content Blueprint — /content/
"""
import logging
from flask import Blueprint, render_template, request, redirect, url_for, flash, current_app
from flask_login import login_required, current_user
from backend.scraper.web_scraper import fetch_page
from backend.nlp.analyser import analyse_text, analyse_product_sites
from app import get_db

log = logging.getLogger(__name__)
content_bp = Blueprint("content", __name__)


def _save_run(user_id, url, page, analysis):
    db  = get_db()
    cur = db.cursor()
    cur.execute("""
        INSERT INTO analysis_runs
          (user_id, url, analysis_type, status, transparency_score,
           risk_label, raw_text, cleaned_text, created_at, completed_at)
        VALUES (%s,%s,'content','done',%s,%s,%s,%s,NOW(),NOW())
    """, (
        user_id, url[:2000],
        analysis["score"], analysis["risk_label"],
        (page.get("raw_text") or "")[:10000],
        (page.get("cleaned_text") or "")[:10000],
    ))
    db.commit()
    run_id = cur.lastrowid

    for f in analysis["flags"]:
        cur.execute("""
            INSERT INTO dark_pattern_flags
              (run_id, pattern_type, severity, description, evidence)
            VALUES (%s,%s,%s,%s,%s)
        """, (run_id, f["pattern_type"], f["severity"],
              f["description"], f.get("evidence", "")))

    for e in analysis["entities"]:
        cur.execute(
            "INSERT INTO named_entities (run_id, entity_text, entity_type) VALUES (%s,%s,%s)",
            (run_id, e["text"], e["type"])
        )
    db.commit()
    return run_id


@content_bp.route("/analyse", methods=["GET"])
@login_required
def analyse_form():
    return render_template("content/analyse.html")


@content_bp.route("/analyse", methods=["POST"])
@login_required
def analyse_post():
    url  = request.form.get("url", "").strip()
    mode = request.form.get("mode", "single")

    if not url:
        flash("Please enter a URL.", "danger")
        return redirect(url_for("content.analyse_form"))

    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    # ── Product-link mode ──────────────────────────────────────────────────
    if mode == "product":
        page = fetch_page(url)
        page_title = page.get("title", "") if not page.get("error") else ""
        site_results = analyse_product_sites(url, page_title)
        return render_template(
            "content/product_result.html",
            url=url,
            page=page,
            site_results=site_results,
        )

    # ── Single-page mode ───────────────────────────────────────────────────
    page = fetch_page(url)
    if page["error"]:
        flash(f"Could not fetch URL: {page['error']}", "danger")
        return redirect(url_for("content.analyse_form"))

    analysis = analyse_text(page["cleaned_text"])
    run_id   = None
    try:
        run_id = _save_run(current_user.id, url, page, analysis)
    except Exception as e:
        log.warning("DB save skipped: %s", e)

    return render_template("content/result.html",
        url=url, page=page, analysis=analysis, run_id=run_id)


@content_bp.route("/result/<int:run_id>")
@login_required
def result(run_id):
    try:
        db  = get_db()
        cur = db.cursor()
        cur.execute(
            "SELECT * FROM analysis_runs WHERE id=%s AND user_id=%s",
            (run_id, current_user.id)
        )
        run = cur.fetchone()
        if not run:
            flash("Analysis not found.", "danger")
            return redirect(url_for("content.history"))
        cur.execute("SELECT * FROM dark_pattern_flags WHERE run_id=%s", (run_id,))
        flags    = cur.fetchall() or []
        cur.execute("SELECT * FROM named_entities WHERE run_id=%s LIMIT 30", (run_id,))
        entities = cur.fetchall() or []
        return render_template("content/result.html",
            url=run["url"],
            page={"title": "", "word_count": 0, "error": None},
            analysis={
                "score": run["transparency_score"] or 50,
                "risk_label": run["risk_label"] or "Unknown",
                "flags": flags, "trigger_words": [],
                "entities": entities, "summary": "",
            },
            run_id=run_id,
        )
    except Exception as e:
        flash(str(e), "danger")
        return redirect(url_for("content.history"))


@content_bp.route("/history")
@login_required
def history():
    rows = []
    try:
        db  = get_db()
        cur = db.cursor()
        cur.execute(
            """SELECT id, url, risk_label, transparency_score, created_at
               FROM analysis_runs WHERE user_id=%s AND analysis_type='content'
               ORDER BY created_at DESC LIMIT 50""",
            (current_user.id,)
        )
        rows = cur.fetchall() or []
    except Exception as e:
        log.warning("History fetch error: %s", e)
    return render_template("content/history.html", rows=rows)

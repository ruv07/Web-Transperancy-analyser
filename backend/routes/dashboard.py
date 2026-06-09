"""
Dashboard Blueprint — /dashboard/
"""
from flask import Blueprint, render_template, current_app
from flask_login import login_required, current_user
from app import get_db

dashboard_bp = Blueprint("dashboard", __name__)


def _stats(user_id: int) -> dict:
    db  = get_db()
    cur = db.cursor()

    cur.execute("SELECT COUNT(*) AS cnt FROM analysis_runs WHERE user_id=%s", (user_id,))
    total_content = (cur.fetchone() or {}).get("cnt", 0)

    cur.execute(
        "SELECT COUNT(*) AS cnt FROM analysis_runs WHERE user_id=%s AND analysis_type='image'",
        (user_id,)
    )
    total_images = (cur.fetchone() or {}).get("cnt", 0)

    cur.execute(
        "SELECT AVG(transparency_score) AS avg FROM analysis_runs "
        "WHERE user_id=%s AND transparency_score IS NOT NULL",
        (user_id,)
    )
    avg_score = (cur.fetchone() or {}).get("avg") or 0

    cur.execute(
        "SELECT COUNT(*) AS cnt FROM analysis_runs "
        "WHERE user_id=%s AND risk_label='High Manipulation'",
        (user_id,)
    )
    high_risk = (cur.fetchone() or {}).get("cnt", 0)

    cur.execute(
        """SELECT id, url, analysis_type, risk_label, transparency_score, created_at
           FROM analysis_runs WHERE user_id=%s
           ORDER BY created_at DESC LIMIT 8""",
        (user_id,)
    )
    recent = cur.fetchall() or []

    return {
        "total_content": total_content,
        "total_images":  total_images,
        "avg_score":     round(float(avg_score), 1),
        "high_risk":     high_risk,
        "recent":        recent,
    }


@dashboard_bp.route("/")
@login_required
def home():
    stats = {"total_content": 0, "total_images": 0, "avg_score": 0, "high_risk": 0, "recent": []}
    try:
        stats = _stats(current_user.id)
    except Exception as e:
        current_app.logger.warning("Dashboard stats error: %s", e)
    return render_template("dashboard/home.html", stats=stats)

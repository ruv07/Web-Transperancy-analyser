"""
Auth Blueprint — login / register / logout
"""
from flask import Blueprint, render_template, request, redirect, url_for, flash, current_app
from flask_login import login_user, logout_user, login_required, current_user, UserMixin
from app import bcrypt, login_manager, get_db

auth_bp = Blueprint("auth", __name__)


# ── User model ───────────────────────────────────────────────────────────────

class User(UserMixin):
    def __init__(self, row: dict):
        self.id       = row["id"]
        self.name     = row["name"]
        self.username = row["username"]
        self._pw_hash = row["password_hash"]

    def check_password(self, pw: str) -> bool:
        return bcrypt.check_password_hash(self._pw_hash, pw)


@login_manager.user_loader
def load_user(user_id):
    try:
        db  = get_db()
        cur = db.cursor()
        cur.execute("SELECT * FROM users WHERE id=%s", (user_id,))
        row = cur.fetchone()
        return User(row) if row else None
    except Exception:
        return None


# ── Routes ───────────────────────────────────────────────────────────────────

@auth_bp.route("/")
def index():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.home"))
    return redirect(url_for("auth.login"))


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.home"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        try:
            db  = get_db()
            cur = db.cursor()
            cur.execute("SELECT * FROM users WHERE username=%s", (username,))
            row = cur.fetchone()
            user = User(row) if row else None
        except Exception as e:
            flash("Database error: " + str(e), "danger")
            return render_template("auth/login.html")

        if user and user.check_password(password):
            login_user(user)
            try:
                cur.execute("UPDATE users SET last_login=NOW() WHERE id=%s", (user.id,))
                db.commit()
            except Exception:
                pass
            flash("Welcome back, " + user.name + "!", "success")
            return redirect(request.args.get("next") or url_for("dashboard.home"))
        else:
            flash("Invalid username or password.", "danger")

    return render_template("auth/login.html")


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.home"))

    if request.method == "POST":
        name     = request.form.get("name", "").strip()
        username = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "")
        confirm  = request.form.get("confirm", "")

        if not name or not username or not password:
            flash("All fields are required.", "danger")
        elif len(password) < 6:
            flash("Password must be at least 6 characters.", "danger")
        elif password != confirm:
            flash("Passwords do not match.", "danger")
        else:
            pw_hash = bcrypt.generate_password_hash(password).decode("utf-8")
            try:
                db  = get_db()
                cur = db.cursor()
                cur.execute(
                    "INSERT INTO users (name, username, password_hash) VALUES (%s,%s,%s)",
                    (name, username, pw_hash)
                )
                db.commit()
                flash("Account created! Please log in.", "success")
                return redirect(url_for("auth.login"))
            except Exception as e:
                if "Duplicate entry" in str(e):
                    flash("Username already taken.", "danger")
                else:
                    flash("Registration failed: " + str(e), "danger")

    return render_template("auth/register.html")


@auth_bp.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("auth.login"))

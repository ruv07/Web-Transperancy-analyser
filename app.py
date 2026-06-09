"""
WebTransparency Analyser — Flask Application Entry Point
Flask 3.x compatible — uses PyMySQL directly (no flask-mysqldb).
"""
import os
import pymysql
import pymysql.cursors
from flask import Flask, g
from flask_bcrypt import Bcrypt
from flask_login import LoginManager

bcrypt        = Bcrypt()
login_manager = LoginManager()


def get_db():
    """Return a per-request PyMySQL connection (stored in Flask g)."""
    from flask import current_app, g
    if "db" not in g:
        g.db = pymysql.connect(
            host=current_app.config["MYSQL_HOST"],
            user=current_app.config["MYSQL_USER"],
            password=current_app.config["MYSQL_PASS"],
            database=current_app.config["MYSQL_DB"],
            cursorclass=pymysql.cursors.DictCursor,
            autocommit=False,
            charset="utf8mb4",
            connect_timeout=10,
        )
    return g.db


def create_app():
    app = Flask(__name__,
                template_folder="frontend/templates",
                static_folder="frontend/static")

    # ── Config ────────────────────────────────────────────────
    app.config["SECRET_KEY"]  = os.environ.get("SECRET_KEY",     "wta-secret-2024")
    app.config["MYSQL_HOST"]  = os.environ.get("MYSQL_HOST",     "localhost")
    app.config["MYSQL_USER"]  = os.environ.get("MYSQL_USER",     "root")
    app.config["MYSQL_PASS"]  = os.environ.get("MYSQL_PASSWORD", "newpassword")
    app.config["MYSQL_DB"]    = os.environ.get("MYSQL_DB",       "ProjectWebAnalyzerdb")

    # Uploads folder
    app.config["UPLOAD_FOLDER"] = os.path.join(
        app.root_path, "frontend", "static", "uploads"
    )
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    # ── Extensions ────────────────────────────────────────────
    bcrypt.init_app(app)
    login_manager.init_app(app)
    login_manager.login_view = "auth.login"

    # ── Teardown: close DB connection after each request ───────
    @app.teardown_appcontext
    def close_db(exc=None):
        db = g.pop("db", None)
        if db is not None:
            db.close()

    # ── Jinja globals ──────────────────────────────────────────
    app.jinja_env.globals["enumerate"] = enumerate
    app.jinja_env.globals["zip"]       = zip
    app.jinja_env.globals["len"]       = len
    # Also register as filters so templates can use {{ list | enumerate }}
    app.jinja_env.filters["enumerate"] = enumerate
    app.jinja_env.filters["zip"]       = zip

    # ── Blueprints ────────────────────────────────────────────
    from backend.routes.auth      import auth_bp
    from backend.routes.content   import content_bp
    from backend.routes.image     import image_bp
    from backend.routes.search    import search_bp
    from backend.routes.dashboard import dashboard_bp
    from backend.routes.chatbot   import chatbot_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(content_bp,   url_prefix="/content")
    app.register_blueprint(image_bp,     url_prefix="/image")
    app.register_blueprint(search_bp,    url_prefix="/search")
    app.register_blueprint(dashboard_bp, url_prefix="/dashboard")
    app.register_blueprint(chatbot_bp,   url_prefix="/chatbot")

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(debug=True, port=5000)

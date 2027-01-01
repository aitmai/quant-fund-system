"""
Flask app factory for the quant-fund-system GUI (DESIGN.md §11).

Deployed to Render per DESIGN.md's Phase 0 plan — see render.yaml at the
repo root. Locally: `python app.py` (repo root entrypoint) after
`.env` has DATABASE_URL set, same as every other script in this repo.
"""

from flask import Flask, g

from src.gui.i18n import display_value, select_locale, translate


def create_app():
    app = Flask(__name__)
    app.config["SECRET_KEY"] = "quant-fund-gui-dev-key"  # fine for an internal, single-user tool

    @app.before_request
    def set_interface_locale():
        g.locale = select_locale()

    @app.context_processor
    def interface_translations():
        return {"_": translate, "locale": g.locale}

    app.add_template_filter(display_value, "ui")

    @app.after_request
    def vary_interface_language(response):
        if response.mimetype == "text/html":
            response.vary.add("Accept-Language")
            response.vary.add("Cookie")
        return response

    from src.gui.routes import gui_bp
    app.register_blueprint(gui_bp)

    return app

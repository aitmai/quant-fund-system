"""Request boundaries for the local dashboard and single-operator HTTPS deployments."""

import os
import secrets

from flask import Response, abort, request, session
from werkzeug.security import check_password_hash


def configure_protection(app):
    key = os.environ.get("QUANT_SECRET_KEY")
    password_hash = os.environ.get("QUANT_OPERATOR_HASH")
    shared = bool(os.environ.get("RENDER") or password_hash or os.environ.get("QUANT_SHARED"))
    if shared and (not password_hash or not key or len(key) < 32):
        raise RuntimeError(
            "Shared dashboard requires QUANT_OPERATOR_HASH and a strong QUANT_SECRET_KEY."
        )
    app.config.update(
        SECRET_KEY=key if shared else secrets.token_bytes(32),
        SESSION_COOKIE_NAME="quant_session",
        SESSION_COOKIE_SECURE=shared,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        MAX_CONTENT_LENGTH=1024 * 1024,
    )

    @app.template_global()
    def csrf_token():
        if "csrf" not in session:
            session["csrf"] = secrets.token_urlsafe(32)
        return session["csrf"]

    @app.before_request
    def authorize():
        if shared:
            if not request.is_secure:
                abort(403, "HTTPS required.")
            auth = request.authorization
            if (
                not auth
                or auth.type != "basic"
                or auth.username != "operator"
                or not auth.password
                or not check_password_hash(password_hash, auth.password)
            ):
                return Response(
                    "Sign in required.", 401, {"WWW-Authenticate": 'Basic realm="Quant Fund"'}
                )
        elif (
            request.remote_addr not in {"127.0.0.1", "::1"}
            or request.host.split(":", 1)[0] not in {"localhost", "127.0.0.1"}
            or request.headers.get("X-Forwarded-For")
        ):
            abort(403, "Local dashboard only.")
        if request.method == "POST":
            if app.config.get("DEMO"):
                abort(405)
            expected = session.get("csrf")
            supplied = request.form.get("csrf_token", "")
            if (
                not expected
                or not supplied.isascii()
                or not secrets.compare_digest(expected, supplied)
            ):
                abort(400, "Refresh the page and submit the form again.")

    @app.after_request
    def response_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
            "form-action 'self'; object-src 'none'; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com"
        )
        if response.mimetype == "text/html":
            response.headers["Cache-Control"] = "no-store"
        return response

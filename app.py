"""Vercel looks for `app` in app.py. Import failures must still export a WSGI app,
otherwise Vercel shows FUNCTION_INVOCATION_FAILED instead of the traceback.
"""
import os
import traceback

os.environ.setdefault("NLTK_DATA", "/tmp/nltk_data")

try:
    from ChatbotWebsite import create_app, db

    app = create_app()
    try:
        with app.app_context():
            db.create_all()
    except Exception:
        pass
except Exception:
    from flask import Flask

    app = Flask(__name__)
    _boot_error = traceback.format_exc()

    @app.route("/", defaults={"path": ""})
    @app.route("/<path:path>")
    def _startup_failed(path):
        return (
            "<h1>Startup error</h1><pre style='white-space:pre-wrap'>"
            + _boot_error
            + "</pre>",
            500,
        )

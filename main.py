import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from ChatbotWebsite import create_app, db

    app = create_app()
    try:
        with app.app_context():
            db.create_all()
    except Exception:
        pass
except Exception:
    _err = traceback.format_exc()

    def app(environ, start_response):
        body = ("Startup error\n\n" + _err).encode("utf-8")
        start_response(
            "500 Internal Server Error",
            [
                ("Content-Type", "text/plain; charset=utf-8"),
                ("Content-Length", str(len(body))),
            ],
        )
        return [body]

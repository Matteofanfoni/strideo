"""The strideo.org website: a small Flask app.

The analysis lives in ``src/`` and ``app/pipeline_runner.py`` and is reached
only through ``engine.py``, so either side can change without the other.
``README.md`` beside this file says which file to edit for what.

Run it with ``python -m website`` from the repo root.
"""

from __future__ import annotations

from flask import Flask, Response, render_template, request

from website import analyse, contact, content, engine, figures, visits
from website.pages import pages


def create_app() -> Flask:
    """Build the site.

    Returns:
        A Flask app with every page registered.
    """
    app = Flask(__name__)
    app.jinja_env.trim_blocks = app.jinja_env.lstrip_blocks = True
    app.register_blueprint(pages)
    app.register_blueprint(analyse.bp)
    app.register_blueprint(contact.bp)
    visits.keep_the_hour()

    @app.context_processor
    def _shared() -> dict[str, object]:
        """What every template can use without its page asking for it."""
        campaign = request.args.get("src")
        return {
            "site": content,
            "figures": figures,
            "clarity_id": engine.clarity_id(),
            "campaign": engine.clean_campaign(campaign) if campaign else "",
        }

    @app.errorhandler(404)
    def _not_found(_error: Exception) -> tuple[str, int]:
        return render_template("not_found.html"), 404

    @app.after_request
    def _headers(response: Response) -> Response:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault(
            "Referrer-Policy", "strict-origin-when-cross-origin"
        )
        return response

    return app

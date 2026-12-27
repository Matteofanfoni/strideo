"""How a server runs the site: ``gunicorn website.wsgi:app``.

Always one process with several threads, because the visits are in its memory.
"""

from __future__ import annotations

from website import create_app, engine

app = create_app()
engine.get_ready()

"""The site's addresses. Each function names the template that is its page."""

from __future__ import annotations

from pathlib import Path

from flask import Blueprint, redirect, render_template, send_file, url_for
from werkzeug.wrappers import Response

from website import clips, contact, legal, runner_form

pages = Blueprint("pages", __name__)

# Built by scripts/build_paper_pdf.py. Served from here, so there is no copy.
_PAPER = (
    Path(__file__)
    .resolve()
    .parents[1]
    .joinpath("docs", "research", "strideo_methodology_paper.pdf")
)


@pages.get("/")
def home() -> str:
    return render_template("home.html")


@pages.get("/film")
def film() -> str:
    return render_template("film.html")


@pages.get("/test")
def test() -> str:
    return render_template("test.html")


@pages.get("/about")
def about() -> str:
    keys = contact.keys()
    return render_template(
        "about.html",
        form=contact if keys else None,
        site_key=keys.recaptcha_site_key if keys else "",
    )


@pages.get("/analyse")
def analyse() -> str:
    return render_template("analyse.html", clips=clips, sexes=runner_form.SEXES)


@pages.get("/results")
def results() -> str:
    return render_template("results.html")


# strideo.org's loading page links here too (web/index.html).
@pages.get("/paper.pdf")
def paper() -> Response:
    return send_file(_PAPER, download_name="strideo-research-paper.pdf")


# The legal pages keep the live site's addresses: the documents link to each
# other by them, and so may other sites.
@pages.get("/privacy_policy")
def privacy_policy() -> str:
    return _legal_page("Privacy", "privacy_policy")


@pages.get("/terms_of_service")
def terms_of_service() -> str:
    return _legal_page("Terms", "terms_of_service")


@pages.get("/cookie_policy")
def cookie_policy() -> str:
    return _legal_page("Cookies", "cookie_policy")


def _legal_page(title: str, name: str) -> str:
    return render_template(
        "legal.html", title=title, name=name, document=legal.document(name)
    )


# strideo.org's own page asks here whether the site is awake before it shows it.
# The address is the Streamlit app's, so that page works with either.
@pages.get("/_stcore/health")
def health() -> Response:
    return Response(
        "ok", mimetype="text/plain", headers={"Access-Control-Allow-Origin": "*"}
    )


# Addresses of the live site whose pages have a new name.
@pages.get("/recording_guide")
def old_film() -> Response:
    return redirect(url_for("pages.film"), code=301)


@pages.get("/upload")
def old_analyse() -> Response:
    return redirect(url_for("pages.analyse"), code=301)

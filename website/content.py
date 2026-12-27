"""The menu, the footer and the outside links, shared by every page."""

from __future__ import annotations

from typing import NamedTuple


class Link(NamedTuple):
    """A page of this site and the words that link to it."""

    page: str  #: the name of its function in ``pages.py``
    label: str


#: The top bar, in order. "Analyse a clip" is the button beside it.
MENU = (
    Link("home", "Home"),
    Link("film", "Film"),
    Link("results", "Results"),
    Link("test", "Test"),
    Link("about", "About"),
)

AUTHOR = "Matteo Fanfoni"
AUTHOR_URL = "https://github.com/Matteofanfoni"
REPO_URL = f"{AUTHOR_URL}/strideo"
PAPER_URL = f"{REPO_URL}/blob/main/docs/research/strideo_methodology_paper.md"
CONTACT_EMAIL = "contact@strideo.org"

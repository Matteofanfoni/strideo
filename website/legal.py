"""The three legal documents, read from the files the live app shows.

There is one copy of each text, in ``app/assets/legal/``. A few sentences in
it describe how the live app works and are not true of this site; ``CHANGES``
replaces those here. Once the live app is retired for good, write the changes
into the files and delete the list. Renew the dates with every change of text.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from markupsafe import Markup

_FOLDER = Path(__file__).resolve().parent.parent / "app" / "assets" / "legal"


class Change(NamedTuple):
    """Words in one document that differ on this site."""

    document: str
    live: str
    here: str


_LIVE_SITE = "https://fanfonim-strideo.hf.space"


def _own_link(document: str, page: str, name: str) -> Change:
    address = f"{_LIVE_SITE}/{page}"
    return Change(document, f'href="{address}">{address}<', f'href="/{page}">{name}<')


CHANGES = (
    # The clip and the results are not tied to an open page here, but to the
    # visit, which ends an hour after the last activity (visits.py).
    Change(
        "privacy_policy",
        "While your page stays open, the server also keeps in memory what that "
        "page shows you (your runner information, your results and your video), so "
        "that you can review them; these are discarded shortly after you close the "
        "page.",
        "The server also keeps in memory what the Results page shows you (your "
        "runner information, your results and your video), so that you can review "
        "them; these are deleted together with the uploaded video, within an hour "
        "of your last activity, or at once if you untick the consent box on the "
        "Analyse page (an analysis that is running then is discarded as soon as it "
        "stops). If you open a results file that you saved before, the "
        "server reads it to show you the results and keeps no copy.",
    ),
    Change(
        "privacy_policy",
        "kept in memory only while your page is open (see section 7)",
        "deleted within an hour of your last activity (see section 7)",
    ),
    Change(
        "privacy_policy",
        ", except what an open page shows, which is kept in memory until you close it;",
        ";",
    ),
    # What else the Analyse page takes in (visits.py, analyse_clip).
    Change(
        "privacy_policy",
        "athletic performance data (events, personal best times)",
        "athletic performance data (events, personal best times), the type of shoe "
        "worn, and the video file's name and the date it was filmed",
    ),
    # static/js/analytics.js.
    Change(
        "privacy_policy",
        "with your runner details and results masked.",
        "with your runner details masked, which of our posts you came from, and "
        "whether an analysis was started and finished. It does not run on the "
        "Results page, so your results are not recorded.",
    ),
    # Both records also carry the time they were written.
    Change(
        "privacy_policy",
        "for each one, only the date and, if",
        "for each one, only the date and time and, if",
    ),
    Change(
        "privacy_policy",
        "we may store the date and one",
        "we may store the date and time and one",
    ),
    Change(
        "privacy_policy",
        "This record carries no campaign tag, so it cannot be linked to the count, "
        "and we use",
        "This record carries no campaign tag and no identifier, and we use",
    ),
    _own_link("privacy_policy", "cookie_policy", "Cookie Policy"),
    _own_link("terms_of_service", "privacy_policy", "Privacy Policy"),
    # The live app's framework stores an item in the browser. This site stores
    # the visit's code (static/js/visit.js).
    Change(
        "cookie_policy",
        "Unclassified cookies:",
        "Needed for the analysis (not a cookie):",
    ),
    Change(
        "cookie_policy",
        "These are cookies that have not yet been categorized. We are in the "
        "process of classifying these cookies with the help of their providers.",
        "A random code that lets your browser tab, and nobody else, reach the clips "
        "and results you added in it. It is stored only after you tick the consent "
        "box on the Analyse page, it is sent only to our server, and it is removed "
        "when you untick the box.",
    ),
    Change("cookie_policy", "stSidebarSectionsState-", "strideo-visit"),
    Change("cookie_policy", "html_local_storage", "html_session_storage"),
    Change("cookie_policy", ">Persistent<", ">When you close the tab<"),
    *(
        Change(name, "December 18, 2026", "December 27, 2026")
        for name in ("privacy_policy", "terms_of_service", "cookie_policy")
    ),
)


@lru_cache(maxsize=None)
def document(name: str) -> Markup:
    """Read one document, with this site's changes in it.

    Args:
        name: The file name without its ending, such as ``privacy_policy``.

    Returns:
        Its HTML, marked safe because it is ours and holds nothing a visitor
        typed.
    """
    text = (_FOLDER / f"{name}.html").read_text(encoding="utf-8")
    for change in CHANGES:
        if change.document == name:
            text = text.replace(change.live, change.here)
    return Markup(text)

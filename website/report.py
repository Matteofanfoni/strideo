"""The PDF of a visitor's results.

What it says comes from ``results.py``, like the page. Only the look is here.
"""

from __future__ import annotations

from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any, Optional, Sequence
from xml.sax.saxutils import escape

from website import figures, results

_FONTS = Path(__file__).resolve().parent / "static" / "fonts"
_HEAD, _TEXT, _BOLD = "ReportHeading", "ReportText", "ReportBold"

# The site's colours (static/css/style.css).
_INK, _MUTED, _LINE = "#101418", "#565e69", "#dadee3"
_NIGHT, _NIGHT_TEXT, _TEAL = "#0b1423", "#c6cfdb", "#299a8b"

_MARGIN = 54.0  # points; there are 72 in an inch
_PADDING = 6.0  # what reportlab adds inside the margins


def make(runs: list[results.Run]) -> bytes:
    """Lay out these clips as a PDF.

    Returns:
        The file's bytes.
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import PageBreak, SimpleDocTemplate

    _use_our_fonts()
    file = BytesIO()
    document = SimpleDocTemplate(
        file,
        pagesize=A4,
        leftMargin=_MARGIN - _PADDING,
        rightMargin=_MARGIN - _PADDING,
        topMargin=_MARGIN,
        bottomMargin=_MARGIN + 10,
        title="Your running form, by Strideo",
        author="Strideo",
    )
    page = _Page(document.width - 2 * _PADDING)
    page.space(66)  # the dark band that _first_page draws
    for place, run in enumerate(runs):
        if place:
            page.parts.append(PageBreak())
        _clip(page, run)
    if len(runs) > 1:
        _together(page, results.Comparison(runs))
    _small_print(page, runs)
    document.build(page.parts, onFirstPage=_first_page, onLaterPages=_foot)
    return file.getvalue()


# ---- What is on it ----


def _clip(page: _Page, run: results.Run) -> None:
    page.title(f"Your {run.name.lower()} run")
    page.text(run.summary)

    page.heading("Your numbers")
    page.table(
        ["Number", "You", "Elite range", "You are"],
        [
            [
                item.name,
                f"{item.text} {item.unit}",
                f"{item.band.text} {item.unit}" if item.band else "",
                item.band.verdict if item.band else "",
            ]
            for item in run.main
        ],
        (0.31, 0.24, 0.27, 0.18),
    )
    if run.elite:
        page.small(
            f"The elite range is an estimate for {run.elite_basis}, built from "
            f"published studies. It is wide on purpose, and it is not a target. "
            f"{results.FOUR_NOTE}"
        )
    else:
        page.small(results.FOUR_NOTE)

    if run.second_state == "done":
        page.heading("Two methods, same clip")
        page.table(
            ["Number", "StrideoNet", "Foot timing", "Gap"],
            [
                [row.name, row.strideonet, row.timing + spread, row.gap]
                for row, spread in _with_spreads(run)
            ],
            (0.40, 0.2, 0.26, 0.14),
        )
        if run.speeds_disagree:
            page.text(results.DISAGREE_NOTE)
        strike = (
            "" if run.strike == "Unknown" else f" Foot strike: {run.strike.lower()}."
        )
        page.small(
            f"{results.GAP_NOTE} The ± is how much it varied in the clip.{strike}"
        )
    elif run.second_state == "unsure":
        page.heading("Two methods, same clip")
        page.small(results.UNSURE_NOTE)

    page.heading("More numbers")
    page.table(
        ["Number", "You", "What it means"],
        [
            [
                item.name,
                f"{item.text} {item.unit}",
                item.meaning + (f" Elite range {item.band.text}." if item.band else ""),
            ]
            for item in run.more
        ],
        (0.27, 0.2, 0.53),
    )

    page.heading("About this clip and runner")
    page.pairs(run.about_clip + run.about_runner)


def _with_spreads(run: results.Run) -> list[tuple[results.Compared, str]]:
    """Both methods' numbers, and how much the second varied, where it says."""
    timing = run.result["metrics_full"]
    keys = (("cadence_std", 1), ("gct_std", 1), ("stride_length_std", 2))
    spreads = [
        "" if (value := results.known(timing.get(key))) is None else f" ± {value:.{d}f}"
        for key, d in keys
    ]
    rows = run.compared + run.also_compared
    return list(zip(rows, spreads + [""] * (len(rows) - len(spreads))))


def _together(page: _Page, comparison: results.Comparison) -> None:
    clips = comparison.runs
    page.heading("Your clips side by side")
    page.table(
        ["Number", *(run.name for run in clips)],
        [[name, *values] for name, values in comparison.table],
        (0.4, *(0.6 / len(clips) for _ in clips)),
    )
    page.small("All by StrideoNet, so that the clips can be compared.")


def _small_print(page: _Page, runs: list[results.Run]) -> None:
    page.heading("How accurate is this?")
    page.small(
        f"We timed ground contact by hand in {figures.CLIPS} clips of "
        f"{figures.RUNNERS} runners at one track, and compared the average of each "
        "clip. The average errors:"
    )
    page.pairs([(error.label, f"{error.ms} ms") for error in figures.CONTACT_ERRORS])
    page.small(
        f"{figures.TUNED_CAVEAT} StrideoNet was tested on runners it had not trained "
        f"on. {results.ACCURACY_NOTE}"
    )
    if any(run.elite for run in runs):
        page.heading("Where the elite ranges come from")
        page.small(results.ELITE_NOTE)
        for source in results.ELITE_SOURCES:
            page.small(f"{source.who}, {source.title}.", link=source.address)
        page.small(results.ELITE_WIDTH_NOTE)


# ---- How it looks ----


class _Page:
    """Collects the parts of the PDF, each in the site's style."""

    def __init__(self, width: float) -> None:
        from reportlab.lib.styles import ParagraphStyle

        self.width = width
        self.parts: list[Any] = []
        self._styles = {
            name: ParagraphStyle(
                name, fontName=font, fontSize=size, leading=line, textColor=colour
            )
            for name, font, size, line, colour in (
                ("title", _HEAD, 26, 32, _INK),
                ("heading", _HEAD, 13, 18, _INK),
                ("text", _TEXT, 11, 15.5, _INK),
                ("small", _TEXT, 9, 12.5, _MUTED),
                ("cell", _TEXT, 9.5, 12.5, _INK),
                ("strong", _BOLD, 9.5, 12.5, _INK),
            )
        }

    def _words(self, text: str, style: str, link: Optional[str] = None) -> Any:
        from reportlab.platypus import Paragraph

        # Escaped, because names come from the visitor and this reads tags.
        text = escape(text)
        if link:
            text = f'<link href="{escape(link)}"><u>{text}</u></link>'
        return Paragraph(text, self._styles[style])

    def space(self, points: float) -> None:
        from reportlab.platypus import Spacer

        self.parts.append(Spacer(1, points))

    def title(self, text: str) -> None:
        self.parts.append(self._words(text, "title"))

    def heading(self, text: str) -> None:
        from reportlab.platypus import CondPageBreak

        self.parts.append(CondPageBreak(110))  # not alone at the foot of a page
        self.space(18)
        self.parts.append(self._words(text, "heading"))
        self.space(6)

    def text(self, text: str) -> None:
        self.space(6)
        self.parts.append(self._words(text, "text"))

    def small(self, text: str, link: Optional[str] = None) -> None:
        self.space(5)
        self.parts.append(self._words(text, "small", link))

    def table(
        self, names: Sequence[str], rows: list[list[str]], shares: Sequence[float]
    ) -> None:
        cells = [[self._words(name, "strong") for name in names]]
        for first, *others in rows:
            cells.append(
                [
                    self._words(first, "strong"),
                    *(self._words(o, "cell") for o in others),
                ]
            )
        self._grid(cells, shares)

    def pairs(self, rows: list[tuple[str, str]]) -> None:
        """Names and values, two pairs to a line."""
        cells = [
            [self._words(name, "strong"), self._words(value, "cell")]
            for name, value in rows
        ]
        if len(cells) % 2:
            cells.append(["", ""])
        half = (len(cells) + 1) // 2
        self._grid(
            [left + right for left, right in zip(cells[:half], cells[half:])],
            (0.29, 0.21, 0.29, 0.21),
        )

    def _grid(self, cells: list[list[Any]], shares: Sequence[float]) -> None:
        from reportlab.lib.colors import HexColor
        from reportlab.platypus import Table

        self.parts.append(
            Table(
                cells,
                colWidths=[self.width * share for share in shares],
                style=[
                    ("LINEBELOW", (0, 0), (-1, -1), 0.75, HexColor(_LINE)),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ],
            )
        )


def _use_our_fonts() -> None:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    files = {_HEAD: "heading", _TEXT: "text", _BOLD: "bold"}
    for name, file in files.items():
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name, _FONTS / f"report-{file}.ttf"))


def _first_page(paper: Any, document: Any) -> None:
    from reportlab.lib.colors import HexColor

    width, height = document.pagesize
    paper.saveState()
    paper.setFillColor(HexColor(_NIGHT))
    paper.rect(0, height - 84, width, 84, stroke=0, fill=1)
    paper.setFillColor(HexColor(_TEAL))
    paper.rect(0, height - 87, width, 3, stroke=0, fill=1)
    paper.setFillColor(HexColor("#ffffff"))
    paper.setFont(_HEAD, 20)
    paper.drawString(_MARGIN, height - 50, "Strideo")
    paper.setFillColor(HexColor(_NIGHT_TEXT))
    paper.setFont(_TEXT, 10)
    today = date.today()
    paper.drawRightString(
        width - _MARGIN,
        height - 48,
        f"Running form from one video. Made on {today.day} {today:%B %Y}.",
    )
    paper.restoreState()
    _foot(paper, document)


def _foot(paper: Any, document: Any) -> None:
    from reportlab.lib.colors import HexColor

    paper.saveState()
    paper.setFillColor(HexColor(_MUTED))
    paper.setFont(_TEXT, 8.5)
    paper.drawString(
        _MARGIN,
        34,
        "strideo.org. A free research project, not validated for coaching decisions.",
    )
    paper.drawRightString(document.pagesize[0] - _MARGIN, 34, str(document.page))
    paper.restoreState()

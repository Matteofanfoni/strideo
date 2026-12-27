"""What a visitor can add on the Analyse page, and what we say about it.

The lanes, shoes and events are the Streamlit app's, and
``tests/test_website_analyse.py`` checks that the two lists stay the same while
both exist.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple, Optional

from website import engine


class Lane(NamedTuple):
    """One pace. A visitor adds at most one clip to each."""

    key: str  #: what the analysis calls it
    name: str  #: what the page calls it
    label: str  #: what a saved result calls it


LANES = (
    Lane("threshold", "Threshold", "Threshold"),
    Lane("1500m", "1500 m", "1500m"),
    Lane("800m", "800 m", "800m"),
)
LANE = {lane.key: lane for lane in LANES}


class Shoe(NamedTuple):
    """A kind of shoe. Its sole height is part of the runner's height scale."""

    name: str
    shoe_type: Optional[str]  #: None: a typical sole is assumed
    footwear_category: Optional[str]  #: kept with the result, not used
    worn: str  #: ends "You ran at 24 km/h"; empty when we do not know


SHOES = (
    Shoe("Trainer", "training_shoe", "trainer", "in trainers"),
    Shoe("Track spike", "track_spike", "track_spike", "in track spikes"),
    Shoe("Super shoe", "super_shoe", "super_shoe", "in super shoes"),
    Shoe("Racing flat", "racing_flat", "racing_flat", "in racing flats"),
    Shoe("Barefoot", "barefoot", None, "barefoot"),
    Shoe("Other / unknown", None, None, ""),
)
SHOE = {shoe.name: shoe for shoe in SHOES}

#: Track distance in metres. "Other" has none, so it suggests no pace.
EVENTS = {
    "800 m": 800,
    "1500 m": 1500,
    "Mile": 1609,
    "3000 m": 3000,
    "3000 m steeplechase": 3000,
    "5000 m": 5000,
    "400 m": 400,
    "10000 m": 10000,
    "Other": None,
}

FILE_TYPES = (".mp4", ".mov", ".m4v", ".avi", ".webm")
MAX_MEGABYTES = 500
MAX_BYTES = MAX_MEGABYTES * 1024 * 1024

HEIGHT_CM = (140, 220)

#: Agreed to before any file is sent. The privacy policy's sections on
#: sensitive information and on minors rest on these words.
CONSENT = (
    "I'm 18 or older, or I'm uploading for a runner under 18 with their "
    "parent's or guardian's consent. I agree to the video, and the body "
    "landmarks extracted from it, being processed as the {policy} describes."
)

#: What each background check means to the visitor. They say how the clip
#: differs from the tested ones, never by how much the numbers move: nobody
#: has measured that.
FRAMING_NOTES = {
    "runner_small": (
        "The runner is smaller in the picture than in the clips Strideo was tested "
        "on, so its accuracy figures may not hold. Film from 12.5 m to match."
    ),
    "runner_large": (
        "The runner is larger in the picture than in the clips Strideo was tested on, "
        "so its accuracy figures may not hold. Film from 12.5 m, without zoom, "
        "to match."
    ),
    "camera_movement": (
        "The camera moves in this clip. Strideo was tested with a fixed tripod, "
        "so its accuracy figures may not hold."
    ),
}


class ClipProblem(Exception):
    """This file cannot be used. The message is shown to the visitor."""


class Inspection(NamedTuple):
    """What a saved clip turned out to be."""

    facts: dict[str, Any]
    notes: list[str]  #: said to the visitor
    checks: list[str]  #: the analysis's names for what differs


def check_name(name: str) -> str:
    """The file's ending, in lower case.

    Raises:
        ClipProblem: It is not a kind of video we read.
    """
    ending = Path(name).suffix.lower()
    if ending not in FILE_TYPES:
        raise ClipProblem("That file is not a video we can read. Use MP4 or MOV.")
    return ending


def inspect(path: Path) -> Inspection:
    """Read a saved clip and note how it differs from the tested ones.

    Raises:
        ClipProblem: It is not a video, or it is shorter than a second.
    """
    facts = engine.video_facts(path)
    width, height = facts["width"], facts["height"]
    fps, frames = facts["fps"], facts["frames"]
    if not (width and height):
        raise ClipProblem("We could not read a video in that file. Try another one.")
    seconds = frames / fps if fps > 0 else 0.0
    if 0 < seconds < 1:
        raise ClipProblem(
            f"That clip is only {seconds:.1f} seconds long. It needs at least 1 second."
        )

    notes, checks = [], []
    if frames > engine.max_frames():
        notes.append(
            f"This clip is {seconds:.0f} seconds long. We will use the 5 seconds "
            "around the runner."
        )
    # 1% below 60, so that 59.94 passes.
    if 0 < fps < 59.4:
        notes.append(
            f"Filmed at {fps:.0f} fps. Ground contact is less exact below 60 fps."
        )
    if engine.resolution_differs(width, height):
        checks.append("low_resolution")
        notes.append(
            f"Filmed at {width}x{height}. Strideo was tested on 4K clips "
            "(3840x2160), so its accuracy figures may not hold."
        )
    if height > width:
        notes.append("Filmed upright. Turn the phone sideways next time.")
    return Inspection(facts, notes, checks)


def filming_date(facts: dict[str, Any]) -> str:
    """The day the clip was filmed, as 2026-06-22, or nothing if unknown."""
    text = facts.get("creation_time") or ""
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).strftime("%Y-%m-%d")
    except ValueError:
        return ""

"""The Results page's video player: the clip with its skeleton and ground
contacts drawn over it in the browser, and every contact a place to jump to.

A ``st.components.v2`` component with no build step, like ``ui/recaptcha.py``:
``contact_player.js`` and ``contact_player.css`` beside this file are read as
they are. The page's contact table drives it too: a click on a
``<tr data-contact="i">`` takes the video to contact ``i``.

It shows no number the page does not already show.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import streamlit as st

_HERE = Path(__file__).resolve().parent

#: The landmarks the player draws or measures from: shoulders to wrists, and
#: hips to feet. The face and hands only add clutter at this size.
POINTS = (11, 12, 13, 14, 15, 16, *range(23, 33))

#: Below this visibility a point is not drawn, as in the annotated video
#: (``src/preprocessing/visualisation.py`` ``draw_skeleton``).
MIN_VISIBILITY = 0.2

#: What the caption under the timeline says between contacts.
NOTE_CONTACTS = "Pick a contact to jump to it"
NOTE_PENDING = "Contacts appear here when the in-depth analysis finishes"
NOTE_NONE = "Run the in-depth analysis below to see each contact here"
NOTE_EMPTY = "No contacts to show for this clip"

_HTML = """
<div class="cp">
  <div class="frame">
    <div class="stage follow">
      <video muted playsinline preload="auto" aria-hidden="true" tabindex="-1"></video>
      <canvas tabindex="0" role="img" aria-label="The clip with its skeleton and
        ground contacts. Space plays or pauses, the left and right arrows step
        one frame."></canvas>
      <div class="msg" role="status">Loading the video</div>
      <div class="wait" role="status" hidden>Loading</div>
    </div>
    <div class="time">
      <div class="lanes">
        <div class="lane lane-l"><span>Left</span></div>
        <div class="lane lane-r"><span>Right</span></div>
        <div class="head"></div>
      </div>
      <div class="now"><span class="what"></span><span class="clock"></span></div>
    </div>
    <div class="bar">
      <div class="set">
        <button type="button" class="prev">Previous</button>
        <button type="button" class="play">Play</button>
        <button type="button" class="next">Next</button>
      </div>
      <div class="set speeds" role="group" aria-label="Playback speed"></div>
      <div class="set" role="group" aria-label="View">
        <button type="button" class="follow-btn" aria-pressed="true">Follow runner</button>
        <button type="button" class="skel" aria-pressed="true">Skeleton</button>
      </div>
    </div>
  </div>
</div>
"""

_player = st.components.v2.component(
    "strideo_contact_player",
    html=_HTML,
    css=(_HERE / "contact_player.css").read_text(encoding="utf-8"),
    js=(_HERE / "contact_player.js").read_text(encoding="utf-8"),
)


def _frames(extraction: Any) -> List[Optional[List[Optional[List[float]]]]]:
    """Per pose frame, each of ``POINTS`` as a fraction of the frame's width
    and height, or None where it is missing or barely visible."""
    size = np.array([extraction.res_w, extraction.res_h], dtype=float)
    idx = list(POINTS)
    points = np.asarray(extraction.selected_landmarks)[:, idx, :2] / size
    seen = np.asarray(extraction.selected_visibilities)[:, idx] >= MIN_VISIBILITY
    seen &= ~np.isnan(points).any(axis=2)
    return [
        (
            [
                [round(float(x), 4), round(float(y), 4)] if ok else None
                for (x, y), ok in zip(row, row_seen)
            ]
            if row_seen.any()
            else None
        )
        for row, row_seen in zip(points, seen)
    ]


def _contacts(contacts: List[Any], window: Any) -> List[Dict[str, Any]]:
    """The engine's contacts in the contact table's own order, so number ``i``
    here is row ``i`` there, with the same times, GCT and "Used" flag."""
    from src.utils.contact_filter import deployable_filter

    kept = {
        id(c)
        for c in deployable_filter(contacts, window)["kept"]
        if c.gct_ms is not None
    }
    return [
        {
            "leg": c.leg,
            "ic": float(c.contact_frame if c.contact_frame is not None else c.frame),
            "to": None if c.toe_off_frame is None else float(c.toe_off_frame),
            "gct": "N/A" if c.gct_ms is None else f"{c.gct_ms:.0f} ms",
            "strike": c.strike_pattern,
            "used": id(c) in kept,
        }
        for c in contacts
    ]


def build_payload(
    extraction: Any,
    contacts: Optional[List[Any]],
    *,
    pending: bool = False,
    camera_still: bool = False,
) -> Dict[str, Any]:
    """Everything the player draws, except the video itself.

    Args:
        extraction: the clip's ``BlazePoseExtraction``. The engine reuses it,
            so its contacts are numbered in the same frames.
        contacts: the engine's contacts, or None before it has run.
        pending: the engine is still running on this clip.
        camera_still: the camera was measured and did not move, so a contact's
            mark can stay on the ground after the foot has left it.
    """
    from src.utils.contact_filter import presence_window

    window = presence_window(extraction.selected_landmarks)
    if contacts:
        note = NOTE_CONTACTS
    elif contacts is not None:
        note = NOTE_EMPTY
    else:
        note = NOTE_PENDING if pending else NOTE_NONE
    return {
        "fps": float(extraction.fps),
        "points": list(POINTS),
        "frames": _frames(extraction),
        "window": None if window is None else [float(v) for v in window],
        "contacts": _contacts(list(contacts or []), window),
        "note": note,
        "still": camera_still,
    }


def _serve(video: bytes, key: str) -> str:
    """An address the browser can fetch ``video`` from, kept by Streamlit for
    as long as this page shows it: what ``st.video`` does with bytes."""
    from streamlit import runtime

    if not runtime.exists():
        return ""
    manager = runtime.get_instance().media_file_mgr
    return manager.add(video, "video/mp4", f"contact_player_{key}")


def render_contact_player(video: bytes, payload: Dict[str, Any], key: str) -> None:
    """Mount the player. ``key`` names the clip, so the player carries on
    through page reruns and starts afresh for another clip."""
    _player(data={"url": _serve(video, key), **payload}, key=f"contact_player_{key}")

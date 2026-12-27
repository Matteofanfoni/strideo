"""Results as a file: writing it, and reading one back.

The file is the Streamlit app's (``app/pages/results.py``), so either site
opens what the other saved. It holds no video and no body landmarks.

A file that comes back may have been changed by anyone, so nothing in it is
used as it stands: every value is checked, and what we do not know is dropped.
Opening one keeps nothing on the server.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any, Optional

from website import clips, engine, results, runner_form

#: What a result holds that does not go in the file: the video, the landmarks,
#: a running job, and where the clip was on our disk.
LEFT_OUT = {
    "analysis_full",
    "player_video",
    "camera_still",
    "extraction_fast",
    "engine_job",
    "engine_skip_message",
    "video_path",
}
VERSION = 1
MAX_BYTES = 1_000_000
#: One visit makes three at most. A longer file is not one of ours.
MAX_CLIPS = 9

METRICS = (
    "cadence_spm",
    "cadence_std",
    "gct_ms",
    "gct_std",
    "stride_length_m",
    "stride_length_std",
    "oscillation_cm",
    "leg_length_cm",
    "oscillation_leg_ratio",
    "vertical_oscillation_ratio",
    "flight_time_ms",
    "duty_factor",
    "velocity_ms",
    "velocity_kmh",
    "calibration_confidence",
)
SEEN = (
    "torso_scale",
    "total_frames",
    "detected_frames",
    "frames_with_fill",
    "presence_window_start",
    "presence_window_end",
)


class FileProblem(Exception):
    """This file cannot be opened. The message is shown to the visitor."""


# ---- Writing ----


def write(found: list[dict[str, Any]]) -> str:
    """These results as the text of a file."""
    entries = []
    for result in found:
        entry = {key: value for key, value in result.items() if key not in LEFT_OUT}
        # The Streamlit app looks this up before it says there is no video.
        entries.append({**entry, "video_path": ""})
    return json.dumps(
        {
            "strideo_export_version": VERSION,
            "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "results": entries,
        },
        indent=2,
        default=float,  # numpy's numbers
    )


# ---- Reading ----


def read(text: bytes) -> list[results.Run]:
    """The clips in a saved file, ready for the page or the PDF.

    Raises:
        FileProblem: It is not a results file, or it is damaged.
    """
    try:
        sent = json.loads(text)
    except (ValueError, RecursionError):
        sent = None
    entries = sent.get("results") if isinstance(sent, dict) else None
    if not isinstance(entries, list) or not 0 < len(entries) <= MAX_CLIPS:
        raise FileProblem(
            "That is not a Strideo results file. Choose the .json file that you "
            "saved from this page."
        )
    return [
        results.Run(_entry(entry), saved_as=place)
        for place, entry in enumerate(entries, start=1)
    ]


def _entry(sent: Any) -> dict[str, Any]:
    entry = _dict(sent)
    lane = clips.LANE.get(str(entry.get("pace_level")))
    metrics = _metrics(entry.get("metrics_fast"))
    if lane is None or metrics is None:
        raise FileProblem("Part of that results file is missing, so we cannot open it.")
    size = _dict(entry.get("resolution"))
    return {
        "video_name": _text(entry.get("video_name"), 120) or "Unknown",
        "pace_level": lane.key,
        "pace_label": lane.label,
        "shoe_label": _text(entry.get("shoe_label"), 40),
        "shooting_datetime": _text(entry.get("shooting_datetime"), 40),
        "runner_info": _runner(entry.get("runner_info")),
        "resolution": {
            "width": int(_number(size.get("width")) or 0),
            "height": int(_number(size.get("height")) or 0),
        },
        "fps": _number(entry.get("fps")) or 0.0,
        "metrics_fast": metrics,
        "metrics_full": engine.corrected_for_display(
            _metrics(entry.get("metrics_full"))
        ),
        "preprocessing_fast": _seen(entry.get("preprocessing_fast")) or {},
        "preprocessing_full": _seen(entry.get("preprocessing_full")),
        "full_analysis_excluded": entry.get("full_analysis_excluded") is True,
        "engine_implausible": bool(entry.get("engine_implausible")),
        "strike_pattern_full": _text(entry.get("strike_pattern_full"), 20),
        "analysis_full": None,
        "engine_job": None,
        "player_video": None,
    }


def _metrics(sent: Any) -> Optional[dict[str, Any]]:
    given = _dict(sent)
    if not given:
        return None
    found: dict[str, Any] = {key: _number(given.get(key)) for key in METRICS}
    # Files from before 2026-08-31 measured this over a stride, not a step.
    before = _number(given.get("running_economy_index"))
    if "vertical_oscillation_ratio" not in given and before is not None:
        found["vertical_oscillation_ratio"] = before * 2
    found[engine.CORRECTED] = given.get(engine.CORRECTED) is True
    found["pace_per_km"] = _text(given.get("pace_per_km"), 12) or "Not measured"
    return found


def _seen(sent: Any) -> Optional[dict[str, Any]]:
    given = _dict(sent)
    if not given:
        return None
    found: dict[str, Any] = {key: _number(given.get(key)) for key in SEEN}
    found["direction"] = _text(given.get("direction"), 2)
    return found


def _runner(sent: Any) -> dict[str, Any]:
    given = _dict(sent)
    sex = _text(given.get("sex"), 10).capitalize()
    found: dict[str, Any] = {
        "name": _text(given.get("name"), 80),
        "age": _text(given.get("age"), 5),
        "sex": sex if sex in runner_form.SEXES else "",
        "height_cm": _number(given.get("height_cm")),
    }
    for which in ("primary", "secondary"):
        for part in ("event", "pb"):
            found[f"{which}_{part}"] = _text(given.get(f"{which}_{part}"), 20)
    predicted = _dict(given.get("predicted_paces"))
    paces = _dict(predicted.get("clip_paces_s_per_km"))
    vdot = _number(predicted.get("vdot"))
    found["predicted_paces"] = vdot and {
        "vdot": vdot,
        "profile": _text(predicted.get("profile"), 40),
        "confidence": _text(predicted.get("confidence"), 20),
        "clip_paces_s_per_km": {
            lane.label: pace
            for lane in clips.LANES
            if (pace := _number(paces.get(lane.label))) and 60 < pace < 3600
        },
    }
    return found


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _text(value: Any, longest: int) -> str:
    plain = isinstance(value, (str, int, float)) and not isinstance(value, bool)
    return str(value).strip()[:longest] if plain else ""


def _number(value: Any) -> Optional[float]:
    """The value if it is a number that a clip could give, or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) and abs(number) < 1e6 else None

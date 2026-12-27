"""The "About the runner" form: checking it, and paces from personal bests."""

from __future__ import annotations

from typing import Any, NamedTuple, Optional

from website.clips import EVENTS, HEIGHT_CM
from website.engine import pace_predictor

SEXES = ("Male", "Female", "Other")


class FormProblem(Exception):
    """Something needs correcting. The message is shown to the visitor."""


class Paces(NamedTuple):
    """Paces to aim for when filming, worked out from personal bests."""

    prediction: Optional[pace_predictor.PacePrediction]
    problems: list[str]  #: a time we could not read, in words


def _text(form: dict[str, Any], key: str, longest: int) -> str:
    return str(form.get(key) or "").strip()[:longest]


def _choice(form: dict[str, Any], key: str, allowed: Any) -> Optional[str]:
    value = form.get(key)
    return value if isinstance(value, str) and value in allowed else None


def target_paces(form: dict[str, Any]) -> Paces:
    """Suggest a pace for each lane from one or two personal bests."""
    bests, problems = [], []
    for which in ("primary", "secondary"):
        distance = EVENTS.get(_choice(form, f"{which}_event", EVENTS) or "")
        time = _text(form, f"{which}_pb", 20)
        if not (distance and time):
            continue
        seconds = pace_predictor.parse_time_to_seconds(time)
        if seconds:
            bests.append((float(distance), seconds))
        else:
            problems.append(f'We could not read "{time}" as a time. Write it as 2:05.3')
    return Paces(pace_predictor.predict_paces(bests) if bests else None, problems)


def pace_text(prediction: pace_predictor.PacePrediction, label: str) -> str:
    """The pace to aim for in one lane, such as ``2:52/km``."""
    return pace_predictor.format_pace_per_km(prediction.clip_paces[label])


def read(form: dict[str, Any]) -> dict[str, Any]:
    """Check the form and turn it into the record kept with each result.

    The keys are the Streamlit app's, so that a saved result opens in both.

    Raises:
        FormProblem: The height is missing or outside what we can use.
    """
    low, high = HEIGHT_CM
    try:
        height = float(form.get("height_cm") or 0)
    except (TypeError, ValueError):
        height = 0.0
    if not low <= height <= high:
        raise FormProblem(f"Enter the height in centimetres, from {low} to {high}.")
    try:
        age = int(form.get("age") or 0)
    except (TypeError, ValueError):
        age = 0
    prediction = target_paces(form).prediction
    return {
        "name": _text(form, "name", 80),
        "age": age if 10 <= age <= 100 else None,
        "sex": _choice(form, "sex", SEXES),
        "primary_event": _choice(form, "primary_event", EVENTS),
        "primary_pb": _text(form, "primary_pb", 20),
        "secondary_event": _choice(form, "secondary_event", EVENTS),
        "secondary_pb": _text(form, "secondary_pb", 20),
        "height_cm": height,
        "predicted_paces": prediction
        and {
            "vdot": prediction.vdot,
            "profile": prediction.profile,
            "confidence": prediction.confidence,
            "clip_paces_s_per_km": prediction.clip_paces,
            "race_times_s": prediction.race_times,
        },
    }

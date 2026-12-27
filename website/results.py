"""One clip's results, worked into what the Results page and the PDF show.

The page is ``templates/results_content.html``, the PDF is ``report.py``.
The big numbers are always StrideoNet's, also once the second method has run:
that one has its own table, so nobody sees a number change without being told why.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, NamedTuple, Optional

from website import clips, engine
from website.engine import elite_reference, pace_predictor
from website.visits import Progress


class Band(NamedTuple):
    """An elite range, and where the runner stands. Places are percentages."""

    text: str
    verdict: str
    left: float
    width: float
    mark: float


class Number(NamedTuple):
    """A number with its unit, and what it means."""

    name: str
    text: str
    unit: str
    meaning: str
    band: Optional[Band] = None


class Compared(NamedTuple):
    """One number from both methods."""

    name: str
    strideonet: str
    timing: str
    gap: str


class Contact(NamedTuple):
    """One foot on the ground, as the second method timed it."""

    foot: str
    landed: str
    left: str
    lasted: str
    strike: str
    used: bool


#: Key in a result's metrics, name on the page, decimals, unit, meaning.
MAIN = (
    ("cadence_spm", "Cadence", 0, "steps/min", "How many steps you take in a minute."),
    (
        "gct_ms",
        "Ground contact",
        0,
        "ms",
        "How long each foot stays on the track, averaged over the clip.",
    ),
    ("stride_length_m", "Stride length", 2, "m", "How far you travel in two steps."),
    (
        "oscillation_cm",
        "Vertical oscillation",
        1,
        "cm",
        "How much your hips rise and fall with every step.",
    ),
)


#: The same for the smaller numbers that both methods give.
ALSO_COMPARED = (
    ("flight_time_ms", "Flight time", 0, "ms"),
    ("duty_factor", "Duty factor", 3, ""),
    ("vertical_oscillation_ratio", "Vertical oscillation ratio", 1, "%"),
    ("oscillation_leg_ratio", "Vertical oscillation", 3, "of leg length"),
    ("velocity_kmh", "Speed", 1, "km/h"),
)

#: Said on the page and in the PDF, wherever the numbers are.
FOUR_NOTE = (
    "Of these four, only ground contact has been tested, and there StrideoNet did "
    "about as well as a guess from pace alone."
)
ACCURACY_NOTE = (
    "StrideoNet's cadence and stride length have no accuracy figure yet. Foot "
    "timing's cadence was close to the hand count, and its stride length was right "
    "on average but not clip by clip. Vertical oscillation and duty factor have no "
    "accuracy figure from either method. One video frame lasts 16.7 ms at 60 fps, so "
    "trust the average and not a single step. This is not medical advice."
)
GAP_NOTE = (
    "A wide gap means the number is less certain. It does not say which method is "
    "right. Foot timing's vertical oscillation is adjusted with 15 clips measured by "
    "hand."
)
DISAGREE_NOTE = (
    "Foot timing's cadence and stride do not fit the speed we measured in this clip, "
    "so at least one of its numbers is probably wrong."
)
UNSURE_NOTE = (
    "Foot timing lost sight of the hips and ankles while you were crossing the "
    "picture, so we do not show its numbers. Film again with the whole body in view, "
    "and nothing in front of it."
)
ELITE_NOTE = (
    "Each range is what published studies suggest for an elite runner, plus and minus "
    "two standard deviations. Read it loosely. The 800 m ranges have the least "
    "support: the studies include no men measured at 800 m race pace. Vertical "
    "oscillation at 1500 m and 800 m pace is extended from slower running."
)
ELITE_WIDTH_NOTE = (
    "The width of the ranges also draws on two sources that are not peer-reviewed."
)


class Source(NamedTuple):
    """A published study behind the elite ranges."""

    who: str
    title: str
    address: str


ELITE_SOURCES = (
    Source(
        "Hanley, Merlino and Bissas (2022)",
        "Biomechanics of World-Class 800 m Women",
        "https://doi.org/10.3389/fspor.2022.834813",
    ),
    Source(
        "Hanley and others (2023)",
        "Men's 1500 m",
        "https://doi.org/10.1111/sms.14331",
    ),
    Source(
        "Burns and others (2021)",
        "Bouncing Behavior of Sub-Four Minute Milers",
        "https://doi.org/10.1038/s41598-021-89858-1",
    ),
    Source(
        "Preece, Bramah and Mason (2019)",
        "European Journal of Sport Science",
        "https://doi.org/10.1080/17461391.2018.1554707",
    ),
    Source(
        "Folland and others (2017)",
        "Medicine and Science in Sports and Exercise",
        "https://doi.org/10.1249/MSS.0000000000001245",
    ),
)


def known(value: Any) -> Optional[float]:
    """The value as a number, or None when it was not measured."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _text(value: Any, decimals: int) -> str:
    number = known(value)
    return "Not measured" if number is None else f"{number:.{decimals}f}"


def _band(value: Any, elite: Any) -> Optional[Band]:
    number = known(value)
    if elite is None or number is None:
        return None
    # The verdict and the mark both use the value as rounded here, so that
    # they cannot disagree.
    decimals, verdict = elite_reference.elite_verdict(
        number, elite.lo, elite.hi, elite.unit
    )
    number = round(number, decimals)
    low, high = min(elite.lo, number), max(elite.hi, number)
    margin = ((high - low) or 1.0) * 0.15
    low, high = float(low - margin), float(high + margin)

    def place(at: float) -> float:
        return round((at - low) / (high - low) * 100, 1)

    return Band(
        text=f"{elite.lo:g} to {elite.hi:g}",
        verdict=verdict,
        left=place(elite.lo),
        width=round(place(elite.hi) - place(elite.lo), 1),
        mark=place(number),
    )


class Run:
    """Everything the page says about one analysed clip."""

    def __init__(
        self,
        result: dict[str, Any],
        second: Optional[Progress] = None,
        saved_as: int = 0,
    ) -> None:
        """``second`` is the second method's progress, if the visitor started it.

        ``saved_as`` is the clip's place in the file it was opened from, or 0.
        """
        self.result = result
        self.progress = second
        self.saved = bool(saved_as)
        self.lane = clips.LANE[result["pace_level"]]
        #: Tells the clips on one page apart. A file can hold a pace twice.
        self.name = self.lane.name
        self.key = f"saved-{saved_as}" if saved_as else self.lane.key
        self.metrics: dict[str, Any] = result["metrics_fast"]
        self.runner: dict[str, Any] = result["runner_info"]
        self.elite = elite_reference.get_elite_ranges(
            self.lane.key,
            self.runner["sex"],
            known(self.metrics["velocity_kmh"]),
            self.runner["height_cm"],
        )

    # ---- The top of the page ----

    @property
    def speed_kmh(self) -> Optional[str]:
        speed = known(self.metrics["velocity_kmh"])
        return f"{speed:.1f}" if speed and speed > 0 else None

    @property
    def pace_s(self) -> Optional[float]:
        """Seconds per kilometre, from how far the hips moved in the picture."""
        speed = known(self.metrics["velocity_ms"])
        return 1000 / speed if speed and speed > 0 else None

    @property
    def pace(self) -> Optional[str]:
        seconds = self.pace_s
        return pace_predictor.format_pace_per_km(seconds) if seconds else None

    @property
    def summary(self) -> str:
        shoe = clips.SHOE.get(self.result["shoe_label"])
        worn = shoe.worn if shoe else ""
        worn = f", {worn}" if worn else ""
        if self.speed_kmh is None:
            return f"We could not measure the speed of this run{worn}."
        return f"You ran at {self.speed_kmh} km/h ({self.pace}){worn}."

    # ---- The numbers ----

    def _elite(self, key: str) -> Any:
        return self.elite[key] if self.elite else None

    @property
    def main(self) -> list[Number]:
        return [
            Number(
                name,
                _text(self.metrics[key], decimals),
                unit,
                meaning,
                _band(self.metrics[key], self._elite(key)),
            )
            for key, name, decimals, unit, meaning in MAIN
        ]

    @property
    def elite_basis(self) -> str:
        """Which runners the grey zone stands for."""
        if not self.elite:
            return ""
        who = {"Male": "men", "Female": "women"}[self.runner["sex"]]
        if self.elite["cadence_spm"].basis == "speed":
            return f"elite {who} running at the {self.speed_kmh} km/h you ran"
        return (
            f"elite {who} at any {self.lane.name.lower()} pace, because the studies "
            "do not cover your speed"
        )

    @property
    def more(self) -> list[Number]:
        """The numbers that follow from the main four, and the paces."""
        found = self.metrics
        numbers = [
            Number(
                "Flight time",
                _text(found["flight_time_ms"], 0),
                "ms",
                "Time in the air between two steps.",
            ),
            Number(
                "Duty factor",
                _text(found["duty_factor"], 3),
                "",
                "The part of a stride (two steps) that one foot spends on the "
                "ground. Lower means more time in the air.",
                _band(found["duty_factor"], self._elite("duty_factor")),
            ),
            Number(
                "Vertical oscillation ratio",
                _text(found["vertical_oscillation_ratio"], 1),
                "%",
                "Rise and fall as a share of step length. It has not been checked "
                "against a reference measurement.",
            ),
            Number(
                "Vertical oscillation for your legs",
                _text(found.get("oscillation_leg_ratio"), 3),
                "of leg length",
                "Rise and fall as a share of your leg length.",
            ),
            Number(
                "Speed",
                _text(found["velocity_ms"], 2),
                "m/s",
                "From how far your hips moved across the picture.",
            ),
            Number(
                "Pace from speed",
                self.pace or "Not measured",
                "",
                "The same speed, as time per kilometre.",
            ),
            Number(
                "Pace from stride and cadence",
                f"{found['pace_per_km']}/km",
                "",
                "Worked out from two other numbers, so it carries their errors and "
                "can differ from the pace above.",
            ),
        ]
        target = self._paces.get(self.lane.label)
        if target and self.pace_s:
            numbers.append(
                Number(
                    f"Target {self.lane.name.lower()} pace",
                    pace_predictor.format_pace_per_km(target),
                    "",
                    f"{_against(self.pace_s, target)} The target is estimated from "
                    "your personal bests.",
                )
            )
        return numbers

    @property
    def _prediction(self) -> dict[str, Any]:
        return self.runner["predicted_paces"] or {}

    @property
    def _paces(self) -> dict[str, float]:
        return self._prediction.get("clip_paces_s_per_km") or {}

    # ---- The second method ----

    @property
    def second_state(self) -> str:
        """``done``, ``running``, ``unsure`` (it withheld its numbers),
        ``failed``, ``off`` (not run, so the page offers it) or ``missing``
        (not run, and a saved file has no video to run it on)."""
        if self.result["metrics_full"]:
            return "done"
        if self.result.get("full_analysis_excluded"):
            return "unsure"
        if self.saved:
            return "missing"
        if self.progress:
            return "running" if self.progress.busy else "failed"
        if engine.second_method_pending(self.result):
            return "running"
        tried = self.result["engine_job"] or self.result.get("engine_skip_message")
        return "failed" if tried else "off"

    @property
    def compared(self) -> list[Compared]:
        return self._compare([number[:4] for number in MAIN])

    def _compare(self, numbers: Iterable[tuple[str, str, int, str]]) -> list[Compared]:
        other = self.result["metrics_full"]
        rows = []
        for key, name, decimals, unit in numbers:
            ours, theirs = known(self.metrics[key]), known(other[key])
            gap = ""
            if ours is not None and theirs is not None:
                # Between the numbers as shown, so that the row adds up.
                apart = abs(round(ours, decimals) - round(theirs, decimals))
                gap = f"{apart:.{decimals}f}"
            rows.append(
                Compared(
                    f"{name} ({unit})" if unit else name,
                    _text(ours, decimals),
                    _text(theirs, decimals),
                    gap,
                )
            )
        return rows

    @property
    def also_compared(self) -> list[Compared]:
        """The smaller numbers from both methods, for the PDF."""
        return self._compare(ALSO_COMPARED)

    @property
    def speeds_disagree(self) -> bool:
        return bool(self.result.get("engine_implausible"))

    @property
    def contacts(self) -> list[Contact]:
        analysis = self.result["analysis_full"]
        if analysis is None or not analysis.fps:
            return []
        used = engine.used_contacts(analysis)
        rows = []
        for place, contact in enumerate(analysis.contacts):
            landed = contact.contact_frame
            landed = contact.frame if landed is None else landed
            left = contact.toe_off_frame
            rows.append(
                Contact(
                    foot={"L": "Left", "R": "Right"}.get(contact.leg, contact.leg),
                    landed=f"{landed / analysis.fps:.2f} s",
                    left="" if left is None else f"{left / analysis.fps:.2f} s",
                    lasted=(
                        "Not timed"
                        if contact.gct_ms is None
                        else f"{contact.gct_ms:.0f} ms"
                    ),
                    strike=(contact.strike_pattern or "unknown").capitalize(),
                    used=place in used,
                )
            )
        return rows

    @property
    def strike(self) -> str:
        return (self.result["strike_pattern_full"] or "unknown").capitalize()

    @property
    def refined(self) -> int:
        """Contacts whose landing and toe-off were both found precisely."""
        contacts = self.result["analysis_full"].contacts
        return sum(contact.detection_method == "refined" for contact in contacts)

    # ---- The small print ----

    @property
    def about_clip(self) -> list[tuple[str, str]]:
        result = self.result
        seen = result["preprocessing_full"] or result["preprocessing_fast"]
        size = result["resolution"]
        rows = [
            ("File", result["video_name"]),
            ("Filmed on", result["shooting_datetime"] or "Unknown"),
            ("Shoes", result["shoe_label"] or "Unknown"),
            (
                "Picture",
                (
                    f"{size['width']}x{size['height']}, {result['fps']:.0f} fps"
                    if size["width"] and size["height"]
                    else "Unknown"
                ),
            ),
            (
                "Running direction",
                {"LR": "To the right", "RL": "To the left"}.get(
                    seen.get("direction"), "Unknown"
                ),
            ),
            (
                "Confidence in the size measurement, from 0 to 1",
                _text(self.metrics.get("calibration_confidence"), 2),
            ),
            (
                "Torso length in the picture",
                (
                    f"{seen['torso_scale']:.0f} pixels"
                    if seen.get("torso_scale")
                    else "Unknown"
                ),
            ),
        ]
        if seen.get("total_frames") is not None:
            first, last = seen["presence_window_start"], seen["presence_window_end"]
            rows += [
                ("Frames analysed", _text(seen["total_frames"], 0)),
                ("Frames with the runner found", _text(seen["detected_frames"], 0)),
                ("Frames filled in", _text(seen["frames_with_fill"], 0)),
                (
                    "Runner in view",
                    (
                        "Unknown"
                        if first is None or last is None
                        else f"frames {first:.0f} to {last:.0f}"
                    ),
                ),
            ]
        return rows

    @property
    def about_runner(self) -> list[tuple[str, str]]:
        runner, predicted = self.runner, self._prediction
        rows = [
            ("Name", runner["name"]),
            ("Age", runner["age"]),
            ("Sex", runner["sex"]),
            ("Height", f"{runner['height_cm']:g} cm" if runner["height_cm"] else ""),
        ]
        for which, title in (("primary", "Main event"), ("secondary", "Second event")):
            event, best = runner[f"{which}_event"], runner[f"{which}_pb"]
            rows.append((title, f"{event}, {best}" if event and best else event))
        rows += [
            (
                f"Target {lane.name.lower()} pace",
                pace_predictor.format_pace_per_km(self._paces[lane.label]),
            )
            for lane in clips.LANES
            if lane.label in self._paces
        ]
        if predicted:
            rows += [
                ("Estimated VDOT", f"{predicted['vdot']:.0f}"),
                ("Estimated profile", predicted["profile"]),
                ("Confidence in these estimates", predicted["confidence"]),
            ]
        return [(name, str(value)) for name, value in rows if value]


# ---- Two or three clips together ----


class Point(NamedTuple):
    """One clip in a chart. Places are in the chart's own units."""

    key: str
    x: float
    y: float
    text: str
    name: str
    #: Above the dot, or below it where the clip before is in the way.
    label_y: float
    #: Which line under the chart its name goes on, for the same reason.
    row: int


class Chart(NamedTuple):
    """One number against speed, a dot for each clip."""

    title: str
    unit: str
    points: list[Point]
    line: str


#: The chart's size, and the box inside it where the dots go.
CHART_WIDTH, CHART_HEIGHT = 320, 210
_LEFT, _RIGHT, _TOP, _BOTTOM = 44, 276, 44, 128
_ROOM_FOR_A_LABEL = 92

COMPARED = (*MAIN, ("duty_factor", "Duty factor", 3, "", ""))


class Comparison:
    """Several clips side by side, all by StrideoNet.

    The second method's numbers stay out of it, even where it has run: the two
    methods differ, so mixing them would look like a change in the runner.
    """

    def __init__(self, runs: list[Run]) -> None:
        self.runs = runs

    @property
    def charts(self) -> list[Chart]:
        """The charts, or none when fewer than two clips have a speed."""
        found = []
        for key, name, decimals, unit, _meaning in COMPARED:
            values = sorted(
                (speed, value, place)
                for place, run in enumerate(self.runs)
                if (speed := known(run.metrics["velocity_kmh"])) is not None
                and (value := known(run.metrics[key])) is not None
            )
            if len(values) < 2:
                continue
            points: list[Point] = []
            across = _scale([speed for speed, _, _ in values], _LEFT, _RIGHT)
            up = _scale([value for _, value, _ in values], _BOTTOM, _TOP)
            for speed, value, place in values:
                x, y = across(speed), up(value)
                before = points[-1] if points else None
                close = before is not None and x - before.x < _ROOM_FOR_A_LABEL
                below = close and before is not None and before.label_y < before.y
                points.append(
                    Point(
                        self.runs[place].key,
                        x,
                        y,
                        f"{value:.{decimals}f}",
                        self.runs[place].name,
                        y + 28 if below else y - 16,
                        before.row + 1 if close and before is not None else 0,
                    )
                )
            line = " ".join(f"{point.x},{point.y}" for point in points)
            found.append(Chart(name, unit, points, line))
        return found

    @property
    def table(self) -> list[tuple[str, list[str]]]:
        """Each number's name, then its value in every clip."""
        rows = [
            ("Speed (km/h)", [run.speed_kmh or "Not measured" for run in self.runs])
        ]
        for key, name, decimals, unit, _meaning in COMPARED:
            title = f"{name} ({unit})" if unit else name
            rows.append((title, [_text(r.metrics[key], decimals) for r in self.runs]))
        return rows


def _scale(values: list[float], start: float, end: float) -> Callable[[float], float]:
    """Turns a value into a place, so that the values fill start to end."""
    low, high = min(values), max(values)

    def place(value: float) -> float:
        share = (value - low) / (high - low) if high > low else 0.5
        return round(start + share * (end - start), 1)

    return place


def together(runs: list[Run]) -> list[Run]:
    """Give clips of the same pace different names, for the tabs."""
    seen: dict[str, int] = {}
    for run in runs:
        seen[run.lane.key] = count = seen.get(run.lane.key, 0) + 1
        run.name = f"{run.lane.name} ({count})" if count > 1 else run.lane.name
    return runs


def _against(pace: float, target: float) -> str:
    """The clip's pace beside its target, both in seconds per kilometre."""
    gap = pace - target
    if abs(gap) < 3:
        return "You were on target."
    word = "faster" if gap < 0 else "slower"
    return f"You were {abs(gap):.0f} seconds per km {word} ({gap / target:+.1%})."

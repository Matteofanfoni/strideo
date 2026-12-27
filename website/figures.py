"""Every number the reading pages show, in one place.

An accuracy figure may only appear here with the row of our table of measured
results that it comes from. That table decides what Strideo may claim, and a
test checks the two agree.
"""

from __future__ import annotations

from typing import NamedTuple


class ContactError(NamedTuple):
    """The average error in ground contact time of one method."""

    label: str
    ms: float
    ledger_row: str

    @property
    def bar_percent(self) -> float:
        """Length of its bar, where 10 ms fills the width."""
        return round(self.ms * 10, 1)


#: On 45 clips of 5 runners, lowest error first.
CONTACT_ERRORS = (
    ContactError("Timing each foot in the video", 3.99, "A5"),
    ContactError("StrideoNet, the neural network", 7.57, "B15"),
    ContactError("Guessing from pace alone, no video", 7.67, "B15"),
    ContactError("Same number for every runner", 9.79, "B16"),
)

CLIPS = 45
RUNNERS = 5

#: Ledger rows B1 and B2: this must stand beside the 3.99 ms wherever it shows.
TUNED_CAVEAT = (
    "The top method was tuned on these same clips, so expect a larger error on "
    "a new runner."
)


class ExampleMetric(NamedTuple):
    """One of StrideoNet's numbers for the owner's public 800 m clip."""

    name: str
    value: float
    decimals: int
    unit: str
    meaning: str

    @property
    def text(self) -> str:
        """The value as it is shown."""
        return f"{self.value:.{self.decimals}f}"


#: The run the home page draws. An example of a result, not a target.
EXAMPLE_RUN = (
    ExampleMetric(
        "Cadence",
        197,
        0,
        "steps per minute",
        "How many steps you take. Each mark on the ground is one step.",
    ),
    ExampleMetric(
        "Ground contact",
        148,
        0,
        "milliseconds",
        "How long one foot stays on the track. Faster running usually means less.",
    ),
    ExampleMetric(
        "Stride length",
        4.64,
        2,
        "metres",
        "How far you travel from one landing to the next with the same foot.",
    ),
    ExampleMetric(
        "Vertical oscillation",
        9.1,
        1,
        "centimetres",
        "How much your body rises and falls with every step.",
    ),
)

"""How a clip differs from the setup Strideo's accuracy was measured on.

Every accuracy figure comes from one setup: 4K at 60 fps, a fixed tripod,
the runner 12.5 m away. Nothing measures how accuracy changes away from it,
so these are descriptions of the clip and never a reason to refuse one.

Pixel values are stated for a 4K frame (3840 px on its long side) whatever
the clip's own size, so they describe the framing and not the resolution.
"""

from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np

from src.preprocessing.runner_locator import PersonSample

#: The size of every clip behind the accuracy figures.
TESTED_LONG_SIDE = 3840
TESTED_SHORT_SIDE = 2160

#: Check names, as recorded by ``app/utils/usage_count.py``.
LOW_RESOLUTION = "low_resolution"
RUNNER_SMALL = "runner_small"
RUNNER_LARGE = "runner_large"
CAMERA_MOVEMENT = "camera_movement"

#: Runner heights (4K px) treated as the tested framing. The 50 annotated
#: clips span 372.9 to 455.6, from runners 163 to 186 cm tall at 12.5 m; about
#: 10% either side lets a shorter or taller runner (about 147 to 205 cm) stand
#: at the same spot without a warning. What was tested, not where accuracy
#: fails, which nothing measures.
RUNNER_HEIGHT_RANGE_PX = (336.0, 500.0)

#: Median background shift between sampled frames (4K px) above which the
#: camera counts as moving. All 50 annotated clips are still: medians reach
#: 0.57 and no single shift passes 1.22. A hand-followed clip reads over 100.
#: 5 px is about 2 cm at the runner. No annotated clip lies in between, so
#: where in that gap the limit sits is a judgement.
MAX_CAMERA_SHIFT_PX = 5.0

#: A box this close to the frame's side (px, decoded) is a runner still
#: entering or leaving, whose box is cut short.
_EDGE_PX = 4

#: Margin (px, decoded) around each person left out of the background, for
#: limbs and shadow outside the box.
_BOX_MARGIN_PX = 20

#: Fewest tracked background points that count as a reading.
_MIN_POINTS = 20


def resolution_differs(width: int, height: int) -> bool:
    """True when a ``width`` x ``height`` clip is smaller than 3840x2160,
    whichever way up it was filmed. False when the size could not be read."""
    if width <= 0 or height <= 0:
        return False
    long_side, short_side = max(width, height), min(width, height)
    return long_side < TESTED_LONG_SIDE or short_side < TESTED_SHORT_SIDE


def _to_4k(sample: PersonSample) -> float:
    """Factor from the sampled frame's pixels to those of a 4K frame."""
    return TESTED_LONG_SIDE / float(max(sample.frame.shape[:2]))


def runner_height_px(samples: List[PersonSample]) -> Optional[float]:
    """Median height of the runner's box over the sampled frames, in 4K
    pixels, or None when no frame shows a whole person.

    The runner is taken to be the tallest person in each frame. Boxes that
    touch the frame's left or right side are left out.
    """
    heights = []
    for sample in samples:
        frame_width = sample.frame.shape[1]
        whole = [
            box[3] - box[1]
            for box in sample.boxes
            if box[0] > _EDGE_PX and box[2] < frame_width - _EDGE_PX
        ]
        if whole:
            heights.append(max(whole) * _to_4k(sample))
    return float(np.median(heights)) if heights else None


def _background_mask(sample: PersonSample) -> np.ndarray:
    mask = np.full(sample.frame.shape[:2], 255, np.uint8)
    for x0, y0, x1, y1 in np.asarray(sample.boxes)[:, :4]:
        left, top = max(0, int(x0) - _BOX_MARGIN_PX), max(0, int(y0) - _BOX_MARGIN_PX)
        mask[top : int(y1) + _BOX_MARGIN_PX, left : int(x1) + _BOX_MARGIN_PX] = 0
    return mask


def camera_shifts_px(samples: List[PersonSample]) -> List[float]:
    """How far the background moved between each two neighbouring sampled
    frames, in 4K pixels.

    Corner points outside every person's box are tracked from one frame to
    the next (Lucas-Kanade optical flow), and the shift is the length of
    their median displacement. A pair with too little texture to track gives
    no entry, so an empty list means "not measured", not "still".
    """
    shifts = []
    grays = [cv2.cvtColor(s.frame, cv2.COLOR_BGR2GRAY) for s in samples]
    masks = [_background_mask(s) for s in samples]
    for i in range(len(samples) - 1):
        points = cv2.goodFeaturesToTrack(
            grays[i], maxCorners=400, qualityLevel=0.01, minDistance=12, mask=masks[i]
        )
        if points is None or len(points) < _MIN_POINTS:
            continue
        moved, status, _ = cv2.calcOpticalFlowPyrLK(  # type: ignore[call-overload]
            grays[i], grays[i + 1], points, None, winSize=(31, 31), maxLevel=4
        )
        start, end = points.reshape(-1, 2), moved.reshape(-1, 2)
        # Drop points lost, or that landed on a person in the next frame.
        col = np.clip(end[:, 0].astype(int), 0, grays[i].shape[1] - 1)
        row = np.clip(end[:, 1].astype(int), 0, grays[i].shape[0] - 1)
        kept = (status.ravel() == 1) & (masks[i + 1][row, col] > 0)
        if kept.sum() < _MIN_POINTS:
            continue
        shift = np.median(end[kept] - start[kept], axis=0)
        shifts.append(float(np.hypot(*shift)) * _to_4k(samples[i]))
    return shifts


def framing_differences(
    height_px: Optional[float], shifts_px: List[float]
) -> List[str]:
    """Names of the ways the framing differs from the tested setup, from
    ``runner_height_px`` and ``camera_shifts_px``. A reading that is missing
    fires nothing."""
    found = []
    low, high = RUNNER_HEIGHT_RANGE_PX
    if height_px is not None and height_px < low:
        found.append(RUNNER_SMALL)
    if height_px is not None and height_px > high:
        found.append(RUNNER_LARGE)
    # The median, so one knock of the tripod does not count as a moving camera.
    if shifts_px and float(np.median(shifts_px)) > MAX_CAMERA_SHIFT_PX:
        found.append(CAMERA_MOVEMENT)
    return found

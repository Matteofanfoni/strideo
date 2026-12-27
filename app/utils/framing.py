"""The upload page's check of runner size and camera movement.

Finding the runner takes several seconds a clip, so it runs behind the page
while the visitor picks pace and shoes. One clip at a time across the whole
process: the detector already uses every CPU it is allowed, and the sampled
frames of a long clip are held in memory.
"""

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from typing import List, Optional

from src.preprocessing.capture_checks import (
    CAMERA_MOVEMENT,
    camera_shifts_px,
    framing_differences,
    runner_height_px,
)
from src.preprocessing.runner_locator import sample_persons

logger = logging.getLogger(__name__)

#: Recorded in place of a result when the check failed or had not finished,
#: so such a clip is not counted as one with nothing to report.
UNMEASURED = "framing_unmeasured"

_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="framing")


def _measure(video_path: str) -> Optional[List[str]]:
    try:
        samples = sample_persons(video_path)
        return framing_differences(runner_height_px(samples), camera_shifts_px(samples))
    except Exception:  # noqa: BLE001 - a missing warning must not cost an upload
        logger.warning("framing check failed", exc_info=True)
        return None


def start_framing_check(video_path: str) -> "Future[Optional[List[str]]]":
    """Check a saved clip in the background. The result names what differs
    from the tested setup, or is None when the check failed."""
    return _POOL.submit(_measure, video_path)


def checks_to_record(
    checks: List[str], job: "Future[Optional[List[str]]]"
) -> List[str]:
    """``checks`` plus the framing check's own, for ``record_capture_checks``."""
    found = job.result() if job.done() and not job.cancelled() else None
    return checks + ([UNMEASURED] if found is None else found)


def camera_still(found: List[str]) -> bool:
    """True when ``checks_to_record``'s list says the camera was checked and
    did not move. A check that failed or had not finished is not a yes."""
    return UNMEASURED not in found and CAMERA_MOVEMENT not in found

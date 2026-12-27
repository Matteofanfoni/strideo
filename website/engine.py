"""The one door between the website and the analysis code.

Everything the site takes from ``app/`` and ``src/`` comes through here, so a
change on either side has one place to be met. The analysis modules are heavy
and load only when first needed.
"""

from __future__ import annotations

import sys
import threading
from concurrent.futures import Future
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Optional, Union, cast

_ROOT = Path(__file__).resolve().parent.parent
# The app's modules import each other by short names, from their own folder.
for _folder in (str(_ROOT), str(_ROOT / "app")):
    if _folder not in sys.path:
        sys.path.insert(0, _folder)

from src.utils import pace_predictor  # noqa: E402
from utils import (  # type: ignore[import-not-found]  # noqa: E402
    clarity,
    elite_reference,
    session_files,
    usage_count,
)

#: Stage name and share done, from 0 to 1.
Progress = Callable[[str, float], None]

#: ``run_fast_path`` stops here: the rest of its bar is for the clip's video.
FAST_PATH_ENDS = 0.90

#: Marks numbers whose oscillation is already corrected.
CORRECTED = "oscillation_display_corrected"

__all__ = ["elite_reference", "pace_predictor", "session_files"]


def _runner() -> ModuleType:
    import pipeline_runner  # type: ignore[import-not-found]

    return cast(ModuleType, pipeline_runner)


def get_ready() -> None:
    """Fetch and load what the first clip needs, while the pages already work."""

    def prepare() -> None:
        import preload  # type: ignore[import-not-found]  # noqa: F401

        _runner()

    threading.Thread(target=prepare, daemon=True).start()


def _framing() -> ModuleType:
    from utils import framing

    return cast(ModuleType, framing)


def max_frames() -> int:
    """The most frames one analysis reads."""
    return cast(int, _runner().MAX_PIPELINE_FRAMES)


def video_facts(path: Path) -> dict[str, Any]:
    """Size, frame rate, length and filming time of a saved clip.

    Returns:
        ``width``, ``height``, ``fps``, ``frames`` (0 when unreadable) and
        ``creation_time`` (text or None).
    """
    import cv2
    from src.preprocessing.frame_rate import probe_video_metadata

    facts: dict[str, Any] = dict(probe_video_metadata(str(path)))
    video = cv2.VideoCapture(str(path))
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    facts["frames"] = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(video.get(cv2.CAP_PROP_FPS))
    video.release()
    facts["width"] = width or facts["width"] or 0
    facts["height"] = height or facts["height"] or 0
    facts["fps"] = fps or facts["fps"] or 0.0
    return facts


def resolution_differs(width: int, height: int) -> bool:
    """True when the clip is smaller than the 4K the accuracy was measured on."""
    from src.preprocessing import capture_checks

    return capture_checks.resolution_differs(width, height)


def start_framing_check(path: Path) -> "Future[Optional[list[str]]]":
    """Measure the runner's size and the camera's movement in the background."""
    return cast(
        "Future[Optional[list[str]]]", _framing().start_framing_check(str(path))
    )


def camera_still(checks: list[str], job: "Future[Optional[list[str]]]") -> bool:
    """True when the camera was measured and did not move."""
    framing = _framing()
    return cast(bool, framing.camera_still(framing.checks_to_record(checks, job)))


def sole_cm(shoe_type: Optional[str]) -> float:
    """The shoe's sole height, which the height scale takes into account."""
    from src.preprocessing.calibration import SHOE_TYPES

    return float(SHOE_TYPES[shoe_type].sole_cm) if shoe_type else 2.5


def analyse(
    path: Path,
    *,
    height_cm: float,
    shoe_type: Optional[str],
    pace_level: str,
    progress: Progress,
) -> dict[str, Any]:
    """Run the analysis on one clip, exactly as the Streamlit app does.

    Returns:
        ``run_fast_path``'s result: metrics, diagnostics, what the player
        needs, and the second method's job when that runs automatically.
    """
    runner = _runner()
    return cast(
        dict[str, Any],
        runner.run_fast_path(
            str(path),
            runner_height_cm=height_cm,
            shoe_type=shoe_type,
            shoe_sole_cm=sole_cm(shoe_type),
            pace_level=pace_level,
            progress=progress,
            engine_auto=runner.engine_auto_enabled(),
        ),
    )


# ---- The results player, and the video to save ----


def player_video(overlay: dict[str, Any], progress: Callable[[float], None]) -> bytes:
    """The analysed part of the clip as an MP4, with nothing drawn on it."""
    from ui.scrubber import encode_player_video  # type: ignore[import-not-found]

    return cast(bytes, encode_player_video(overlay, progress=progress))


def annotated_video(result: dict[str, Any]) -> bytes:
    """The same video with the skeleton and StrideoNet's numbers drawn in."""
    from ui.scrubber import encode_annotated_video

    return cast(
        bytes,
        encode_annotated_video(
            result["player_video"],
            result["extraction_fast"],
            result["metrics_fast"],
            result["preprocessing_fast"],
        ),
    )


def player_data(result: dict[str, Any]) -> dict[str, Any]:
    """What the player draws: the body in every frame, and the contacts."""
    from ui.contact_player import build_payload  # type: ignore[import-not-found]

    analysis = result["analysis_full"]
    data: dict[str, Any] = build_payload(
        result["extraction_fast"],
        analysis.contacts if analysis else None,
        camera_still=result["camera_still"],
    )
    del data["note"]  # the page has its own words
    return data


# ---- The second method (the app calls it the deterministic kinematics engine) ----


def run_second_method(result: dict[str, Any], progress: Progress) -> None:
    """Run it on one clip and add what it finds to the clip's result."""
    from utils.engine_results import (  # type: ignore[import-not-found]
        apply_full_analysis,
    )

    analysis = _runner().run_full_analysis(
        result["video_path"],
        runner_height_cm=result["runner_info"]["height_cm"],
        shoe_type=result["shoe_type"],
        shoe_sole_cm=result["shoe_sole_cm"],
        progress=progress,
        extraction=result["extraction_fast"],
    )
    apply_full_analysis(result, analysis)


def take_in_second_method(result: dict[str, Any]) -> None:
    """Add the automatic run to the clip's result, once it has finished."""
    from utils.engine_results import absorb_engine_job

    absorb_engine_job(result)


def corrected_for_display(metrics: Optional[dict[str, Any]]) -> Any:
    """The second method's numbers from a saved file, on the scale we show.

    Files from before the correction hold the raw oscillation. ``CORRECTED``
    marks the others, which stay as they are.
    """
    from src.utils.vo_correction import correct_engine_metrics_for_display

    if metrics and not metrics.get("stride_length_m"):
        metrics = {**metrics, "stride_length_m": None}
    return correct_engine_metrics_for_display(metrics)


def second_method_pending(result: dict[str, Any]) -> bool:
    """True while the automatic run is going and still worth waiting for."""
    from utils.engine_results import engine_pending

    return cast(bool, engine_pending(result))


def used_contacts(analysis: Any) -> set[int]:
    """Places in ``analysis.contacts`` of those its averages are made from."""
    from src.utils.contact_filter import deployable_filter, presence_window

    window = presence_window(analysis.selected_landmarks)
    kept = {id(c) for c in deployable_filter(analysis.contacts, window)["kept"]}
    return {
        place
        for place, contact in enumerate(analysis.contacts)
        if id(contact) in kept and contact.gct_ms is not None
    }


def second_method_wait_s() -> Union[int, float]:
    """How long to wait for the second method before opening the results."""
    return cast(float, _runner().ENGINE_LANDING_WAIT_S)


# ---- Statistics. Each part is off until its setting on the server is on. ----


def clarity_id() -> Optional[str]:
    """Our project number at Microsoft Clarity, or None when it is off."""
    return cast(Optional[str], clarity.project_id())


def clean_campaign(tag: Any) -> str:
    """The ``?src=`` tag of one of our posts. Any other text becomes "other"."""
    return cast(str, usage_count.clean_tag(tag))


def count_analysis(
    path: Path,
    checks: list[str],
    framing: "Future[Optional[list[str]]]",
    campaign: Optional[str],
    worked: bool,
) -> None:
    """Add one clip to the anonymous counts the privacy policy describes.

    The clip's kind of frame rate and what differed from the tested setup are
    counted for every clip, the analysis itself only when it ``worked``.
    """
    usage_count.record_source_rate(str(path))
    usage_count.record_capture_checks(_framing().checks_to_record(checks, framing))
    if worked:
        usage_count.record_completed_analysis(campaign)

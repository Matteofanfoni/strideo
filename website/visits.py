"""One visitor's clips, analysis and results, and their deletion.

A visit starts when someone agrees to the consent text, so nothing can be sent
before that. It is known by a long random code that the browser keeps for that
tab only and sends with each request. There is no cookie, and no list of
visits to look through: without the code there is no way to a clip.

The privacy policy promises deletion within an hour of the last activity. A
visit's activity is the visitor's own requests, and ``_end_idle`` keeps the
promise by them. The files also live in the folder that
``app/utils/session_files.py`` sweeps, as a second guard. Work that is running
when a visit ends is thrown away as soon as it stops.

Visits are in this process's memory, so the site must run as one process with
several threads.
"""

from __future__ import annotations

import logging
import secrets
import shutil
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import IO, Any, Callable, Optional

from website import clips, engine
from website.engine import session_files

logger = logging.getLogger(__name__)

#: Analyses at once, for the whole site. Each one keeps several processor
#: cores and a few gigabytes of memory busy; the next visitor waits in line.
ANALYSES_AT_ONCE = 2
_POOL = ThreadPoolExecutor(ANALYSES_AT_ONCE, thread_name_prefix="analysis")

_CHUNK = 1024 * 1024

#: The analysis's names for its stages, and what the visitor reads. A stage
#: without a line here leaves the last one showing.
STAGES = {
    "Preparing video": "Preparing your video",
    "Locating the runner": "Finding the runner",
    "Pose estimation": "Following the body in every frame",
    "Running neural network": "Working out your numbers",
    "Building your video": "Building your video",
    # The second method's, when a visitor starts it on the Results page.
    "Loading RTMPose model": "Getting ready",
    "Starting the GPU": "Getting ready",
    "RTMPose pose estimation": "Following the hips and ankles",
}


class _Stopped(Exception):
    """The visit ended while its analysis was running."""


@dataclass
class Clip:
    """A clip a visitor has added to a lane."""

    lane: clips.Lane
    name: str
    path: Path
    inspection: clips.Inspection
    framing: "Future[Optional[list[str]]]"

    def notes(self) -> list[str]:
        """What to tell the visitor about this clip so far."""
        found = (self.framing.result() or []) if self.framing.done() else []
        return self.inspection.notes + [clips.FRAMING_NOTES[check] for check in found]


@dataclass
class Progress:
    """How far the analysis is. ``state`` is ``waiting``, ``running``,
    ``finished`` or ``failed`` (no clip gave a result)."""

    state: str = "waiting"
    stage: str = "Waiting for another analysis to finish"
    share: float = 0.0
    failed: list[str] = field(default_factory=list)

    @property
    def busy(self) -> bool:
        return self.state in ("waiting", "running")


class Visit:
    """Everything we hold about one visitor."""

    def __init__(self) -> None:
        self.code = secrets.token_urlsafe(32)
        # Its own random name, because paths can end up in a log and the code
        # must not.
        self.folder: Path = session_files.session_dir(secrets.token_hex(16))
        self.active = time.monotonic()
        self.lock = threading.Lock()
        self.ended = False
        self.clips: dict[str, Clip] = {}
        self.form: dict[str, Any] = {}
        self.shoes: dict[str, str] = {}
        self.progress: Optional[Progress] = None
        self.results: list[dict[str, Any]] = []
        #: The second method, for each lane where the visitor asked for it.
        self.second: dict[str, Progress] = {}
        self.jobs: list["Future[None]"] = []

    @property
    def busy(self) -> bool:
        return self.progress is not None and self.progress.busy

    def mark_active(self) -> None:
        """The visitor did something, so the hour starts again."""
        self.active = time.monotonic()
        session_files.mark_active(self.folder.name)

    def _in_line(self, work: Callable[..., None], *given: Any) -> None:
        self.jobs = [job for job in self.jobs if not job.done()]
        self.jobs.append(_POOL.submit(work, *given))

    def add_clip(self, lane: clips.Lane, name: str, body: IO[bytes], size: int) -> Clip:
        """Save a clip as it arrives, look at it, and put it in its lane.

        Raises:
            ClipProblem: The file cannot be used. Nothing of it is kept.
        """
        ending = clips.check_name(name)
        # Our own file name: the visitor's never reaches the disk.
        path = self.folder / f"{lane.key}-{secrets.token_hex(4)}{ending}"
        try:
            received = 0
            with path.open("wb") as file:
                while received < size and (part := body.read(_CHUNK)):
                    file.write(part)
                    received += len(part)
                    if self.ended:
                        raise clips.ClipProblem("This visit has ended.")
                    self.mark_active()
            if received < size:
                raise clips.ClipProblem("The upload stopped halfway. Try again.")
            inspection = clips.inspect(path)
            with self.lock:
                if self.ended:
                    raise clips.ClipProblem("This visit has ended.")
                if self.busy:  # the old clip may be the one being analysed
                    raise clips.ClipProblem("Wait until the analysis is done.")
                old = self.clips.get(lane.key)
                clip = Clip(
                    lane,
                    name[-120:],
                    path,
                    inspection,
                    engine.start_framing_check(path),
                )
                self.clips[lane.key] = clip
                self._drop_result(lane)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        if old:
            _delete(old)
        return clip

    def remove_clip(self, lane: clips.Lane) -> None:
        """Take a clip out of its lane, and delete its file and result at once."""
        with self.lock:
            clip = self.clips.pop(lane.key, None)
            self._drop_result(lane)
        if clip:
            _delete(clip)

    def _drop_result(self, lane: clips.Lane) -> None:
        self.results = [r for r in self.results if r["pace_level"] != lane.key]

    def start(
        self,
        runner: dict[str, Any],
        form: dict[str, Any],
        shoes: dict[str, str],
        campaign: Optional[str] = None,
    ) -> bool:
        """Put this visit's clips in line for analysis.

        ``form`` is what the visitor typed, kept to fill the page again.
        ``campaign`` is the tag of the post they came from, for the count.

        Returns:
            False when an analysis is already going.
        """
        with self.lock:
            if self.busy or self.ended:
                return False
            self.form, self.shoes = form, shoes
            self.progress = Progress()
            self.results = []
            work = [clip for lane in clips.LANES if (clip := self.clips.get(lane.key))]
        self._in_line(self._analyse, self.progress, work, runner, dict(shoes), campaign)
        return True

    def _analyse(
        self,
        progress: Progress,
        work: list[Clip],
        runner: dict[str, Any],
        shoes: dict[str, str],
        campaign: Optional[str],
    ) -> None:
        results = []
        try:
            for number, clip in enumerate(work):

                def report(stage: str, share: float, _n: int = number) -> None:
                    if self.ended:
                        raise _Stopped
                    progress.stage = _said(stage, progress.stage)
                    progress.share = (_n + share) / len(work)

                report("Preparing video", 0.0)
                progress.state = "running"
                try:
                    result = analyse_clip(clip, runner, shoes[clip.lane.key], report)
                except _Stopped:
                    raise
                except (
                    Exception
                ) as error:  # noqa: BLE001 - one bad clip, not the others
                    _log("analysis failed", error)
                    progress.failed.append(clip.lane.name)
                    _count(clip, campaign, worked=False)
                    continue
                results.append(result)
                _count(clip, campaign, worked=True)
            self._wait_for_second_method(progress, results)
            with self.lock:
                if self.ended:
                    raise _Stopped
                self.results, self.second = results, {}
            progress.share = 1.0
            progress.state = "finished" if results else "failed"
        except _Stopped:
            progress.state = "failed"
        except Exception as error:  # noqa: BLE001 - the page must hear about it
            _log("analysis stopped", error)
            progress.state = "failed"

    def _wait_for_second_method(
        self, progress: Progress, results: list[dict[str, Any]]
    ) -> None:
        """Give it a little longer, so the results usually open complete."""
        jobs = [job for result in results if (job := result["engine_job"])]
        if all(job.finished for job in jobs):
            return
        progress.stage = "Finishing the second method"
        deadline = time.monotonic() + engine.second_method_wait_s()
        for job in jobs:
            job.wait(max(0.0, deadline - time.monotonic()))

    def result(self, lane: clips.Lane) -> Optional[dict[str, Any]]:
        """This lane's result, with the second method's if that has finished."""
        with self.lock:
            for result in self.results:
                if result["pace_level"] == lane.key:
                    engine.take_in_second_method(result)
                    return result
        return None

    def start_second(self, lane: clips.Lane) -> bool:
        """Put the second method in line for one clip.

        Returns:
            False when there is nothing to run it on, or it is running or done.
        """
        result = self.result(lane)
        with self.lock:
            going = self.second.get(lane.key)
            if (
                result is None
                or result["metrics_full"]
                or (going and going.busy)
                or engine.second_method_pending(result)
            ):
                return False
            progress = self.second[lane.key] = Progress()
        self._in_line(self._run_second, progress, result)
        return True

    def _run_second(self, progress: Progress, result: dict[str, Any]) -> None:
        def report(stage: str, share: float) -> None:
            if self.ended:
                raise _Stopped
            progress.stage = _said(stage, progress.stage)
            progress.share = min(share, 1.0)

        try:
            report("Loading RTMPose model", 0.0)
            progress.state = "running"
            engine.run_second_method(result, report)
            progress.state = "finished"
        except _Stopped:
            progress.state = "failed"
        except Exception as error:  # noqa: BLE001 - the page must hear about it
            _log("second method failed", error)
            progress.state = "failed"

    def end(self) -> None:
        """Forget this visit and delete its files now."""
        with self.lock:
            self.ended = True
            for job in self.jobs:  # one still in line would hold the clip
                job.cancel()
            for clip in self.clips.values():
                clip.framing.cancel()
            self.clips.clear()
            self.results = []
            self.form, self.shoes = {}, {}
        shutil.rmtree(self.folder, ignore_errors=True)


def _said(stage: str, otherwise: str) -> str:
    """A stage in the visitor's words. The analysis adds "…" and a count."""
    return STAGES.get(stage.split("…")[0], otherwise)


def _log(what: str, error: Exception) -> None:
    """Log where something went wrong, without the error's own words.

    Those can hold what ffmpeg printed about the clip, and a phone writes the
    place it was filmed into the file.
    """
    steps = traceback.extract_tb(error.__traceback__)[-4:]
    where = " < ".join(f"{Path(s.filename).name}:{s.lineno}" for s in reversed(steps))
    logger.error("%s: %s at %s", what, type(error).__name__, where)


def _count(clip: Clip, campaign: Optional[str], worked: bool) -> None:
    try:
        engine.count_analysis(
            clip.path, clip.inspection.checks, clip.framing, campaign, worked
        )
    except Exception as error:  # noqa: BLE001 - counting must never cost a result
        _log("clip not counted", error)


def _delete(clip: Clip) -> None:
    clip.framing.cancel()
    # The analysis can leave a 60 fps copy beside the clip, named after it.
    for path in clip.path.parent.glob(f"{clip.path.stem}*"):
        path.unlink(missing_ok=True)


def analyse_clip(
    clip: Clip, runner: dict[str, Any], shoe_name: str, progress: engine.Progress
) -> dict[str, Any]:
    """Analyse one clip and build its result.

    The keys are the Streamlit app's (``app/pages/upload.py``), so the code
    that reads a result, saves it and prints it can be shared.
    """
    shoe = clips.SHOE[shoe_name]
    facts = clip.inspection.facts
    found = engine.analyse(
        clip.path,
        height_cm=runner["height_cm"],
        shoe_type=shoe.shoe_type,
        pace_level=clip.lane.key,
        progress=progress,
    )
    try:
        video = engine.player_video(
            found["overlay"],
            lambda share: progress(
                "Building your video",
                engine.FAST_PATH_ENDS + (1 - engine.FAST_PATH_ENDS) * share,
            ),
        )
    except _Stopped:
        raise
    except Exception as error:  # noqa: BLE001 - the numbers do not need the video
        _log("no video for the player", error)
        video = None
    return {
        "video_name": clip.name,
        "video_path": str(clip.path),
        "pace_label": clip.lane.label,
        "pace_level": clip.lane.key,
        "shoe_label": shoe.name,
        "shoe_type": shoe.shoe_type,
        "shoe_sole_cm": engine.sole_cm(shoe.shoe_type),
        "footwear_category": shoe.footwear_category,
        "shooting_datetime": clips.filming_date(facts),
        "runner_info": runner,
        "resolution": {"width": facts["width"], "height": facts["height"]},
        "fps": facts["fps"],
        "metrics_fast": found["metrics"],
        "metrics_error": None,
        "preprocessing_fast": found["preprocessing"],
        # The analysed frames as an MP4, with nothing drawn on them.
        "player_video": video,
        "camera_still": engine.camera_still(clip.inspection.checks, clip.framing),
        "extraction_fast": found["extraction"],
        # The second method, still running or done. None when it is off.
        "engine_job": found["engine_job"],
        "metrics_full": None,
        "preprocessing_full": None,
        "strike_pattern_full": None,
        "analysis_full": None,
        "success": True,
    }


# ---- All the visits ----

_visits: dict[str, Visit] = {}


def begin() -> Visit:
    """Start a visit. Only called once the visitor has agreed."""
    visit = Visit()
    _visits[visit.code] = visit
    return visit


def find(code: Optional[str]) -> Optional[Visit]:
    """The visit with this code, marked as active, or None if it is over."""
    visit = _visits.get(code or "")
    if visit is None or not visit.folder.is_dir():
        return None
    visit.mark_active()
    return visit


def end(visit: Visit) -> None:
    """End a visit and delete everything it held."""
    _visits.pop(visit.code, None)
    visit.end()


def _forget_swept() -> None:
    """After a sweep: drop from memory every visit whose folder is gone."""
    for visit in list(_visits.values()):
        if not visit.folder.is_dir():
            end(visit)


def _end_idle() -> None:
    """End every visit whose visitor has not been heard from for an hour."""
    oldest = time.monotonic() - session_files.SESSION_MAX_IDLE_S
    for visit in list(_visits.values()):
        if visit.active < oldest:
            end(visit)


def _end_idle_for_ever() -> None:
    while True:
        time.sleep(session_files.SWEEP_INTERVAL_S)
        try:
            _end_idle()
        except Exception as error:  # noqa: BLE001 - this must go on
            _log("idle visits not ended", error)


@lru_cache(maxsize=None)
def _start_watch() -> None:
    threading.Thread(target=_end_idle_for_ever, daemon=True).start()


def keep_the_hour() -> None:
    """Start deleting visits that have been idle, whether or not anyone comes."""
    _start_watch()
    session_files.register_on_removed(_forget_swept)
    session_files.sweep_idle_sessions(force=True)
    session_files.start_sweeper()

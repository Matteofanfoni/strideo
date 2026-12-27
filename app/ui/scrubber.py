"""The two videos made from an analysed clip, for the Results page.

* the **player video**, encoded with every upload: the analysed frames with
  nothing drawn on them. ``ui/contact_player.py`` draws the overlay over it in
  the browser, and the page plays it as it is if the player cannot run;
* the **annotated video**, made only when someone clicks "Save video": the
  skeleton and StrideoNet's metrics baked in, with the SAME helpers as the QA
  video (``src/preprocessing/visualisation.py``). It is drawn onto the player
  video, not the upload: that is already in memory and four times smaller, and
  the upload's own file is deleted once the visitor has been idle.

Frame ``t`` of either file is pose frame ``t``. Frames are streamed, never
held, and nothing here outlives the call. Pure and widget-free.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, List, Optional

import cv2
import numpy as np

# Project root on sys.path so ``src.`` resolves when imported from a page.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.preprocessing.visualisation import (  # noqa: E402
    draw_contact_markers,
    draw_metrics_hud,
    draw_skeleton,
    scale_landmarks,
)

VIDEO_MAX_H = 720
#: Short side of the player video. The player zooms in on the runner, showing
#: about 40% of the frame's height, so 720 would be visibly soft there, and 1440
#: costs noticeably more upload time.
PLAYER_SHORT_SIDE = 1080


def iter_frames(
    cfr_path: str,
    skip_rate: int,
    start_frame: int = 0,
    n_frames: Optional[int] = None,
) -> Iterator[np.ndarray]:
    """Yield the clip's analysed frames, full size, in order.

    The ``t``-th frame yielded aligns with pose frame ``t`` because we start at
    the pipeline's ``start_frame`` and keep every ``skip_rate``-th source
    frame, matching its sampling. ``n_frames`` stops the decode once the pose
    frames are covered, since the clip may be an uncut upload far longer than
    the analysed window.
    """
    cap = cv2.VideoCapture(cfr_path)
    try:
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        idx = kept = 0
        while n_frames is None or kept < n_frames:
            ok, frame = cap.read()
            if not ok:
                return
            if idx % skip_rate == 0:
                kept += 1
                yield frame
            idx += 1
    finally:
        cap.release()


def _shrink(frame: np.ndarray, ratio: float) -> np.ndarray:
    """``frame`` scaled down by ``ratio``, or itself when it is small enough."""
    if ratio >= 1.0:
        return frame
    h, w = frame.shape[:2]
    size = (max(1, round(w * ratio)), max(1, round(h * ratio)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


class _H264Writer:
    """Pipes BGR frames to ffmpeg and returns the finished MP4's bytes.

    libx264 through ffmpeg, NOT ``cv2.VideoWriter('avc1')``, which is absent in
    ``opencv-python-headless`` on headless Linux. ``yuv420p`` + ``faststart``
    make the file stream in the browser.
    """

    def __init__(self, fps: float, options: List[str]) -> None:
        self._fps = fps
        self._options = options
        self._proc: Optional[subprocess.Popen] = None
        self._size = (0, 0)
        fd, self._path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)

    def _open(self, frame: np.ndarray) -> subprocess.Popen:
        # libx264 + yuv420p needs even dimensions; crop the odd edge if any.
        h, w = frame.shape[:2]
        self._size = (w - w % 2, h - h % 2)
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24"]
        cmd += ["-s", f"{self._size[0]}x{self._size[1]}", "-r", f"{self._fps:.4f}"]
        cmd += ["-i", "-", "-an", "-c:v", "libx264", *self._options]
        cmd += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", self._path]
        return subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        if self._proc is None:
            self._proc = self._open(frame)
        assert self._proc.stdin is not None
        w, h = self._size
        self._proc.stdin.write(frame[:h, :w].tobytes())

    def finish(self) -> bytes:
        if self._proc is None:
            raise RuntimeError("No frames available to encode.")
        _, err = self._proc.communicate()
        if self._proc.returncode != 0:
            raise RuntimeError(
                "ffmpeg encode failed: " + err.decode("utf-8", "replace")[-500:]
            )
        return Path(self._path).read_bytes()

    def close(self) -> None:
        """Stop ffmpeg if it is still running, and delete the temp file."""
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait()
            for pipe in (self._proc.stdin, self._proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
        try:
            os.unlink(self._path)
        except OSError:
            pass


def _draw_overlays(
    frame: np.ndarray,
    analysis,
    t: int,
    show_skel: bool,
    show_marks: bool,
    show_labels: bool,
    label_scale: float = 0.5,
) -> np.ndarray:
    """Draw the selected overlays onto ``frame`` (in place) for pose frame ``t``.

    Landmarks are stored in source pixels; they are scaled to ``frame``'s width
    so this works at any display/encode resolution. Returns the scaled
    landmarks (used by the zoom crop).
    """
    ratio = frame.shape[1] / float(analysis.frame_width)
    lm = scale_landmarks(analysis.selected_landmarks[t], ratio)
    if show_skel:
        draw_skeleton(frame, lm, analysis.selected_visibilities[t])
    if show_marks:
        draw_contact_markers(
            frame,
            t,
            lm,
            analysis.contacts,
            label_scale=label_scale,
            draw_labels=show_labels,
        )
    return lm


def _hud_lines(metrics: dict, preprocessing: Optional[dict]) -> List[str]:
    """The metrics box baked into the annotated video.

    The set matches ``scripts/render_strideonet_hero_overlay.py``'s Home-page
    hero HUD (user feedback: this video's HUD was missing fields the Home
    page's own overlay shows).
    """
    lines = [
        "StrideoNet result",
        # Same precision as the Results page and PDF: the reference resolves
        # to one frame (16.7 ms), so a tenth of a millisecond is false detail.
        f"Cadence  : {metrics['cadence_spm']:.0f} spm",
        f"GCT      : {metrics['gct_ms']:.0f} ms",
        f"Stride   : {metrics['stride_length_m']:.2f} m",
        f"Osc      : {metrics['oscillation_cm']:.1f} cm "
        f"({metrics['oscillation_leg_ratio']:.3f}x leg)",
        f"Velocity : {metrics['velocity_ms']:.2f} m/s "
        f"({metrics['pace_per_km']}/km)",
        f"Flight   : {metrics['flight_time_ms']:.0f} ms   "
        f"Duty: {metrics['duty_factor']:.3f}",
        f"VO ratio : {metrics['vertical_oscillation_ratio']:.1f} %",
        f"Cal      : conf={metrics['calibration_confidence']:.2f}",
    ]
    if preprocessing is not None and preprocessing.get("detection_rate") is not None:
        lines.append(f"Detect   : {preprocessing['detection_rate']:.1f} %")
    return lines


def encode_player_video(
    overlay: dict, progress: Optional[Callable[[float], None]] = None
) -> bytes:
    """Encode the analysed frames, undrawn, at up to 1080p.

    Raises on failure (missing clip file, ffmpeg error); the caller decides how
    to surface that, since "no video" shouldn't fail the whole analysis.

    Args:
        overlay: the ``overlay`` dict from ``pipeline_runner.run_fast_path``.
        progress: called with a 0-1 fraction per frame, so ``upload.py`` can
            walk its progress bar through this step.
    """
    cfr_path = overlay["cfr_path"]
    if not os.path.exists(cfr_path):
        raise FileNotFoundError(f"Processed clip no longer available: {cfr_path}")
    total = len(overlay["selected_landmarks"])
    # A keyframe every sixth of a second, and no B-frames, so a jump to a
    # contact decodes only a few frames.
    options = ["-preset", "veryfast", "-crf", "27", "-g", "10", "-bf", "0"]
    writer = _H264Writer(float(overlay["fps"]), options)
    try:
        frames = iter_frames(
            cfr_path,
            int(overlay["skip_rate"]),
            int(overlay.get("start_frame", 0)),
            total,
        )
        for t, frame in enumerate(frames):
            writer.write(_shrink(frame, PLAYER_SHORT_SIDE / min(frame.shape[:2])))
            if progress is not None:
                progress((t + 1) / total)
        return writer.finish()
    finally:
        writer.close()


def encode_annotated_video(
    player_video: bytes,
    extraction: Any,
    metrics: dict,
    preprocessing: Optional[dict] = None,
) -> bytes:
    """Bake the skeleton and StrideoNet's metrics onto the player video.

    No contact markers: contacts are the deterministic kinematics engine's, and
    StrideoNet does not detect them.

    Args:
        player_video: what ``encode_player_video`` returned for this clip.
        extraction: the clip's ``BlazePoseExtraction``.
        metrics: the fast-path ``metrics`` dict, for the baked-in HUD text.
        preprocessing: the fast-path ``preprocessing`` dict, for detection
            rate. Optional: the HUD drops that one line without it.
    """
    analysis = SimpleNamespace(
        selected_landmarks=extraction.selected_landmarks,
        selected_visibilities=extraction.selected_visibilities,
        frame_width=extraction.res_w,
    )
    hud = _hud_lines(metrics, preprocessing)
    writer = _H264Writer(float(extraction.fps), ["-preset", "fast"])
    fd, source = tempfile.mkstemp(suffix=".mp4")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(player_video)
        total = len(analysis.selected_landmarks)
        for t, frame in enumerate(iter_frames(source, 1, 0, total)):
            frame = _shrink(frame, VIDEO_MAX_H / frame.shape[0])
            _draw_overlays(frame, analysis, t, True, False, False)
            # ~2x the line count of the original 5-line HUD, so a smaller font.
            draw_metrics_hud(frame, hud, font_scale=0.72)
            writer.write(frame)
        return writer.finish()
    finally:
        writer.close()
        os.unlink(source)

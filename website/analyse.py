"""What the Analyse and Results pages' scripts ask for (``static/js/visit.js``).

Every request except the first carries the visit's code in a header. A page on
another site cannot send that header, so nobody can act for a visitor.
"""

from __future__ import annotations

from typing import Any, Union
from urllib.parse import unquote

from flask import Blueprint, Response, abort, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from website import clips, engine, report, results, runner_form, saved, visits

bp = Blueprint("analyse", __name__)

CODE_HEADER = "X-Strideo-Visit"
NAME_HEADER = "X-File-Name"

Answer = Union[Response, tuple[Response, int]]


def _problem(message: str, status: int = 400) -> tuple[Response, int]:
    return jsonify(problem=message), status


def _visit() -> visits.Visit:
    visit = visits.find(request.headers.get(CODE_HEADER))
    if visit is None:
        abort(410)
    return visit


def _lane(key: str) -> clips.Lane:
    if key not in clips.LANE:
        abort(404)
    return clips.LANE[key]


def _json() -> dict[str, Any]:
    request.max_content_length = 20_000
    sent = request.get_json(silent=True)
    return sent if isinstance(sent, dict) else {}


@bp.after_request
def _keep_no_copy(response: Response) -> Response:
    response.headers["Cache-Control"] = "no-store"
    return response


@bp.errorhandler(410)
def _over(_error: HTTPException) -> tuple[Response, int]:
    return _problem(
        "Your clips were deleted because this page was idle for an hour. "
        "Add them again.",
        410,
    )


@bp.errorhandler(413)
def _too_big(_error: HTTPException) -> tuple[Response, int]:
    if request.path.startswith("/results"):
        return _problem("That file is too big to be a Strideo results file.", 413)
    return _problem(
        f"That clip is over {clips.MAX_MEGABYTES} MB. Trim it to 5 seconds or less.",
        413,
    )


@bp.post("/analyse/visit")
def begin() -> Answer:
    """The visitor ticked the consent box: only now can a clip be sent."""
    if _json().get("agreed") is not True:
        return _problem("Tick the box to agree first.")
    return jsonify(code=visits.begin().code)


@bp.get("/analyse/visit")
def show() -> Response:
    visit = _visit()
    return jsonify(
        clips={
            key: {
                "name": clip.name,
                "notes": clip.notes(),
                "checking": not clip.framing.done(),
            }
            for key, clip in list(visit.clips.items())
        },
        form=visit.form,
        shoes=visit.shoes,
        busy=visit.busy,
        results=bool(visit.results),
    )


@bp.delete("/analyse/visit")
def finish() -> Response:
    """The visitor took their agreement back, so everything goes now."""
    visits.end(_visit())
    return jsonify()


@bp.put("/analyse/clips/<key>")
def add_clip(key: str) -> Answer:
    """Receive one clip. The body of the request is the file itself."""
    visit, lane = _visit(), _lane(key)
    if visit.busy:
        return _problem("Wait until the analysis is done.", 409)
    size = request.content_length or 0
    if size > clips.MAX_BYTES:
        abort(413)
    request.max_content_length = clips.MAX_BYTES
    try:
        name = unquote(request.headers.get(NAME_HEADER, ""))
        visit.add_clip(lane, name, request.stream, size)
    except clips.ClipProblem as problem:
        return _problem(str(problem))
    return show()


@bp.delete("/analyse/clips/<key>")
def remove_clip(key: str) -> Answer:
    visit = _visit()
    if visit.busy:
        return _problem("Wait until the analysis is done.", 409)
    visit.remove_clip(_lane(key))
    return show()


@bp.post("/analyse/paces")
def paces() -> Response:
    """Paces to aim for. Needs no visit: nothing sent here is kept."""
    prediction, problems = runner_form.target_paces(_json())
    return jsonify(
        paces=prediction
        and {
            lane.key: runner_form.pace_text(prediction, lane.label)
            for lane in clips.LANES
        },
        problems=problems,
    )


@bp.post("/analyse/start")
def start() -> Answer:
    visit, sent = _visit(), _json()
    form, shoes = sent.get("form"), sent.get("shoes")
    form = form if isinstance(form, dict) else {}
    shoes = shoes if isinstance(shoes, dict) else {}
    if not visit.clips:
        return _problem("Add a clip to at least one lane.")
    for key, clip in visit.clips.items():
        if shoes.get(key) not in clips.SHOE:
            return _problem(f"Choose the shoes for the {clip.lane.name} clip.")
    try:
        runner = runner_form.read(form)
    except runner_form.FormProblem as problem:
        return _problem(str(problem))
    typed = {str(key)[:20]: str(value or "")[:80] for key, value in form.items()}
    chosen = {key: shoes[key] for key in visit.clips}
    if not visit.start(runner, typed, chosen, sent.get("campaign")):
        return _problem("Your analysis is already running.", 409)
    return jsonify()


@bp.get("/analyse/progress")
def progress() -> Response:
    now = _visit().progress or visits.Progress(state="failed")
    return jsonify(state=now.state, stage=now.stage, share=now.share, failed=now.failed)


@bp.get("/results/content")
def results_content() -> str:
    """This visitor's results, which the Results page puts in place."""
    visit = _visit()
    if not visit.results:
        abort(404)
    return _results_page(_runs(visit), visit.progress.failed if visit.progress else [])


def _results_page(runs: list[results.Run], failed: list[str]) -> str:
    return render_template(
        "results_content.html",
        runs=runs,
        comparison=results.Comparison(runs) if len(runs) > 1 else None,
        failed=failed,
        all_lanes=clips.LANES,
        words=results,
    )


def _runs(visit: visits.Visit) -> list[results.Run]:
    return [
        results.Run(result, visit.second.get(lane.key))
        for lane in clips.LANES
        if (result := visit.result(lane))
    ]


def _result(key: str) -> dict[str, Any]:
    result = _visit().result(_lane(key))
    if result is None:
        abort(404)
    return result


@bp.get("/results/second")
def second_state() -> Response:
    """How the second method is doing on each clip."""
    return jsonify(
        {
            run.lane.key: {
                "state": run.second_state,
                "stage": run.progress.stage if run.progress else "",
                "share": run.progress.share if run.progress else 0,
            }
            for run in _runs(_visit())
        }
    )


@bp.post("/results/<key>/second")
def start_second(key: str) -> Answer:
    """The visitor asked for the second method on this clip."""
    if not _visit().start_second(_lane(key)):
        return _problem("The second method is already running or done.", 409)
    return jsonify()


@bp.get("/results/<key>/player")
def player(key: str) -> Response:
    return jsonify(engine.player_data(_result(key)))


@bp.get("/results/<key>/video")
def video(key: str) -> Response:
    """The clip, plain for the player or with everything drawn in to save."""
    result = _result(key)
    if not result["player_video"]:
        abort(404)
    drawn = request.args.get("drawn")
    data = engine.annotated_video(result) if drawn else result["player_video"]
    return Response(data, mimetype="video/mp4")


# ---- Results to keep, and results from a file ----


def _pdf(runs: list[results.Run]) -> Response:
    return Response(report.make(runs), mimetype="application/pdf")


@bp.get("/results/report")
def results_report() -> Response:
    """This visitor's results as a PDF."""
    runs = _runs(_visit())
    if not runs:
        abort(404)
    return _pdf(runs)


@bp.get("/results/file")
def results_file() -> Response:
    """This visitor's results as a file that this page can open again."""
    found = [run.result for run in _runs(_visit())]
    if not found:
        abort(404)
    return Response(saved.write(found), mimetype="application/json")


def _sent_file() -> list[results.Run]:
    request.max_content_length = saved.MAX_BYTES
    return results.together(saved.read(request.get_data()))


@bp.errorhandler(saved.FileProblem)
def _bad_file(problem: saved.FileProblem) -> tuple[Response, int]:
    return _problem(str(problem))


# These two need no visit: the file is read, answered, and not kept.
@bp.post("/results/open")
def open_file() -> str:
    """Show the results in a file that the visitor saved before."""
    return _results_page(_sent_file(), [])


@bp.post("/results/open/report")
def open_file_report() -> Response:
    return _pdf(_sent_file())

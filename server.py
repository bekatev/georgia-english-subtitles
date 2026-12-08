"""Local app: Georgian video in, English subtitles out."""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import re
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote, urlparse

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

import pipeline
from pipeline import (
    JOBS,
    PipelineError,
    VIDEO_EXTS,
    AUDIO_EXTS,
    burn_subtitles,
    clean_text,
    clock,
    cues_hash,
    cues_to_srt,
    download_url,
    ensure_video,
    extract_audio,
    model_cached,
    probe,
    repetitive,
    sanitize_cues,
    speakable,
    safe_slug,
    segments_to_cues,
    transcribe_georgian,
    translate_lines,
    translator_cached,
    write_ass,
)

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
PREVIEW_EXTS = {".mp4", ".m4v", ".mov", ".webm"}
MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("targmani")

LOCK = threading.Lock()
QUEUE: queue.Queue[tuple[str, str]] = queue.Queue()


def job_path(job_id: str) -> Path:
    return JOBS / job_id / "job.json"


def job_dir(job_id: str) -> Path:
    return JOBS / job_id


def read_job(job_id: str) -> dict:
    path = job_path(job_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="That video is no longer on this Mac.")
    return json.loads(path.read_text(encoding="utf-8"))


def write_job(job: dict) -> None:
    path = job_path(job["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def update_job(job_id: str, **fields) -> dict:
    with LOCK:
        job = read_job(job_id)
        job.update(fields)
        if "cues" in fields:
            job["cues_hash"] = cues_hash(job["cues"])
        write_job(job)
        return job


def original_file(folder: Path) -> Path | None:
    matches = [
        path
        for path in folder.glob("source.*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTS | AUDIO_EXTS and ".part" not in path.name
    ]
    return matches[0] if matches else None


def media_file(job: dict) -> Path | None:
    name = job.get("media") or ""
    if not name:
        return None
    path = job_dir(job["id"]) / name
    if path.exists() and path.is_file():
        return path
    return None


def view(job: dict, *, full: bool = True) -> dict:
    folder = job_dir(job["id"])
    media = media_file(job)
    burned = folder / "burned.mp4"
    fresh = bool(job.get("burn_hash") and job.get("burn_hash") == job.get("cues_hash") and burned.exists())
    payload = {
        "id": job["id"],
        "status": job["status"],
        "stage": job["stage"],
        "progress": job["progress"],
        "title": job["title"],
        "model": job["model"],
        "duration": job["duration"],
        "error": job.get("error"),
        "created": job["created"],
        "cues_hash": job.get("cues_hash") or "",
        "burned": fresh,
        "can_preview": bool(media and media.suffix.lower() in PREVIEW_EXTS),
        "can_retry": job["status"] == "error" and original_file(folder) is not None,
    }
    if full:
        payload["cues"] = job.get("cues") or []
    return payload


def check_id(job_id: str) -> None:
    if not re.fullmatch(r"[a-f0-9]{12}", job_id):
        raise HTTPException(status_code=404, detail="That video is no longer on this Mac.")


def enqueue(job_id: str, kind: str) -> None:
    QUEUE.put((job_id, kind))


def fail_job(job_id: str, kind: str, message: str) -> None:
    try:
        if kind == "render":
            update_job(
                job_id,
                status="review",
                error=message,
                stage="The video was not baked. You can try again.",
                progress=1,
            )
        else:
            update_job(job_id, status="error", error=message, stage="Stopped", progress=1)
    except HTTPException:
        log.warning("could not record failure for %s", job_id)


def run_transcribe(job_id: str) -> None:
    pipeline.ensure_tools()
    job = update_job(job_id, status="running", error=None, progress=0.02, stage="Getting the video")
    folder = job_dir(job_id)
    source = original_file(folder)
    if source is None and job.get("source_kind") == "url":
        def on_download(fraction: float) -> None:
            update_job(
                job_id,
                progress=0.02 + 0.12 * fraction,
                stage="Downloading the video",
            )

        source, title = download_url(job["url"], folder, on_download)
        update_job(job_id, title=title or job["title"])
    elif source is None:
        raise PipelineError("The video file is missing. Add it again.")

    info = probe(source)
    if not info["has_audio"] and not info["has_video"]:
        raise PipelineError("This file has no picture and no audio.")
    if not info["has_audio"]:
        raise PipelineError("This video has no audio track to listen to.")

    update_job(job_id, progress=0.16, stage="Preparing the audio")
    if info["has_video"]:
        media = source
        width, height, rotation = info["width"], info["height"], info["rotation"]
    else:
        media = folder / "video.mp4"
        ensure_video(source, media, info)
        pictured = probe(media)
        width, height, rotation = pictured["width"], pictured["height"], 0

    wav_path = folder / "audio.wav"
    extract_audio(media, wav_path)
    heard = probe(wav_path)
    duration = heard["duration"] or info["duration"]
    if duration < 0.3:
        raise PipelineError("The audio is too short to subtitle.")
    if pipeline.is_hosted() and duration > 180:
        raise PipelineError("The live site takes clips up to 3 minutes.")
    if pipeline.is_hosted() and source.stat().st_size > 80 * 1024 * 1024:
        raise PipelineError("That file is too large for the live site.")

    update_job(
        job_id,
        media=media.name,
        duration=round(duration, 3),
        width=width,
        height=height,
        rotation=rotation,
        progress=0.2,
        stage=(
            "Downloading the speech model. This happens once and can take a while."
            if not model_cached(job["model"])
            else "Loading the speech model"
        ),
    )

    def on_listen(fraction: float) -> None:
        update_job(
            job_id,
            progress=0.2 + 0.62 * fraction,
            stage=f"Listening… {clock(fraction * duration)} of {clock(duration)}",
        )

    result = transcribe_georgian(wav_path, job["model"], on_listen)
    georgian = []
    for segment in result.get("segments") or []:
        text = clean_text(segment.get("text") or "")
        if not text or repetitive(text) or not speakable(text):
            continue
        segment["text"] = text
        georgian.append(segment)
    if not georgian:
        raise PipelineError("No speech was found. Music or silence does not produce subtitles.")

    update_job(
        job_id,
        progress=0.84,
        stage=(
            "Downloading the translation model. This happens once and can take a while."
            if not translator_cached()
            else "Turning the Georgian into English"
        ),
    )

    def on_english(fraction: float) -> None:
        update_job(
            job_id,
            progress=0.84 + 0.12 * fraction,
            stage="Turning the Georgian into English",
        )

    english = translate_lines([(segment.get("text") or "") for segment in georgian], on_english)
    for segment, line in zip(georgian, english):
        segment["text"] = line
    cues = segments_to_cues(georgian)
    if not any(cue["text"].strip() for cue in cues):
        raise PipelineError("No speech was found. Music or silence does not produce subtitles.")
    update_job(
        job_id,
        status="review",
        stage="Review the English lines",
        progress=1,
        cues=cues,
        error=None,
    )


def run_render(job_id: str) -> None:
    job = update_job(job_id, status="rendering", error=None, progress=0.02, stage="Burning subtitles into the video")
    folder = job_dir(job_id)
    media = media_file(job)
    if media is None:
        raise PipelineError("The video file is missing. Add it again.")
    cues = job.get("cues") or []
    if not any(cue.get("text", "").strip() for cue in cues):
        raise PipelineError("Add some subtitle text before baking the video.")
    info = probe(media)
    width = job.get("width") or info["width"]
    height = job.get("height") or info["height"]
    rotation = int(job.get("rotation") or 0)
    ass_path = folder / "subs.ass"
    write_ass(cues, ass_path, width, height)
    duration = float(job.get("duration") or info["duration"] or 0)

    def on_burn(fraction: float) -> None:
        update_job(
            job_id,
            progress=0.05 + 0.9 * fraction,
            stage=f"Burning subtitles… {clock(fraction * duration)} of {clock(duration)}",
        )

    burn_subtitles(media, ass_path, folder / "burned.mp4", duration, rotation, on_burn)
    fresh = read_job(job_id)
    update_job(
        job_id,
        status="done",
        stage="The subtitled video is ready",
        progress=1,
        burn_hash=fresh.get("cues_hash") or cues_hash(cues),
        error=None,
    )


def worker() -> None:
    while True:
        job_id, kind = QUEUE.get()
        try:
            if kind == "transcribe":
                run_transcribe(job_id)
            else:
                run_render(job_id)
        except PipelineError as exc:
            fail_job(job_id, kind, str(exc))
        except Exception:
            log.exception("job %s failed during %s", job_id, kind)
            fail_job(job_id, kind, "Something went wrong while working on this video.")
        finally:
            QUEUE.task_done()


def recover() -> None:
    if not JOBS.exists():
        return
    for path in JOBS.glob("*/job.json"):
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        status = job.get("status")
        if status in {"queued", "running"}:
            job["status"] = "error"
            job["stage"] = "Stopped"
            job["error"] = "This run was interrupted. Try again."
        elif status == "rendering":
            job["status"] = "review"
            job["stage"] = "Review the English lines"
            job["error"] = "Baking was interrupted. You can bake the video again."
        else:
            continue
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    JOBS.mkdir(parents=True, exist_ok=True)
    recover()
    thread = threading.Thread(target=worker, name="subtitles-worker", daemon=True)
    thread.start()
    yield


app = FastAPI(lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=STATIC), name="assets")


@app.exception_handler(HTTPException)
async def http_error(request, exc: HTTPException):
    detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return JSONResponse({"error": detail}, status_code=exc.status_code)


@app.exception_handler(Exception)
async def unexpected(request, exc: Exception):
    log.exception("request failed")
    return JSONResponse({"error": "Something went wrong."}, status_code=500)


@app.get("/api/health")
def health():
    hosted = pipeline.is_hosted()
    ready = hosted or bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
    return {
        "ok": ready,
        "ffmpeg": ready,
        "hosted": hosted,
    }


@app.get("/api/jobs")
def list_jobs():
    found = []
    if JOBS.exists():
        for path in JOBS.glob("*/job.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            found.append(view(job, full=False))
    found.sort(key=lambda item: item["created"], reverse=True)
    return found[:12]


@app.post("/api/jobs")
async def create_job(
    file: UploadFile | None = File(default=None),
    url: str = Form(default=""),
    model: str = Form(default="accurate"),
):
    if model == "fast":
        model = "accurate"
    if model not in pipeline.MODELS:
        raise HTTPException(status_code=400, detail="That speech model is not available.")
    if not pipeline.is_hosted() and shutil.disk_usage(ROOT).free < 2 * 1024**3:
        raise HTTPException(status_code=400, detail="This disk is too full to take another video.")

    url = url.strip()
    has_file = file is not None and bool(file.filename)
    if not has_file and not url:
        raise HTTPException(status_code=400, detail="Add a video file or a link.")
    if url:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise HTTPException(status_code=400, detail="The link needs to start with http:// or https://.")

    job_id = uuid.uuid4().hex[:12]
    folder = job_dir(job_id)
    folder.mkdir(parents=True, exist_ok=True)
    title = "Untitled video"
    source_kind = "url"
    if has_file:
        source_kind = "file"
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in VIDEO_EXTS | AUDIO_EXTS:
            shutil.rmtree(folder, ignore_errors=True)
            raise HTTPException(status_code=400, detail="Use a video or audio file.")
        title = Path(file.filename).stem.replace("_", " ").strip() or title
        target = folder / f"source{suffix}"
        size = 0
        with target.open("wb") as handle:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if pipeline.is_hosted() and size > 4_500_000:
                    shutil.rmtree(folder, ignore_errors=True)
                    raise HTTPException(
                        status_code=400,
                        detail="The live site accepts clips up to about 4 MB.",
                    )
                handle.write(chunk)
        await file.close()
        url = ""

    job = {
        "id": job_id,
        "status": "queued",
        "stage": "Waiting to start",
        "progress": 0,
        "title": title[:180],
        "model": model,
        "duration": 0,
        "width": 0,
        "height": 0,
        "rotation": 0,
        "media": "",
        "error": None,
        "cues": [],
        "cues_hash": "",
        "burn_hash": "",
        "created": time.time(),
        "source_kind": source_kind,
        "url": url,
    }
    write_job(job)
    if pipeline.is_hosted():
        try:
            await asyncio.to_thread(run_transcribe, job_id)
        except PipelineError as exc:
            fail_job(job_id, "transcribe", str(exc))
        except Exception:
            log.exception("hosted job %s failed", job_id)
            fail_job(job_id, "transcribe", "Something went wrong while working on this video.")
        return view(read_job(job_id))
    enqueue(job_id, "transcribe")
    return view(job)


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    check_id(job_id)
    return view(read_job(job_id))


@app.post("/api/jobs/{job_id}/retry")
def retry_job(job_id: str):
    check_id(job_id)
    job = read_job(job_id)
    if job["status"] != "error":
        raise HTTPException(status_code=409, detail="This video is already in progress.")
    if original_file(job_dir(job_id)) is None and job.get("source_kind") != "url":
        raise HTTPException(status_code=400, detail="The video file is missing. Add it again.")
    job = update_job(job_id, status="queued", stage="Waiting to start", progress=0, error=None, cues=[], burn_hash="")
    if pipeline.is_hosted():
        try:
            run_transcribe(job_id)
        except PipelineError as exc:
            fail_job(job_id, "transcribe", str(exc))
        except Exception:
            log.exception("hosted retry %s failed", job_id)
            fail_job(job_id, "transcribe", "Something went wrong while working on this video.")
        return view(read_job(job_id))
    enqueue(job_id, "transcribe")
    return view(job)


@app.put("/api/jobs/{job_id}/cues")
def save_cues(job_id: str, payload: dict):
    check_id(job_id)
    job = read_job(job_id)
    if job["status"] not in {"review", "done"}:
        raise HTTPException(status_code=409, detail="These lines can't be edited right now.")
    incoming = payload.get("cues")
    if not isinstance(incoming, list):
        raise HTTPException(status_code=400, detail="Subtitles need to be a list of lines.")
    cues = sanitize_cues(incoming)
    job = update_job(
        job_id,
        cues=cues,
        status="review",
        stage="Review the English lines",
        error=None,
    )
    return view(job)


@app.post("/api/jobs/{job_id}/render")
def render_job(job_id: str):
    check_id(job_id)
    job = read_job(job_id)
    if job["status"] not in {"review", "done"}:
        raise HTTPException(status_code=409, detail="Subtitles are not ready to bake yet.")
    if not any((cue.get("text") or "").strip() for cue in job.get("cues") or []):
        raise HTTPException(status_code=400, detail="Add some subtitle text before baking the video.")
    if job.get("burn_hash") and job.get("burn_hash") == job.get("cues_hash") and (job_dir(job_id) / "burned.mp4").exists():
        return view(update_job(job_id, status="done", stage="The subtitled video is ready", progress=1, error=None))
    job = update_job(job_id, status="queued", stage="Waiting to bake the video", progress=0, error=None)
    enqueue(job_id, "render")
    return view(job)


def _bake_file(source: Path, cues: list[dict], folder: Path) -> Path:
    info = probe(source)
    if not info["has_audio"]:
        raise PipelineError("This video has no audio track to listen to.")
    if pipeline.is_hosted() and (info["duration"] or 0) > 180:
        raise PipelineError("The live site takes clips up to 3 minutes.")
    if info["has_video"]:
        media = source
        width, height, rotation = info["width"], info["height"], info["rotation"]
    else:
        media = folder / "video.mp4"
        ensure_video(source, media, info)
        width, height, rotation = 1280, 720, 0
    ass_path = folder / "subs.ass"
    write_ass(cues, ass_path, width, height)
    dest = folder / "burned.mp4"
    burn_subtitles(
        media,
        ass_path,
        dest,
        duration=info["duration"] or 1,
        rotation=rotation,
        on_progress=lambda _fraction: None,
    )
    return dest


@app.post("/api/bake")
async def bake_upload(
    file: UploadFile = File(...),
    cues: str = Form(default=""),
):
    pipeline.ensure_tools()
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in VIDEO_EXTS | AUDIO_EXTS:
        raise HTTPException(status_code=400, detail="Use a video or audio file.")
    try:
        incoming = json.loads(cues) if cues else []
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="The subtitle lines could not be read.")
    if not isinstance(incoming, list):
        raise HTTPException(status_code=400, detail="Subtitles need to be a list of lines.")
    cleaned = sanitize_cues(incoming)
    if not any((cue.get("text") or "").strip() for cue in cleaned):
        raise HTTPException(status_code=400, detail="Add some subtitle text before baking the video.")

    folder = job_dir(uuid.uuid4().hex[:12])
    folder.mkdir(parents=True, exist_ok=True)

    def cleanup() -> None:
        shutil.rmtree(folder, ignore_errors=True)

    target = folder / f"source{suffix}"
    size = 0
    try:
        with target.open("wb") as handle:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if pipeline.is_hosted() and size > 4_500_000:
                    raise HTTPException(status_code=400, detail="The live site accepts clips up to about 4 MB.")
                handle.write(chunk)
        dest = await asyncio.to_thread(_bake_file, target, cleaned, folder)
    except HTTPException:
        cleanup()
        raise
    except PipelineError as exc:
        cleanup()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        log.exception("bake failed")
        cleanup()
        raise HTTPException(status_code=500, detail="The subtitled video could not be created.")
    filename = safe_slug(Path(file.filename or "video").stem) + ".en.mp4"
    return FileResponse(
        dest,
        media_type="video/mp4",
        filename=filename,
        background=BackgroundTask(cleanup),
    )


@app.get("/api/jobs/{job_id}/media")
def job_media(job_id: str):
    check_id(job_id)
    job = read_job(job_id)
    media = media_file(job)
    if media is None:
        raise HTTPException(status_code=404, detail="The video is not ready yet.")
    return FileResponse(media, media_type=MEDIA_TYPES.get(media.suffix.lower(), "application/octet-stream"))


@app.get("/api/jobs/{job_id}/subtitles.srt")
def job_srt(job_id: str):
    check_id(job_id)
    job = read_job(job_id)
    body = cues_to_srt(job.get("cues") or [])
    if not body.strip():
        raise HTTPException(status_code=404, detail="There are no subtitle lines yet.")
    filename = safe_slug(job.get("title") or "video") + ".en.srt"
    encoded = quote(f"{(job.get('title') or 'video')}.en.srt")
    return Response(
        content=body,
        media_type="application/x-subrip; charset=utf-8",
        headers={
            "Content-Disposition": f"attachment; filename=\"{filename}\"; filename*=UTF-8''{encoded}"
        },
    )


@app.get("/api/jobs/{job_id}/video.mp4")
def job_video(job_id: str):
    check_id(job_id)
    job = read_job(job_id)
    path = job_dir(job_id) / "burned.mp4"
    if not path.exists() or job.get("burn_hash") != job.get("cues_hash"):
        raise HTTPException(status_code=404, detail="Bake the video again so it matches your edits.")
    filename = safe_slug(job.get("title") or "video") + ".en.mp4"
    encoded = quote(f"{(job.get('title') or 'video')}.en.mp4")
    return FileResponse(
        path,
        media_type="video/mp4",
        headers={
            "Content-Disposition": f"attachment; filename=\"{filename}\"; filename*=UTF-8''{encoded}"
        },
    )


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")

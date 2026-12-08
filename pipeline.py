"""Turn a Georgian video into timed English subtitles.

The speech model translates while it listens, so no transcript is required.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path

def is_hosted() -> bool:
    """The public site. It cannot run the Mac speech models."""
    return os.environ.get("VERCEL") == "1" or os.environ.get("HOSTED") == "1"


ROOT = Path(__file__).resolve().parent
DATA = Path("/tmp/georgia-english-subtitles") if is_hosted() else ROOT / "data"
JOBS = DATA / "jobs"
HF_HOME = DATA / "hf"

os.environ.setdefault("HF_HOME", str(HF_HOME))
os.environ.setdefault("HF_HUB_CACHE", str(HF_HOME / "hub"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODELS = {
    "fast": "mlx-community/whisper-large-v3-turbo",
    "accurate": "mlx-community/whisper-large-v3-mlx",
}
TRANSLATOR = "facebook/nllb-200-distilled-600M"
_translator = None

VIDEO_EXTS = {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".mpeg", ".mpg", ".wmv", ".ogv", ".ts"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".opus", ".flac"}
FONTS_DIR = Path("/System/Library/Fonts/Supplemental")

_model_patch_lock = threading.Lock()


class PipelineError(Exception):
    """A problem we can explain in one sentence."""


def clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _repo_cached(repo: str, names: tuple[str, ...]) -> bool:
    folder = HF_HOME / "hub" / ("models--" + repo.replace("/", "--"))
    if not folder.exists():
        return False
    return any(any(folder.rglob(name)) for name in names)


GEORGIAN_ASR = "BuzzASR/georgian"
_georgian_asr = None


def model_cached(model_key: str) -> bool:
    if is_hosted():
        root = DATA / "fw"
        return root.exists() and any(root.rglob("model.bin"))
    return _repo_cached(GEORGIAN_ASR, ("model.safetensors",))


def translator_cached() -> bool:
    if is_hosted():
        return True
    return _repo_cached(TRANSLATOR, ("model.safetensors", "pytorch_model.bin"))


def ensure_tools() -> None:
    """Download a static ffmpeg when the host does not have one."""
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return
    if not is_hosted():
        return
    import platform
    import tarfile
    import urllib.request

    cache = DATA / "ffmpeg"
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / "ffmpeg"
    probe = cache / "ffprobe"
    if not (binary.exists() and probe.exists()):
        machine = platform.machine().lower()
        arch = "arm64" if machine in {"aarch64", "arm64"} else "amd64"
        url = f"https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-{arch}-static.tar.xz"
        archive = cache / "ffmpeg.tar.xz"
        try:
            urllib.request.urlretrieve(url, archive)
            with tarfile.open(archive) as bundle:
                for member in bundle.getmembers():
                    name = Path(member.name).name
                    if name not in {"ffmpeg", "ffprobe"} or not member.isfile():
                        continue
                    extracted = bundle.extractfile(member)
                    if extracted is None:
                        continue
                    target = cache / name
                    target.write_bytes(extracted.read())
                    target.chmod(0o755)
        except Exception as exc:
            raise PipelineError("The video tools could not be downloaded. Try again in a moment.") from exc
        finally:
            if archive.exists():
                archive.unlink()
    if not (binary.exists() and probe.exists()):
        raise PipelineError("The video tools could not be downloaded. Try again in a moment.")
    os.environ["PATH"] = str(cache) + os.pathsep + os.environ.get("PATH", "")


def subtitle_fonts() -> Path | None:
    if FONTS_DIR.exists():
        return FONTS_DIR
    if not is_hosted():
        return None
    folder = DATA / "fonts"
    font = folder / "NotoSans-Regular.ttf"
    if font.exists() and font.stat().st_size > 1000:
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/googlefonts/noto-fonts/raw/main/hinted/ttf/NotoSans/NotoSans-Regular.ttf"
    try:
        import urllib.request

        urllib.request.urlretrieve(url, font)
    except Exception:
        return None
    if font.exists() and font.stat().st_size > 1000:
        return folder
    return None


def cues_hash(cues: list[dict]) -> str:
    raw = json.dumps(cues, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _run(cmd: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
    )


def _ffmpeg_message(stderr: str) -> str:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    for line in reversed(lines):
        lowered = line.lower()
        if "error" in lowered or "invalid" in lowered or "no such" in lowered or "failed" in lowered:
            return line[:280]
    if lines:
        return lines[-1][:280]
    return "ffmpeg could not process this video."


def _rotation(video: dict | None) -> int:
    if not video:
        return 0
    angles: list[float] = []
    for side in video.get("side_data_list") or []:
        if "rotation" in side:
            try:
                angles.append(float(side["rotation"]))
            except (TypeError, ValueError):
                pass
    tag = (video.get("tags") or {}).get("rotate")
    if tag is not None:
        try:
            angles.append(float(tag))
        except (TypeError, ValueError):
            pass
    if not angles:
        return 0
    # Display rotation is the angle needed to stand the picture upright.
    # ffprobe's side data is often the negative of the display rotation.
    turned = int(round(-angles[0])) % 360
    if turned in {0, 90, 180, 270}:
        return turned
    return 0


def probe(path: Path | str) -> dict:
    result = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration,format_name:stream=codec_type,codec_name,width,height:stream_side_data=rotation:stream_tags=rotate",
            "-of",
            "json",
            str(path),
        ]
    )
    if result.returncode != 0:
        raise PipelineError("This file could not be read as video or audio.")
    try:
        payload = json.loads(result.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise PipelineError("This file could not be read as video or audio.") from exc
    streams = payload.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = 0.0
    try:
        duration = float((payload.get("format") or {}).get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0.0
    width = int((video or {}).get("width") or 0)
    height = int((video or {}).get("height") or 0)
    rotation = _rotation(video)
    if rotation in {90, 270}:
        width, height = height, width
    has_video = video is not None and (video.get("codec_name") or "") not in {"mjpeg", "png", "gif"}
    return {
        "duration": duration,
        "format": (payload.get("format") or {}).get("format_name") or "",
        "vcodec": (video or {}).get("codec_name"),
        "acodec": (audio or {}).get("codec_name"),
        "width": width,
        "height": height,
        "rotation": rotation,
        "has_video": has_video,
        "has_audio": audio is not None,
    }


def browser_ready(info: dict, path: Path) -> bool:
    if not info["has_video"]:
        return False
    if path.suffix.lower() not in {".mp4", ".m4v", ".mov"}:
        return False
    if info["vcodec"] != "h264":
        return False
    return info["acodec"] in {None, "aac", "mp3"}


def ensure_video(source: Path, dest: Path, info: dict) -> None:
    """Build a real picture track when the user handed over audio only."""
    if info["has_video"]:
        if source != dest:
            shutil.copy2(source, dest)
        return
    if not info["has_audio"]:
        raise PipelineError("This file has no picture and no audio.")
    result = _run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x141210:s=1280x720:r=8",
            "-i",
            str(source),
            "-shortest",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-tune",
            "stillimage",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            str(dest),
        ]
    )
    if result.returncode != 0 or not dest.exists():
        raise PipelineError(_ffmpeg_message(result.stderr))


def extract_audio(source: Path | str, wav_path: Path) -> None:
    result = _run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ]
    )
    if result.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size < 1000:
        raise PipelineError("No usable audio was found in this video.")


def download_url(url: str, job_dir: Path, on_progress) -> tuple[Path, str]:
    import yt_dlp
    from yt_dlp.utils import DownloadError

    download_dir = job_dir / "download"
    if download_dir.exists():
        shutil.rmtree(download_dir)
    download_dir.mkdir(parents=True)

    def hook(event: dict) -> None:
        if event.get("status") != "downloading":
            return
        total = event.get("total_bytes") or event.get("total_bytes_estimate") or 0
        got = event.get("downloaded_bytes") or 0
        if total:
            on_progress(max(0.0, min(1.0, got / total)))

    options = {
        "format": (
            "bv*[vcodec^=avc1][ext=mp4]+ba[acodec^=mp4a]/"
            "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b"
        ),
        "merge_output_format": "mp4",
        "outtmpl": str(download_dir / "video.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "restrictfilenames": True,
        "retries": 3,
        "progress_hooks": [hook],
        "socket_timeout": 30,
    }
    try:
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=True)
    except DownloadError as exc:
        message = str(exc).splitlines()[0]
        message = re.sub(r"^ERROR:\s*", "", message).strip()
        raise PipelineError(message[:300] or "The link could not be downloaded.") from exc

    title = ((info or {}).get("title") or "video").strip()
    if re.fullmatch(r"[0-9a-fA-F]{16,}", title):
        from urllib.parse import urlparse, unquote
        stem = Path(unquote(urlparse(url).path)).stem
        title = stem.replace("_", " ").strip() or "video"
    candidates = [
        path
        for path in download_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTS | AUDIO_EXTS
        and ".part" not in path.name
    ]
    if not candidates:
        raise PipelineError("The link did not produce a video file.")
    best = max(candidates, key=lambda path: path.stat().st_size)
    target = job_dir / f"source{best.suffix.lower()}"
    if target.exists():
        target.unlink()
    best.replace(target)
    shutil.rmtree(download_dir, ignore_errors=True)
    return target, title


def speakable(text: str) -> bool:
    """Keep Georgian or Latin letters. Drop symbol noise from a bad listen."""
    useful = [ch for ch in text if ("\u10a0" <= ch <= "\u10ff") or ("A" <= ch <= "Z") or ("a" <= ch <= "z")]
    if len(useful) < 3:
        return False
    compact = re.sub(r"\s+", "", text)
    return len(useful) / max(len(compact), 1) >= 0.4


def repetitive(text: str) -> bool:
    compact = re.sub(r"[\s\W_]+", "", text, flags=re.UNICODE)
    if len(compact) < 8:
        return False
    if re.search(r"(.)\1{7,}", compact):
        return True
    most = max(compact.count(char) for char in set(compact))
    return most / len(compact) >= 0.4


def clean_text(text: str) -> str:
    text = text.replace("\n", " ").replace("\ufffd", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    return text


def caption_style(width: int, height: int) -> tuple[int, int, int, int]:
    """YouTube-sized captions: a small plain sans that stays inside the frame."""
    width = width or 1280
    height = height or 720
    font_size = max(14, min(28, round(min(width, height) / 34)))
    margin_lr = max(18, round(width * 0.08))
    margin_v = max(16, round(height * 0.06))
    usable = max(80, width - 2 * margin_lr)
    chars = min(34, max(14, int(usable / (font_size * 0.58))))
    return font_size, margin_lr, margin_v, chars


def tidy_english(text: str) -> str:
    """Keep the wording, and make the line read as a normal English sentence."""
    text = re.sub(r"^\s*[-–—]\s*", "", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"\bi\b", "I", text)
    for name in ("Georgian", "Georgia", "Tbilisi", "Batumi"):
        text = re.sub(rf"\b{name}\b", name, text, flags=re.IGNORECASE)
    if not text:
        return ""
    if re.search(r"[\u10a0-\u10ff]", text) and not re.search(r"[A-Za-z]", text):
        return text
    if text[0].isalpha():
        text = text[0].upper() + text[1:]
    return text


def wrap_two_lines(text: str, width: int = 32) -> str:
    words = text.split()
    if not words:
        return ""
    if len(text) <= width:
        return text
    best: tuple[int, str, str] | None = None
    for index in range(1, len(words)):
        left = " ".join(words[:index])
        right = " ".join(words[index:])
        if len(left) <= width and len(right) <= width:
            score = abs(len(left) - len(right))
            if best is None or score < best[0]:
                best = (score, left, right)
    if best:
        return f"{best[1]}\n{best[2]}"
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        trial = " ".join(current + [word]) if current else word
        if current and len(trial) > width:
            lines.append(" ".join(current))
            if len(lines) == 2:
                return "\n".join(lines)
            current = [word]
        else:
            current = [word] if len(word) > width and not current else current + [word]
    if current and len(lines) < 2:
        lines.append(" ".join(current))
    return "\n".join(lines[:2])


def _line_count(words: list[str], width: int) -> int:
    lines = 1
    length = 0
    for word in words:
        extra = len(word) if length == 0 else len(word) + 1
        if length and length + extra > width:
            lines += 1
            length = len(word)
        else:
            length += extra
    return lines


def split_for_subs(text: str, width: int = 32) -> list[str]:
    """Pack words into cues that fit on two subtitle lines."""
    words = clean_text(text).split()
    if not words:
        return []
    chunks: list[str] = []
    current: list[str] = []
    for word in words:
        trial = current + [word]
        if current and _line_count(trial, width) > 2:
            chunks.append(" ".join(current))
            current = [word]
        else:
            current = trial
    if current:
        chunks.append(" ".join(current))
    return chunks


def segments_to_cues(segments: list[dict], line_width: int = 32) -> list[dict]:
    cues: list[dict] = []
    for segment in segments:
        text = clean_text(segment.get("text") or "")
        if not text or repetitive(text):
            continue
        no_speech = float(segment.get("no_speech_prob") or 0)
        logprob = float(segment.get("avg_logprob") or 0)
        if no_speech > 0.6 and logprob < -1.0:
            continue
        start = float(segment.get("start") or 0)
        end = float(segment.get("end") or 0)
        if end <= start:
            end = start + max(1.2, min(4.0, len(text) / 14))
        parts = split_for_subs(text, line_width)
        if not parts:
            continue
        weights = [max(len(part), 1) for part in parts]
        total = float(sum(weights))
        span = end - start
        cursor = start
        for part, weight in zip(parts, weights):
            piece_end = cursor + span * (weight / total)
            cues.append(
                {
                    "start": round(cursor, 3),
                    "end": round(piece_end, 3),
                    "text": wrap_two_lines(part, line_width),
                }
            )
            cursor = piece_end
    return polish_cues(cues)


def sanitize_cues(cues: list[dict]) -> list[dict]:
    """Keep hand-edited lines stable. Do not rewrap or merge them."""
    cleaned: list[dict] = []
    for cue in cues:
        if not isinstance(cue, dict):
            continue
        try:
            start = float(cue.get("start"))
            end = float(cue.get("end"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(start) or not math.isfinite(end):
            continue
        start = max(0.0, min(start, 86400.0))
        end = max(0.0, min(end, 86400.0))
        if end <= start:
            end = start + 0.4
        text = str(cue.get("text") or "").replace("\r", "")
        if len(text) > 500:
            text = text[:500]
        cleaned.append({"start": round(start, 3), "end": round(max(end, start), 3), "text": text})
        if len(cleaned) >= 5000:
            break
    return cleaned


def polish_cues(cues: list[dict]) -> list[dict]:
    cleaned: list[dict] = []
    for cue in cues:
        try:
            start = float(cue.get("start"))
            end = float(cue.get("end"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(start) or not math.isfinite(end):
            continue
        start = max(0.0, min(start, 86400.0))
        end = max(0.0, min(end, 86400.0))
        text = str(cue.get("text") or "").replace("\r", "").strip()
        text = "\n".join(line.strip() for line in text.split("\n") if line.strip())
        if len(text) > 500:
            text = text[:500].rstrip()
        if end <= start:
            if not text:
                continue
            end = start + 1.2
        if cleaned and text and cleaned[-1]["text"] == text and start - cleaned[-1]["end"] < 1.0:
            cleaned[-1]["end"] = round(end, 3)
            continue
        cleaned.append({"start": round(start, 3), "end": round(end, 3), "text": text})
        if len(cleaned) >= 5000:
            break

    merged: list[dict] = []
    for cue in cleaned:
        duration = cue["end"] - cue["start"]
        if (
            merged
            and duration < 0.45
            and cue["text"]
            and merged[-1]["text"]
            and len(merged[-1]["text"].replace("\n", " ")) + len(cue["text"]) < 90
        ):
            previous = merged[-1]
            combined = clean_text(previous["text"].replace("\n", " ") + " " + cue["text"].replace("\n", " "))
            previous["text"] = wrap_two_lines(combined)
            previous["end"] = cue["end"]
            continue
        merged.append(cue)

    for index in range(1, len(merged)):
        if merged[index]["start"] < merged[index - 1]["end"]:
            merged[index]["start"] = merged[index - 1]["end"]
        if merged[index]["end"] <= merged[index]["start"]:
            merged[index]["end"] = round(merged[index]["start"] + 0.4, 3)
    return merged


def export_cues(cues: list[dict]) -> list[dict]:
    return [cue for cue in cues if cue.get("text", "").strip()]


def _fmt_srt(seconds: float) -> str:
    milliseconds = max(0, int(round(seconds * 1000)))
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def _fmt_ass(seconds: float) -> str:
    centiseconds = max(0, int(round(seconds * 100)))
    hours, centiseconds = divmod(centiseconds, 360_000)
    minutes, centiseconds = divmod(centiseconds, 6_000)
    secs, centiseconds = divmod(centiseconds, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centiseconds:02d}"


def cues_to_srt(cues: list[dict]) -> str:
    blocks: list[str] = []
    for index, cue in enumerate(export_cues(cues), start=1):
        blocks.append(
            f"{index}\n{_fmt_srt(cue['start'])} --> {_fmt_srt(cue['end'])}\n{cue['text']}\n"
        )
    return "\n".join(blocks).strip() + ("\n" if blocks else "")


def write_ass(cues: list[dict], path: Path, width: int, height: int) -> None:
    width = width or 1280
    height = height or 720
    font_size, margin_lr, margin_v, _chars = caption_style(width, height)
    outline = 1
    shadow = 1
    font_name = "Arial" if subtitle_fonts() == FONTS_DIR else "Noto Sans"
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,{outline},{shadow},2,{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for cue in export_cues(cues):
        text = re.sub(r"\s*\n\s*", " ", cue["text"]).strip()
        text = text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
        lines.append(
            f"Dialogue: 0,{_fmt_ass(cue['start'])},{_fmt_ass(cue['end'])},Default,,0,0,0,,{text}\n"
        )
    path.write_text("".join(lines), encoding="utf-8")


def _parse_ffmpeg_time(value: str) -> float | None:
    match = re.fullmatch(r"(\d+):(\d+):(\d+(?:\.\d+)?)", value.strip())
    if not match:
        return None
    return int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))


def _upright_filter(rotation: int) -> str:
    if rotation == 90:
        return "transpose=1"
    if rotation == 270:
        return "transpose=2"
    if rotation == 180:
        return "hflip,vflip"
    return ""


def _drain_pipe(pipe, bucket: list[str]) -> None:
    bucket.append(pipe.read() if pipe is not None else "")


def burn_subtitles(
    source: Path,
    ass_path: Path,
    dest: Path,
    duration: float,
    rotation: int,
    on_progress,
) -> None:
    partial = dest.with_suffix(".partial.mp4")
    if partial.exists():
        partial.unlink()
    upright = _upright_filter(rotation)
    fonts_dir = subtitle_fonts()
    fonts = f":fontsdir={fonts_dir}" if fonts_dir else ""
    video_filter = ",".join(part for part in (upright, f"ass={ass_path.name}{fonts}") if part)

    def command(video_args: list[str], audio_args: list[str]) -> list[str]:
        return [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-noautorotate",
            "-i",
            str(source),
            "-vf",
            video_filter,
            *video_args,
            *audio_args,
            "-movflags",
            "+faststart",
            "-progress",
            "pipe:1",
            "-nostats",
            str(partial),
        ]

    attempts = [
        (["-c:v", "h264_videotoolbox", "-q:v", "60", "-allow_sw", "1", "-pix_fmt", "yuv420p"], ["-c:a", "copy"]),
        (["-c:v", "h264_videotoolbox", "-q:v", "60", "-allow_sw", "1", "-pix_fmt", "yuv420p"], ["-c:a", "aac", "-b:a", "160k"]),
        (["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"], ["-c:a", "aac", "-b:a", "160k"]),
    ]
    errors: list[str] = []
    for video_args, audio_args in attempts:
        if partial.exists():
            partial.unlink()
        process = subprocess.Popen(
            command(video_args, audio_args),
            cwd=ass_path.parent,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        errors_out: list[str] = []
        drain = threading.Thread(target=_drain_pipe, args=(process.stderr, errors_out), daemon=True)
        drain.start()
        assert process.stdout is not None
        for line in process.stdout:
            if line.startswith("out_time="):
                stamp = _parse_ffmpeg_time(line.split("=", 1)[1])
                if stamp is not None and duration > 0:
                    on_progress(max(0.0, min(0.99, stamp / duration)))
        code = process.wait()
        drain.join()
        if code == 0 and partial.exists() and partial.stat().st_size > 0:
            partial.replace(dest)
            on_progress(1.0)
            return
        errors.append(_ffmpeg_message(errors_out[0] if errors_out else ""))
    raise PipelineError(errors[-1] if errors else "The subtitled video could not be created.")


class _ProgressBar:
    def __init__(self, iterable=None, total=None, disable=False, unit=None, **kwargs):
        self.iterable = iterable
        self.total = total or 0
        self.n = 0
        self.disable = disable
        self.unit = unit
        self.on_progress = kwargs.get("on_progress")

    def update(self, n=1):
        self.n += n
        if self.unit == "frames" and self.total and self.on_progress:
            self.on_progress(max(0.0, min(1.0, self.n / self.total)))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __iter__(self):
        if self.iterable is None:
            return iter(())
        for item in self.iterable:
            yield item
            self.update(1)

    def close(self):
        pass

    def set_description(self, desc=None, refresh=True):
        pass

    def set_postfix(self, *args, **kwargs):
        pass

    def refresh(self):
        pass

    def reset(self, total=None):
        if total is not None:
            self.total = total
        self.n = 0


def _release_speech_model(transcriber) -> None:
    import gc

    holder = getattr(transcriber, "ModelHolder", None)
    if holder is not None:
        holder.model = None
        holder.model_path = None
    gc.collect()
    try:
        import mlx.core as mx

        clear = getattr(getattr(mx, "metal", None), "clear_cache", None)
        if clear:
            clear()
    except Exception:
        pass


_hosted_model = None
_hosted_model_lock = threading.Lock()


def _wav_samples(wav_path: Path):
    """16 kHz mono PCM, which is what extract_audio writes."""
    import numpy as np
    import wave

    with wave.open(str(wav_path), "rb") as handle:
        channels = handle.getnchannels()
        rate = handle.getframerate()
        width = handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())
    if width != 2 or rate != 16000:
        raise PipelineError("The audio could not be prepared for listening.")
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(audio)


def _transcribe_hosted(wav_path: Path, on_progress) -> dict:
    """Smaller speech model for the public site. Georgian audio, Georgian text."""
    global _hosted_model
    ensure_tools()
    on_progress(0.02)
    with _hosted_model_lock:
        if _hosted_model is None:
            from faster_whisper import WhisperModel

            cache = DATA / "fw"
            cache.mkdir(parents=True, exist_ok=True)
            weights = [path for path in cache.rglob("model.bin") if path.stat().st_size > 100_000_000]
            if not weights:
                for stale in cache.rglob("model.bin"):
                    stale.unlink(missing_ok=True)
            try:
                _hosted_model = WhisperModel(
                    "base",
                    device="cpu",
                    compute_type="float32",
                    cpu_threads=2,
                    download_root=str(cache),
                )
            except Exception as exc:
                raise PipelineError("The speech model could not be loaded. Try again in a moment.") from exc
    model = _hosted_model
    samples = _wav_samples(wav_path)
    duration = len(samples) / 16000
    try:
        segments, info = model.transcribe(
            samples,
            language="ka",
            task="transcribe",
            vad_filter=False,
            beam_size=1,
            condition_on_previous_text=False,
            initial_prompt="ქართული საუბარი.",
        )
    except Exception as exc:
        raise PipelineError("The speech could not be heard. Try a shorter clip.") from exc
    collected = []
    for segment in segments:
        collected.append(
            {
                "start": float(segment.start),
                "end": float(segment.end),
                "text": segment.text or "",
                "no_speech_prob": float(segment.no_speech_prob or 0),
                "avg_logprob": float(segment.avg_logprob or 0),
                "compression_ratio": float(segment.compression_ratio or 0),
            }
        )
        if duration > 0:
            on_progress(max(0.0, min(0.99, float(segment.end) / duration)))
    return {"segments": collected, "language": getattr(info, "language", "ka") or "ka"}


def transcribe_span(wav_path: Path, start: float, end: float, on_progress) -> dict:
    """Listen to one slice of a longer recording. Times stay on the full video."""
    samples = _wav_samples(wav_path)
    rate = 16000
    first = max(0, int(start * rate))
    last = min(len(samples), int(end * rate))
    piece = samples[first:last]
    if len(piece) < rate // 2:
        return {"segments": []}
    import numpy as np

    heard = _transcribe_array(np.ascontiguousarray(piece), on_progress)
    for segment in heard["segments"]:
        segment["start"] += start
        segment["end"] += start
    return heard


def _transcribe_array(samples, on_progress) -> dict:
    global _hosted_model
    ensure_tools()
    on_progress(0.02)
    with _hosted_model_lock:
        if _hosted_model is None:
            from faster_whisper import WhisperModel

            cache = DATA / "fw"
            cache.mkdir(parents=True, exist_ok=True)
            weights = [path for path in cache.rglob("model.bin") if path.stat().st_size > 100_000_000]
            if not weights:
                for stale in cache.rglob("model.bin"):
                    stale.unlink(missing_ok=True)
            try:
                _hosted_model = WhisperModel(
                    "base",
                    device="cpu",
                    compute_type="float32",
                    cpu_threads=2,
                    download_root=str(cache),
                )
            except Exception as exc:
                raise PipelineError("The speech model could not be loaded. Try again in a moment.") from exc
    model = _hosted_model
    duration = len(samples) / 16000
    try:
        segments, info = model.transcribe(
            samples,
            language="ka",
            task="transcribe",
            vad_filter=False,
            beam_size=1,
            condition_on_previous_text=False,
            initial_prompt="ქართული საუბარი.",
        )
    except Exception as exc:
        raise PipelineError("The speech could not be heard. Try a shorter clip.") from exc
    collected = []
    for segment in segments:
        collected.append(
            {
                "start": float(segment.start),
                "end": float(segment.end),
                "text": segment.text or "",
                "no_speech_prob": float(segment.no_speech_prob or 0),
                "avg_logprob": float(segment.avg_logprob or 0),
                "compression_ratio": float(segment.compression_ratio or 0),
            }
        )
        if duration > 0:
            on_progress(max(0.0, min(0.99, float(segment.end) / duration)))
    return {"segments": collected, "language": getattr(info, "language", "ka") or "ka"}


def _translate_hosted(lines: list[str], on_progress=None) -> list[str]:
    from deep_translator import GoogleTranslator, MyMemoryTranslator

    result = [""] * len(lines)
    pending = [(index, line.strip()) for index, line in enumerate(lines) if line and line.strip()]
    if not pending:
        return result
    google = GoogleTranslator(source="ka", target="en")
    texts = [line for _, line in pending]
    translated: list[str] | None = None
    try:
        batch = google.translate_batch(texts)
        if isinstance(batch, list) and len(batch) == len(texts):
            translated = [str(item or "").strip() for item in batch]
    except Exception:
        translated = None
    if translated is None:
        memory = MyMemoryTranslator(source="ka-GE", target="en-GB")
        translated = []
        for text in texts:
            try:
                translated.append((google.translate(text) or "").strip())
            except Exception:
                try:
                    translated.append((memory.translate(text) or "").strip())
                except Exception as exc:
                    raise PipelineError("The translation service did not answer. Try again in a moment.") from exc
    for (index, _), text in zip(pending, translated):
        result[index] = tidy_english(text)
    if on_progress:
        on_progress(1.0)
    return result


def _collapsed(segment: dict) -> bool:
    """A window the model repeated instead of hearing. Those stretches get another listen."""
    text = clean_text(segment.get("text") or "")
    if not text or not speakable(text):
        return True
    if repetitive(text):
        return True
    return float(segment.get("compression_ratio") or 0) > 2.4


def _listen_piece(transcriber, samples, start: float, end: float, model_key: str) -> list[dict]:
    import numpy as np

    rate = 16000
    first = max(0, int(start * rate))
    last = min(len(samples), int(end * rate))
    piece = np.ascontiguousarray(samples[first:last])
    if len(piece) < rate // 2:
        return []
    result = transcriber.transcribe(
        piece,
        path_or_hf_repo=MODELS[model_key],
        language="ka",
        task="transcribe",
        verbose=None,
        word_timestamps=False,
        condition_on_previous_text=True,
        initial_prompt="ქართული საუბარი.",
        temperature=(0.0, 0.2, 0.4),
        fp16=True,
    )
    found = []
    for seg in result.get("segments") or []:
        text = clean_text(seg.get("text") or "")
        if not text or not speakable(text):
            continue
        found.append(
            {
                "start": round(start + float(seg.get("start") or 0), 3),
                "end": round(min(end, start + float(seg.get("end") or 0)), 3),
                "text": text,
                "no_speech_prob": float(seg.get("no_speech_prob") or 0),
                "avg_logprob": float(seg.get("avg_logprob") or 0),
                "compression_ratio": float(seg.get("compression_ratio") or 0),
            }
        )
    return found


def _listen_slices(transcriber, samples, start: float, end: float, step: float, model_key: str) -> list[dict]:
    found = []
    cursor = start
    while cursor < end - 0.4:
        stop = min(end, cursor + step)
        found.extend(_listen_piece(transcriber, samples, cursor, stop, model_key))
        cursor = stop
    return found


def _recover_segments(transcriber, wav_path: Path, segments: list[dict], model_key: str) -> list[dict]:
    """Re-hear windows that looped, in short slices, so that speech is not dropped."""
    samples = _wav_samples(wav_path)
    duration = len(samples) / 16000.0
    ordered = sorted(segments, key=lambda seg: float(seg.get("start") or 0))
    rebuilt: list[dict] = []
    covered: list[tuple[float, float]] = []
    for seg in ordered:
        start = float(seg.get("start") or 0)
        end = float(seg.get("end") or start)
        if end <= start or not _collapsed(seg):
            rebuilt.append(seg)
            continue
        covered.append((start, end))
        pieces = _listen_slices(transcriber, samples, start, end, 8.0, model_key)
        for piece in pieces:
            if _collapsed(piece):
                rebuilt.extend(
                    bit
                    for bit in _listen_slices(transcriber, samples, piece["start"], piece["end"], 4.0, model_key)
                    if not _collapsed(bit)
                )
            else:
                rebuilt.append(piece)
    filled: list[dict] = []
    cursor = 0.0

    def already(start: float, end: float) -> bool:
        return any(span_start <= start + 0.5 and span_end >= end - 0.5 for span_start, span_end in covered)

    for seg in rebuilt:
        start = float(seg.get("start") or 0)
        if start - cursor > 8 and not already(cursor, start):
            filled.extend(
                bit
                for bit in _listen_slices(transcriber, samples, cursor, start, 8.0, model_key)
                if not _collapsed(bit)
            )
        filled.append(seg)
        cursor = max(cursor, float(seg.get("end") or start))
    if duration - cursor > 8 and not already(cursor, duration):
        filled.extend(
            bit
            for bit in _listen_slices(transcriber, samples, cursor, duration, 8.0, model_key)
            if not _collapsed(bit)
        )
    return filled


def _phrase_pieces(text: str) -> list[str]:
    text = clean_text(text)
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces: list[str] = []
    for sentence in sentences:
        if len(sentence) <= 90:
            pieces.append(sentence)
            continue
        buf = ""
        for bit in re.split(r"(?<=,)\s+", sentence):
            if buf and len(buf) + 1 + len(bit) > 90:
                pieces.append(buf)
                buf = bit
            else:
                buf = (buf + " " + bit).strip()
        if buf:
            pieces.append(buf)
    return [piece for piece in pieces if piece.strip()]


def _load_georgian_asr():
    global _georgian_asr
    if _georgian_asr is not None:
        return _georgian_asr
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    model = AutoModelForSpeechSeq2Seq.from_pretrained(GEORGIAN_ASR, dtype=dtype, low_cpu_mem_usage=True)
    config = model.generation_config
    config.no_timestamps_token_id = 51972
    config.lang_to_id = {"<|ka|>": 51937}
    config.task_to_id = {"transcribe": 51968, "translate": 51967}
    config.is_multilingual = True
    model.to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(GEORGIAN_ASR)
    _georgian_asr = (model, processor, device, dtype, torch)
    return _georgian_asr


def _hear_georgian(wav_path: Path, on_progress) -> list[dict]:
    """Georgian speech model, in short slices so a bad stretch cannot erase the rest."""
    import numpy as np

    model, processor, device, dtype, torch = _load_georgian_asr()
    samples = _wav_samples(wav_path)
    rate = 16000
    duration = len(samples) / rate
    step = 15.0
    segments: list[dict] = []
    cursor = 0.0
    while cursor < duration - 0.3:
        stop = min(duration, cursor + step)
        clip = np.ascontiguousarray(samples[int(cursor * rate) : int(stop * rate)])
        features = processor(clip, sampling_rate=rate, return_tensors="pt").input_features
        features = features.to(device, dtype=dtype)
        with torch.no_grad():
            ids = model.generate(
                features,
                language="ka",
                task="transcribe",
                num_beams=1,
                no_repeat_ngram_size=3,
                repetition_penalty=1.2,
            )
        text = processor.batch_decode(ids, skip_special_tokens=True)[0]
        text = clean_text(text)
        pieces = [] if not text or repetitive(text) or not speakable(text) else _phrase_pieces(text)
        if pieces:
            weights = [max(len(piece), 1) for piece in pieces]
            total = float(sum(weights))
            span = stop - cursor
            mark = cursor
            for piece, weight in zip(pieces, weights):
                piece_end = mark + span * (weight / total)
                segments.append(
                    {
                        "start": round(mark, 3),
                        "end": round(piece_end, 3),
                        "text": piece,
                        "no_speech_prob": 0.0,
                        "avg_logprob": 0.0,
                        "compression_ratio": 1.0,
                    }
                )
                mark = piece_end
        cursor = stop
        if on_progress and duration:
            on_progress(max(0.0, min(1.0, cursor / duration)))
    return segments


def transcribe_georgian(wav_path: Path, model_key: str, on_progress) -> dict:
    if is_hosted():
        return _transcribe_hosted(wav_path, on_progress)
    free = shutil.disk_usage(DATA).free
    if not model_cached(model_key) and free < 4 * 1024**3:
        raise PipelineError("The Georgian speech model needs about 4 GB free the first time it is downloaded.")
    return {"segments": _hear_georgian(wav_path, on_progress), "language": "ka"}


def _google_lines(lines: list[str]) -> list[str]:
    """Literal Georgian-to-English. One line in, one line out."""
    import json
    import urllib.parse
    import urllib.request

    english: list[str] = []
    for line in lines:
        text = (line or "").strip()
        if not text:
            english.append("")
            continue
        query = urllib.parse.urlencode({"client": "gtx", "sl": "ka", "tl": "en", "dt": "t", "q": text})
        request = urllib.request.Request(
            "https://translate.googleapis.com/translate_a/single?" + query,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.load(response)
        parts = payload[0] if isinstance(payload, list) and payload else []
        translated = "".join(part[0] for part in parts if part and part[0])
        if not translated.strip():
            raise PipelineError("The translation came back empty.")
        english.append(tidy_english(translated))
    if len(english) != len(lines):
        raise PipelineError("The English translation came back incomplete.")
    return english


def translate_lines(lines: list[str], on_progress=None) -> list[str]:
    """Translate Georgian lines to English. The list length stays the same."""
    global _translator
    if not lines:
        return []
    if is_hosted():
        return _translate_hosted(lines, on_progress)
    try:
        english = _google_lines(lines)
        if on_progress:
            on_progress(1.0)
        return english
    except Exception as exc:
        logging.getLogger("pipeline").warning("online translation failed, using the local model: %s", exc)
    free = shutil.disk_usage(DATA).free
    if not translator_cached() and free < 4 * 1024**3:
        raise PipelineError("The translation model needs about 4 GB free the first time it is downloaded.")

    if _translator is None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(TRANSLATOR)
        model = AutoModelForSeq2SeqLM.from_pretrained(TRANSLATOR)
        model.eval()
        _translator = (tokenizer, model, torch)

    tokenizer, model, torch = _translator
    tokenizer.src_lang = "kat_Geor"
    english_id = tokenizer.convert_tokens_to_ids("eng_Latn")
    translated: list[str] = []
    batch_size = 8
    total = len(lines)
    for start in range(0, total, batch_size):
        chunk = lines[start : start + batch_size]
        encoded = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=200)
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                forced_bos_token_id=english_id,
                num_beams=5,
                length_penalty=1.0,
                max_length=220,
                early_stopping=True,
            )
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for text in decoded:
            translated.append(tidy_english(text))
        if on_progress:
            on_progress(min(1.0, (start + len(chunk)) / total))
    if len(translated) != len(lines):
        raise PipelineError("The English translation came back incomplete.")
    return translated


def safe_slug(title: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", title).strip("-._")
    return (slug or "video")[:80]

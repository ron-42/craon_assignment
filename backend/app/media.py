"""Local media work: probing, key frames and cutting speech. Nothing here uses the network."""

import asyncio
import io
import json
import logging
import re
import shutil
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()
Image.MAX_IMAGE_PIXELS = 120_000_000

log = logging.getLogger(__name__)

RATE = 16_000
# ffmpeg will happily "play" text files and follow playlists, so only real media containers are accepted.
CONTAINERS = {
    "mov", "mp4", "m4a", "3gp", "3g2", "mj2", "matroska", "webm", "avi", "mpeg", "mpegts", "flv", "asf",
    "ogg", "mp3", "wav", "w64", "aiff", "flac", "aac", "amr", "caf", "ac3", "wv", "ape",
}  # fmt: skip


class MediaError(Exception):
    """The file itself is the problem, so retrying will not help."""


@dataclass
class Probe:
    kind: str  # image | video | audio
    duration: float = 0.0
    width: int = 0
    height: int = 0
    has_audio: bool = False


@dataclass
class Frame:
    time: float
    jpeg: bytes


@dataclass
class Speech:
    start: float
    end: float
    wav: bytes


async def run(*args: str, timeout: float = 900) -> tuple[bytes, str]:
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
    except BaseException:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
        raise
    text = err.decode(errors="replace")
    if proc.returncode:
        log.warning("%s failed: %s", args[0], text.strip()[-500:])
        raise MediaError("This file is damaged, or its format is not supported")
    return out, text


def ffmpeg(*args: str) -> tuple[str, ...]:
    # The whitelist stops a crafted playlist file from making ffmpeg fetch URLs.
    return ("ffmpeg", "-hide_banner", "-nostdin", "-y", "-protocol_whitelist", "file,pipe", *args)


def load_image(path: Path, max_side: int) -> bytes:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            flat = Image.new("RGB", im.size, "white")
            flat.paste(im, mask=im.getchannel("A"))
            im = flat
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88)
        return buf.getvalue()


def _probe_image(path: Path) -> Probe | None:
    try:
        with Image.open(path) as im:
            im.load()
            return Probe("image", width=im.width, height=im.height)
    except Image.DecompressionBombError as e:
        raise MediaError("This image is too large to open safely") from e
    except (OSError, SyntaxError, ValueError):
        return None


async def probe(path: Path) -> Probe:
    """Decide the type from the content, not from the file name."""
    if image := await asyncio.to_thread(_probe_image, path):
        return image
    out, _ = await run(
        "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe",
        "-show_format", "-show_streams", "-of", "json", str(path), timeout=60,
    )  # fmt: skip
    info = json.loads(out)
    if not CONTAINERS & set(info.get("format", {}).get("format_name", "").split(",")):
        raise MediaError("This is not a supported image, video or audio file")
    streams = info.get("streams", [])
    audio = any(s.get("codec_type") == "audio" for s in streams)
    video = next(
        (
            s
            for s in streams
            if s.get("codec_type") == "video"
            and not s.get("disposition", {}).get("attached_pic")  # album art is not a video
        ),
        None,
    )
    duration = float(info.get("format", {}).get("duration") or 0)
    if not duration:
        duration = max((float(s.get("duration") or 0) for s in streams), default=0)
    if not (audio or video):
        raise MediaError("This is not a supported image, video or audio file")
    if duration <= 0:
        raise MediaError("This file has no readable length")
    if video:
        return Probe("video", duration, video.get("width", 0), video.get("height", 0), audio)
    return Probe("audio", duration, has_audio=True)


async def key_frames(path: Path, duration: float, max_frames: int = 300) -> list[Frame]:
    """A frame at every scene change, plus one at a steady interval in static shots."""
    gap = max(3.0, duration / 200)
    # 0.09 is low enough to notice one plain slide replacing another.
    pick = f"isnan(prev_selected_t)+gt(scene,0.09)*gte(t-prev_selected_t,1)+gte(t-prev_selected_t,{gap:.2f})"
    return await _select_frames(path, pick, max_frames, 1024)


async def _select_frames(
    path: Path, pick: str, max_frames: int, side: int, start: float = 0, length: float | None = None
) -> list[Frame]:
    """Frames chosen by an ffmpeg select expression, with their real times in the file."""
    cut = ["-ss", f"{start:.3f}"] if start else []
    cut += ["-t", f"{length:.3f}"] if length is not None else []
    with tempfile.TemporaryDirectory() as tmp:
        _, log = await run(
            *ffmpeg(
                *cut, "-i", str(path), "-an", "-sn",
                "-vf", f"setpts=PTS-STARTPTS,select='{pick}',showinfo,scale='min({side},iw)':-2",
                "-fps_mode", "vfr", "-q:v", "4", f"{tmp}/%06d.jpg",
            ),
            timeout=3600,
        )  # fmt: skip
        times = [float(t) for t in re.findall(r"showinfo.*?pts_time:\s*([\d.]+)", log)]
        files = sorted(Path(tmp).glob("*.jpg"))
        pairs = list(zip(times, files, strict=False))
        if len(pairs) > max_frames:
            keep = np.linspace(0, len(pairs) - 1, max_frames).round().astype(int)
            pairs = [pairs[i] for i in keep]
        return [Frame(round(start + t, 2), f.read_bytes()) for t, f in pairs]


async def frame_at(path: Path, time: float, max_side: int = 1280) -> bytes:
    out, _ = await run(
        *ffmpeg(
            "-ss", f"{max(0, time):.3f}", "-i", str(path), "-frames:v", "1",
            "-vf", f"scale='min({max_side},iw)':-2", "-q:v", "3", "-f", "image2pipe", "-c:v", "mjpeg", "-",
        ),
        timeout=60,
    )  # fmt: skip
    return out


async def frames_between(path: Path, start: float, end: float, count: int) -> list[Frame]:
    if count <= 1 or end - start < 0.1:
        data = await frame_at(path, start)
        return [Frame(start, data)] if data else []
    step = (end - start) / count
    pick = f"isnan(prev_selected_t)+gte(t-prev_selected_t,{step - 0.005:.3f})"
    side = 1024 if count <= 24 else 768  # a wide scan trades some detail for speed
    return await _select_frames(path, pick, count + 2, side, start, end - start)


async def decode_audio(path: Path) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "a.pcm"
        await run(
            *ffmpeg(
                "-i", str(path), "-vn", "-ac", "1", "-ar", str(RATE),
                # Keep the audio clock aligned with the file clock when audio starts late or has gaps.
                "-af", "aresample=async=1:first_pts=0", "-f", "s16le", str(raw),
            ),
            timeout=1800,
        )  # fmt: skip
        return np.fromfile(raw, dtype=np.int16)


def to_wav(samples: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


def split_speech(
    samples: np.ndarray, min_s: float = 5, max_s: float = 18, pause_s: float = 0.45
) -> list[tuple[float, float]]:
    """Cut at pauses, so that every citation's start and end come from our own clock.

    Returns (start, end) in seconds with silence trimmed off. Silent stretches are dropped,
    because transcription models tend to invent words for them.
    """
    hop = int(RATE * 0.03)
    n = len(samples) // hop
    if n == 0:
        return []
    blocks = samples[: n * hop].reshape(n, hop).astype(np.float32) / 32768
    rms = np.sqrt((blocks**2).mean(axis=1))
    # Adapts to recordings with constant background noise, within sane limits.
    floor = float(np.clip(np.percentile(rms, 10) * 2.5, 0.004, 0.02))
    loud = rms > floor

    sec = hop / RATE
    lo, hi, gap = int(min_s / sec), int(max_s / sec), int(pause_s / sec)
    # quiet[i]: how many blocks in a row up to and including i are silent
    quiet = np.zeros(n, dtype=int)
    run_len = 0
    for i in range(n):
        run_len = 0 if loud[i] else run_len + 1
        quiet[i] = run_len

    spans, pos = [], 0
    while pos < n:
        ahead = np.flatnonzero(loud[pos:])
        if len(ahead) == 0:
            break
        pos += int(ahead[0])
        limit = min(pos + hi, n)
        long_silence = np.flatnonzero(quiet[pos:limit] * sec >= 2.0)
        pauses = np.flatnonzero(quiet[min(pos + lo, n) : limit] >= gap)
        if len(long_silence):
            cut = pos + int(long_silence[0]) + 1
        elif len(pauses):
            cut = pos + lo + int(pauses[0]) + 1
        elif limit == n:
            cut = n
        else:  # nobody paused: cut at the quietest moment available
            window = np.convolve(rms[pos + lo : limit], np.ones(7) / 7, mode="same")
            cut = pos + lo + int(window.argmin())
        voiced = np.flatnonzero(loud[pos:cut])
        if len(voiced) * sec >= 0.25:
            end = pos + int(voiced[-1]) + 1
            spans.append((round(max(0.0, pos * sec - 0.15), 2), round(min(len(samples) / RATE, end * sec + 0.15), 2)))
        pos = max(cut, pos + 1)
    return spans


async def speech_chunks(path: Path) -> list[Speech]:
    samples = await decode_audio(path)
    spans = await asyncio.to_thread(split_speech, samples)
    return [Speech(a, b, to_wav(samples[int(a * RATE) : int(b * RATE)])) for a, b in spans]


def free_space_ok(path: Path, need: int) -> bool:
    return shutil.disk_usage(path).free > need + 500 * 1024**2

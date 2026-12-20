"""Joins the moments an answer cites into one captioned video. Runs locally with ffmpeg and uses no AI."""

import asyncio
import tempfile
import textwrap
import uuid
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import library, media
from .config import settings
from .db import db
from .text import span

W, H = 1280, 720
PAD = 0.3  # a little air, so that words are not clipped
STILL = 3.0
MAX_CLIP, MAX_TOTAL = 30.0, 180.0
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
_gate = asyncio.Semaphore(2)


@dataclass
class Clip:
    media_id: str
    kind: str
    start: float
    end: float
    text: str
    order: int


def plan(citations: list[dict], files: dict[str, dict]) -> list[Clip]:
    """One clip per cited moment, in the order the answer cites them. Moments that touch become one clip."""
    found = []
    for i, c in enumerate(citations):
        f = files.get(c["media_id"])
        if not f:
            continue
        if f["kind"] == "image":
            found.append(Clip(f["_id"], "image", 0, STILL, "", i))
        # Leaves out whole-file citations, and notes such as "checked 0:00 to 20:00", which are not a moment.
        elif c["start"] is not None and c["end"] - c["start"] <= MAX_CLIP * 2:
            start, end = max(0.0, c["start"] - PAD), min(f["duration"], c["end"] + PAD)
            found.append(Clip(f["_id"], f["kind"], start, end, c["text"] if c["kind"] == "speech" else "", i))

    merged: list[Clip] = []
    for c in sorted(found, key=lambda c: (c.media_id, c.start)):
        last = merged[-1] if merged else None
        if last and last.media_id == c.media_id and c.start <= last.end:
            last.end, last.order = max(last.end, c.end), min(last.order, c.order)
            if c.text and c.text not in last.text:
                last.text = f"{last.text} {c.text}".strip()
        else:
            merged.append(c)

    kept, total = [], 0.0
    for c in sorted(merged, key=lambda c: c.order):
        c.end = min(c.end, c.start + MAX_CLIP)
        total += c.end - c.start
        if total > MAX_TOTAL:
            break
        kept.append(c)
    return kept


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT, size) if Path(FONT).exists() else ImageFont.load_default(size)


def _label(name: str, clip: Clip) -> str:
    short = name if len(name) <= 60 else name[:57] + "..."
    return short if clip.kind == "image" else f"{short}   {span(clip.start + PAD, clip.end - PAD)}"


def _caption(label: str, path: Path) -> None:
    """A see-through picture with the file name and time, laid over the top, clear of player controls."""
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    width = d.textlength(label, font=_font(24))
    d.rounded_rectangle([28, 28, 28 + width + 36, 76], 10, fill=(0, 0, 0, 190))
    d.text((46, 38), label, font=_font(24), fill="white")
    im.save(path)


def _card(text: str, path: Path) -> None:
    """What is shown while an audio recording plays: the words being said."""
    im = Image.new("RGB", (W, H), "#0d1311")
    d = ImageDraw.Draw(im)
    size = 40 if len(text) < 220 else 28
    lines = textwrap.wrap(text, int(1960 / size))[:12]
    height = len(lines) * size * 1.5
    for i, line in enumerate(lines):
        d.text((90, (H - height) / 2 - 20 + i * size * 1.5), line, font=_font(size), fill="#e8eeeb")
    im.save(path)


async def _render(clip: Clip, doc: dict, tmp: Path, n: int) -> Path:
    source, out = library.file_path(doc), tmp / f"{n}.ts"
    length = f"{clip.end - clip.start:.3f}"
    caption, still = tmp / f"{n}.png", tmp / f"{n}.jpg"
    await asyncio.to_thread(_caption, _label(doc["name"], clip), caption)

    if clip.kind == "video":
        picture = ["-ss", f"{clip.start:.3f}", "-t", length, "-i", str(source)]
    else:
        if clip.kind == "image":
            still.write_bytes(await asyncio.to_thread(media.load_image, source, W))
        else:
            await asyncio.to_thread(_card, clip.text, still)
        picture = ["-loop", "1", "-t", length, "-i", str(still)]
    if doc.get("has_audio"):
        sound = ["-ss", f"{clip.start:.3f}", "-t", length, "-i", str(source)]
    else:
        sound = ["-f", "lavfi", "-t", length, "-i", "anullsrc=r=48000:cl=stereo"]

    # Every clip gets the same size, frame rate, colour and sound format, so they can be joined without another encode.
    await media.run(
        *media.ffmpeg(
            *picture, *sound, "-i", str(caption), "-filter_complex",
            f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease:out_range=tv:out_color_matrix=bt709,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30[v];"
            "[v][2:v]overlay=0:0,format=yuv420p,"
            "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709[out];[1:a]aresample=48000:async=1:first_pts=0,apad[snd]",
            "-map", "[out]", "-map", "[snd]", "-t", length, "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-c:a", "aac", "-ac", "2", "-b:a", "128k", "-f", "mpegts", str(out),
        ),
        timeout=180,
    )  # fmt: skip
    return out


def path_for(message_id: str) -> Path:
    return settings().cache_dir / f"reel_{message_id}.mp4"


async def build(message: dict) -> Path:
    """Makes the video for one answer, or returns the one made earlier."""
    target = path_for(message["_id"])
    async with _gate:
        if target.exists():
            return target
        citations = message.get("citations", [])
        ids = list({c["media_id"] for c in citations})
        files = {f["_id"]: f async for f in db().media.find({"_id": {"$in": ids}})}
        clips = plan(citations, files)
        if not clips:
            raise media.MediaError("The files behind this answer are no longer in the library")
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            parts = await asyncio.gather(*(_render(c, files[c.media_id], tmp, i) for i, c in enumerate(clips)))
            # The concat demuxer shifts each part's timestamps; plain joining would leave them overlapping.
            listing = tmp / "parts.txt"
            listing.write_text("".join(f"file '{p}'\n" for p in parts))
            # Written under another name first, so a half-finished video is never served.
            draft = target.with_name(f"draft_{uuid.uuid4().hex}.mp4")
            try:
                await media.run(
                    "ffmpeg", "-hide_banner", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-c", "copy", "-bsf:a", "aac_adtstoasc", "-movflags", "+faststart", str(draft), timeout=120,
                )  # fmt: skip
                draft.replace(target)
            finally:
                draft.unlink(missing_ok=True)
    return target


async def forget(where: dict) -> None:
    """Deletes made videos, so removing a file or a chat also removes clips of it."""
    async for m in db().messages.find(where, {"_id": 1}):
        path_for(m["_id"]).unlink(missing_ok=True)

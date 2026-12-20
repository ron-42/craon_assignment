"""The media library: adding, indexing and removing files."""

import asyncio
import hashlib
import logging
import re
import shutil
from pathlib import Path

from fastapi import UploadFile
from openai import APIConnectionError, APIStatusError, AuthenticationError, PermissionDeniedError, RateLimitError
from pymongo import ReplaceOne
from pymongo.errors import DuplicateKeyError

from . import ai, media
from .config import settings
from .db import VECTOR_INDEX, db, now, publish, redis
from .text import clock

log = logging.getLogger(__name__)

QUEUE, ACTIVE = "ingest:queue", "ingest:active"
MAX_ATTEMPTS = 3
FRAMES_PER_CALL = 6


def file_path(doc: dict) -> Path:
    return settings().media_dir / doc["stored_as"]


def public(doc: dict) -> dict:
    return {
        "id": doc["_id"],
        "name": doc["name"],
        "kind": doc.get("kind"),
        "duration": doc.get("duration", 0),
        "size": doc["size"],
        "status": doc["status"],
        "stage": doc.get("stage", ""),
        "progress": doc.get("progress", 0),
        "error": doc.get("error"),
        "summary": doc.get("summary", ""),
        "created_at": doc["created_at"].isoformat(),
    }


async def update(media_id: str, **fields) -> dict | None:
    doc = await db().media.find_one_and_update({"_id": media_id}, {"$set": fields}, return_document=True)
    if doc:
        await publish({"type": "media", "media": public(doc)})
    return doc


async def add(upload: UploadFile) -> dict:
    """Copy a picked file into the local library folder and queue it for indexing."""
    s = settings()
    s.media_dir.mkdir(parents=True, exist_ok=True)
    name = Path((upload.filename or "untitled").replace("\\", "/")).name[:200]
    size = upload.size or 0
    if size > s.max_file_bytes:
        raise media.MediaError(f"{name} is larger than {s.max_file_bytes // 1024**3} GB")
    if size == 0:
        raise media.MediaError(f"{name} is empty")
    if not media.free_space_ok(s.media_dir, size):
        raise media.MediaError("There is not enough free disk space for this file")

    def digest() -> str:
        upload.file.seek(0)
        return hashlib.file_digest(upload.file, "sha256").hexdigest()

    sha = await asyncio.to_thread(digest)
    if existing := await db().media.find_one({"sha256": sha}):
        return existing
    media_id = sha[:12]
    suffix = Path(name).suffix.lower()
    stored_as = media_id + (suffix if re.fullmatch(r"\.[a-z0-9]{1,8}", suffix) else "")
    target = s.media_dir / stored_as

    def copy() -> None:
        upload.file.seek(0)
        with target.open("wb") as out:
            shutil.copyfileobj(upload.file, out, 1024 * 1024)

    await asyncio.to_thread(copy)
    try:
        info = await media.probe(target)
    except media.MediaError as e:
        target.unlink(missing_ok=True)
        raise media.MediaError(f"{name}: {e}") from e

    doc = {
        "_id": media_id, "sha256": sha, "name": name, "stored_as": stored_as, "size": size,
        "kind": info.kind, "duration": info.duration, "width": info.width, "height": info.height,
        "has_audio": info.has_audio, "status": "queued", "stage": "Waiting", "progress": 0,
        "attempts": 0, "summary": "", "created_at": now(),
    }  # fmt: skip
    try:
        await db().media.insert_one(doc)
    except DuplicateKeyError:  # the same file was added twice at once
        return await db().media.find_one({"sha256": sha})
    # Images take seconds, so they go to the front instead of waiting behind long videos.
    await (redis().rpush if info.kind == "image" else redis().lpush)(QUEUE, media_id)
    await publish({"type": "media", "media": public(doc)})
    return doc


async def retry(media_id: str) -> dict | None:
    doc = await db().media.find_one({"_id": media_id, "status": "failed"})
    if not doc:
        return None
    doc = await update(media_id, status="queued", stage="Waiting", progress=0, error=None, attempts=0)
    await redis().lpush(QUEUE, media_id)
    return doc


async def remove(media_id: str) -> bool:
    """Removes the library's copy and index. The user's original file is never touched."""
    doc = await db().media.find_one_and_delete({"_id": media_id})
    if not doc:
        return False
    await db().segments.delete_many({"media_id": media_id})
    file_path(doc).unlink(missing_ok=True)
    for thumb in settings().cache_dir.glob(f"{media_id}_*.jpg"):
        thumb.unlink(missing_ok=True)
    from . import reel  # imported here because reel uses this module

    await reel.forget({"citations.media_id": media_id})
    await publish({"type": "media_removed", "id": media_id})
    return True


# ---------- indexing ----------


def _note(description: str, visible_text: str) -> str:
    shown = " | ".join(line.strip() for line in visible_text.splitlines() if line.strip())
    return f"{description.strip()}\nVisible text: {shown}" if shown else description.strip()


async def _speech_segments(path: Path, tick) -> list[dict]:
    chunks = await media.speech_chunks(path)

    async def one(c: media.Speech) -> dict:
        text = await ai.transcribe(c.wav)
        await tick(1 / len(chunks))
        return {"kind": "speech", "start": c.start, "end": c.end, "text": text}

    async with asyncio.TaskGroup() as tg:
        tasks = [tg.create_task(one(c)) for c in chunks]
    return [s for t in tasks if (s := t.result())["text"]]


async def _frame_segments(path: Path, duration: float, tick) -> list[dict]:
    frames = await media.key_frames(path, duration)
    batches = [frames[i : i + FRAMES_PER_CALL] for i in range(0, len(frames), FRAMES_PER_CALL)]

    async def one(batch: list[media.Frame]) -> list[ai.FrameNote]:
        notes = await ai.describe_frames(batch)
        await tick(1 / len(batches))
        return notes

    async with asyncio.TaskGroup() as tg:
        tasks = [tg.create_task(one(b)) for b in batches]
    notes = [n for t in tasks for n in t.result()]
    ends = [f.time for f in frames[1:]] + [duration]
    return [
        {"kind": "frame", "start": f.time, "end": max(f.time, end), "text": text}
        for f, end, n in zip(frames, ends, notes, strict=True)
        if (text := _note(n.description, n.visible_text))
    ]


async def index(media_id: str) -> None:
    doc = await db().media.find_one({"_id": media_id})
    if not doc:
        return
    path, kind = file_path(doc), doc["kind"]
    done, last_sent = 0.0, 0.0

    def ticker(weight: float):
        async def tick(part: float) -> None:
            nonlocal done, last_sent
            done += part * weight
            if done - last_sent >= 0.03:
                last_sent = done
                await update(media_id, progress=round(min(done, 0.9), 2))

        return tick

    if kind == "image":
        await update(media_id, status="processing", stage="Looking at the image", progress=0.2)
        jpeg = await asyncio.to_thread(media.load_image, path, 2048)
        note = await ai.describe_image(jpeg)
        segments = [{"kind": "image", "start": None, "end": None, "text": _note(note.description, note.visible_text)}]
    elif kind == "audio":
        await update(media_id, status="processing", stage="Transcribing", progress=0.05)
        segments = await _speech_segments(path, ticker(0.85))
    else:
        stage = "Watching and transcribing" if doc["has_audio"] else "Watching"
        await update(media_id, status="processing", stage=stage, progress=0.05)
        async with asyncio.TaskGroup() as tg:
            jobs = [tg.create_task(_frame_segments(path, doc["duration"], ticker(0.5 if doc["has_audio"] else 0.85)))]
            if doc["has_audio"]:
                jobs.append(tg.create_task(_speech_segments(path, ticker(0.35))))
        segments = sorted((s for j in jobs for s in j.result()), key=lambda s: s["start"])

    if not segments:
        segments = [{"kind": "speech", "start": 0.0, "end": doc["duration"], "text": "No speech was detected in this recording."}]

    await update(media_id, stage="Building the index", progress=0.92)
    listing = "\n".join(f"{clock(s['start'])} {s['kind']}: {s['text']}" for s in segments)
    summary, vectors = await asyncio.gather(
        ai.summarise(doc["name"], kind, listing),
        ai.embed([f"{doc['name']}\n{s['text']}"[:20_000] for s in segments]),
    )
    rows = [
        {"_id": f"{media_id}:{i}", "media_id": media_id, "media_name": doc["name"], "embedding": v, **s}
        for i, (s, v) in enumerate(zip(segments, vectors, strict=True))
    ]
    await db().segments.delete_many({"media_id": media_id})  # makes a retry safe
    await db().segments.bulk_write([ReplaceOne({"_id": r["_id"]}, r, upsert=True) for r in rows], ordered=False)
    await _wait_until_searchable(media_id, vectors[-1])
    if not await update(media_id, status="ready", stage="", progress=1, summary=summary, error=None):
        await db().segments.delete_many({"media_id": media_id})  # removed while it was being indexed


async def _wait_until_searchable(media_id: str, vector: list[float]) -> None:
    """The search index follows writes with a short delay, so "ready" must mean findable."""
    stage = {"index": VECTOR_INDEX, "path": "embedding", "queryVector": vector, "limit": 1, "exact": True,
             "filter": {"media_id": media_id}}  # fmt: skip
    for _ in range(60):
        if await (await db().segments.aggregate([{"$vectorSearch": stage}])).to_list():
            return
        await asyncio.sleep(0.25)
    log.warning("%s was not searchable after 15 seconds", media_id)


def explain_error(e: BaseException) -> tuple[str, bool]:
    """A message for the user, and whether a retry could help."""
    while isinstance(e, BaseExceptionGroup):
        e = e.exceptions[0]
    if isinstance(e, media.MediaError):
        return str(e), False
    if isinstance(e, (AuthenticationError, PermissionDeniedError)):
        return "OpenAI rejected the API key. Check OPENAI_API_KEY in .env, then retry.", False
    if isinstance(e, RateLimitError):
        if getattr(e, "code", None) == "insufficient_quota":
            return "The OpenAI account is out of credit.", False
        return "OpenAI is limiting requests right now. Try again in a minute.", True
    if isinstance(e, APIConnectionError):
        return "Could not reach OpenAI. Check the internet connection.", True
    if isinstance(e, APIStatusError):
        return f"OpenAI returned an error ({e.status_code}).", e.status_code >= 500
    return "Something went wrong while processing this file.", True


async def process(media_id: str) -> None:
    while True:
        doc = await db().media.find_one_and_update(
            {"_id": media_id}, {"$inc": {"attempts": 1}}, return_document=True
        )
        if not doc:
            return
        try:
            return await index(media_id)
        except Exception as e:  # one bad file must not stop the worker
            log.exception("indexing %s failed (attempt %s)", media_id, doc["attempts"])
            message, transient = explain_error(e)
            if not transient or doc["attempts"] >= MAX_ATTEMPTS:
                await update(media_id, status="failed", stage="", error=message)
                return
            await update(media_id, stage="Retrying")
            await asyncio.sleep(3 * doc["attempts"])

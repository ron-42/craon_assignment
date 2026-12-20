import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import ai, chat, library, media, reel
from .config import settings
from .db import EVENTS, db, ensure_indexes, redis, wait_for_search
from .mcp_server import mcp
from .search import read

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings().media_dir.mkdir(parents=True, exist_ok=True)
    settings().cache_dir.mkdir(parents=True, exist_ok=True)
    await ensure_indexes()
    await wait_for_search()
    if settings().openai_api_key:
        await ai.warm_up()
    async with mcp.session_manager.run():
        yield


mcp_app = mcp.streamable_http_app()  # creates the session manager used above
app = FastAPI(title="Media assistant", lifespan=lifespan)


@app.middleware("http")
async def same_origin_only(request: Request, call_next):
    """The API has no login because it only listens on this computer. This stops other websites
    that are open in the user's browser from sending it requests."""
    origin = request.headers.get("origin")
    if origin and origin not in settings().allowed_origins:
        return JSONResponse({"detail": "This origin is not allowed"}, 403)
    return await call_next(request)


app.add_middleware(
    CORSMiddleware, allow_origins=settings().allowed_origins, allow_methods=["*"], allow_headers=["*"]
)


def sse(events: AsyncIterator[dict]) -> StreamingResponse:
    async def body() -> AsyncIterator[str]:
        async for e in events:
            yield f"data: {json.dumps(e)}\n\n"

    return StreamingResponse(body(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/api/health")
async def health() -> dict:
    await asyncio.gather(db().command("ping"), redis().ping())
    return {"ok": True, "has_key": bool(settings().openai_api_key), "model": settings().agent_model, "effort": settings().agent_effort}


@app.get("/api/events")
async def events() -> StreamingResponse:
    async def body() -> AsyncIterator[str]:
        async with redis().pubsub() as ps:
            await ps.subscribe(EVENTS)
            yield ": connected\n\n"
            while True:
                m = await ps.get_message(ignore_subscribe_messages=True, timeout=15)
                yield f"data: {m['data']}\n\n" if m else ": still here\n\n"

    return StreamingResponse(body(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


# ---------- media ----------


@app.get("/api/media")
async def list_media() -> list[dict]:
    return [library.public(d) async for d in db().media.find().sort("created_at", -1)]


@app.post("/api/media")
async def add_media(files: list[UploadFile]) -> dict:
    added, errors = [], []
    for f in files:
        try:
            added.append(library.public(await library.add(f)))
        except media.MediaError as e:
            errors.append(str(e))
    return {"added": added, "errors": errors}


async def find_media(media_id: str) -> dict:
    if doc := await db().media.find_one({"_id": media_id}):
        return doc
    raise HTTPException(404, "This file is no longer in the library")


@app.delete("/api/media/{media_id}", status_code=204)
async def delete_media(media_id: str) -> None:
    await find_media(media_id)
    await library.remove(media_id)


@app.post("/api/media/{media_id}/retry")
async def retry_media(media_id: str) -> dict:
    if doc := await library.retry(media_id):
        return library.public(doc)
    raise HTTPException(409, "Only a failed file can be retried")


@app.get("/api/media/{media_id}/moments")
async def media_moments(media_id: str) -> list[dict]:
    """The transcript and frame descriptions, for reading along in the viewer."""
    await find_media(media_id)
    rows, _ = await read(media_id, None, None, limit=3000)
    return [{k: r[k] for k in ("kind", "start", "end", "text")} for r in rows]


@app.get("/api/media/{media_id}/file")
async def media_file(media_id: str) -> FileResponse:
    doc = await find_media(media_id)
    return FileResponse(library.file_path(doc), headers={"X-Content-Type-Options": "nosniff", "Content-Security-Policy": "sandbox"})


@app.get("/api/media/{media_id}/thumb")
async def thumb(media_id: str, t: Annotated[float, Query(ge=0)] = 0, size: Annotated[int, Query(ge=64, le=2048)] = 480) -> FileResponse:
    """A JPEG of the image, or of the video at time t. Also makes HEIC photos viewable in any browser."""
    doc = await find_media(media_id)
    if doc["kind"] == "audio":
        raise HTTPException(404, "Audio has no picture")
    t = round(min(t, max(doc["duration"] - 0.2, 0)), 1)
    target = settings().cache_dir / f"{media_id}_{t}_{size}.jpg"
    if not target.exists():
        try:
            if doc["kind"] == "image":
                data = await asyncio.to_thread(media.load_image, library.file_path(doc), size)
            else:
                data = await media.frame_at(library.file_path(doc), t, size)
        except media.MediaError as e:
            raise HTTPException(422, str(e)) from e
        if not data:
            raise HTTPException(404, "There is no frame at that time")
        target.write_bytes(data)
    return FileResponse(target, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


# ---------- chats ----------


class NewMessage(BaseModel):
    text: str = Field(min_length=1, max_length=8000)
    media_ids: list[str] = Field(default=[], description="Files to use. Empty means all of them")


class Decision(BaseModel):
    request_id: str
    approved: bool


async def find_chat(chat_id: str) -> dict:
    if doc := await db().chats.find_one({"_id": chat_id}):
        return doc
    raise HTTPException(404, "This chat no longer exists")


def chat_row(c: dict) -> dict:
    return {"id": c["_id"], "title": c["title"], "updated_at": c["updated_at"].isoformat()}


@app.get("/api/chats")
async def list_chats() -> list[dict]:
    return [chat_row(c) async for c in db().chats.find().sort("updated_at", -1).limit(200)]


@app.post("/api/chats")
async def create_chat() -> dict:
    return chat_row(await chat.create())


@app.get("/api/chats/{chat_id}")
async def get_chat(chat_id: str) -> dict:
    row = chat_row(await find_chat(chat_id))
    running = await chat.is_running(chat_id)
    return {**row, "running": running, "messages": await chat.history(chat_id)}


@app.delete("/api/chats/{chat_id}", status_code=204)
async def delete_chat(chat_id: str) -> None:
    await find_chat(chat_id)
    try:
        await chat.delete(chat_id)
    except chat.Busy:
        raise HTTPException(409, "Wait for the current answer to finish") from None


@app.post("/api/chats/{chat_id}/messages")
async def send_message(chat_id: str, body: NewMessage) -> StreamingResponse:
    await find_chat(chat_id)
    if not body.text.strip():
        raise HTTPException(422, "Type a question first")
    try:
        return sse(await chat.start(chat_id, body.text.strip(), body.media_ids))
    except chat.Busy:
        raise HTTPException(409, "Still answering the previous message") from None


@app.post("/api/chats/{chat_id}/approval")
async def decide(chat_id: str, body: Decision) -> StreamingResponse:
    await find_chat(chat_id)
    try:
        return sse(await chat.start(chat_id, approval=(body.request_id, body.approved)))
    except chat.Busy:
        raise HTTPException(409, "Still answering the previous message") from None
    except chat.NotWaiting:
        raise HTTPException(409, "This request was already answered") from None


async def find_answer(message_id: str) -> dict:
    if doc := await db().messages.find_one({"_id": message_id, "role": "assistant"}):
        return doc
    raise HTTPException(404, "This answer no longer exists")


@app.post("/api/messages/{message_id}/reel")
async def make_reel(message_id: str) -> dict:
    """One video made of the moments this answer cites."""
    try:
        path = await reel.build(await find_answer(message_id))
    except media.MediaError as e:
        raise HTTPException(422, str(e)) from e
    return {"size": path.stat().st_size}


@app.get("/api/messages/{message_id}/reel")
async def get_reel(message_id: str, download: bool = False) -> FileResponse:
    path = reel.path_for((await find_answer(message_id))["_id"])
    if not path.exists():
        raise HTTPException(404, "This clip has not been made yet")
    kind = "attachment" if download else "inline"
    return FileResponse(path, media_type="video/mp4", filename="cited-moments.mp4", content_disposition_type=kind)


app.mount("/", mcp_app)  # serves /mcp; last, because it matches every other path

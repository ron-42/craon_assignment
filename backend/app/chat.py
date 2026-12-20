"""Runs agent turns and keeps the conversation the user sees."""

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from functools import lru_cache

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.mongodb import MongoDBSaver
from langgraph.types import Command
from pymongo import MongoClient

from . import agent, reel
from .config import settings
from .db import db, now, redis
from .library import explain_error

log = logging.getLogger(__name__)
_running: set[asyncio.Task] = set()


class Busy(Exception):
    """This chat is still answering the previous message."""


class NotWaiting(Exception):
    """There is no matching approval to answer."""


@lru_cache
def saver() -> MongoDBSaver:
    return MongoDBSaver(MongoClient(settings().mongo_url), db_name=settings().mongo_db)


@lru_cache
def graph():
    return agent.build(saver())


def _config(chat_id: str) -> dict:
    return {"configurable": {"thread_id": chat_id}, "recursion_limit": 40}


def public_message(m: dict) -> dict:
    out = {k: v for k, v in m.items() if k not in ("_id", "chat_id", "created_at")}
    return {"id": m["_id"], "created_at": m["created_at"].isoformat(), **out}


async def create(title: str = "New chat") -> dict:
    doc = {"_id": uuid.uuid4().hex, "title": title, "created_at": now(), "updated_at": now()}
    await db().chats.insert_one(doc)
    return doc


async def history(chat_id: str) -> list[dict]:
    rows = await db().messages.find({"chat_id": chat_id}).sort("created_at", 1).to_list()
    return [public_message(m) for m in rows]


async def is_running(chat_id: str) -> bool:
    return bool(await redis().exists(f"chat-lock:{chat_id}"))


async def delete(chat_id: str) -> None:
    if await is_running(chat_id):
        raise Busy
    await reel.forget({"chat_id": chat_id})
    await db().chats.delete_one({"_id": chat_id})
    await db().messages.delete_many({"chat_id": chat_id})
    await saver().adelete_thread(chat_id)


async def _save(chat_id: str, role: str, text: str, **extra) -> dict:
    doc = {"_id": uuid.uuid4().hex, "chat_id": chat_id, "role": role, "text": text, "created_at": now(), **extra}
    await db().messages.insert_one(doc)
    return public_message(doc)


async def _pending(chat_id: str):
    snapshot = await graph().aget_state(_config(chat_id))
    return snapshot.interrupts[0] if snapshot.interrupts else None


async def start(
    chat_id: str,
    text: str = "",
    media_ids: list[str] | None = None,
    approval: tuple[str, bool] | None = None,
) -> AsyncIterator[dict]:
    """Checks the request and starts the turn. The turn runs in its own task, so it finishes and is
    saved even if the browser disconnects. Returns the live events."""
    lock, token = f"chat-lock:{chat_id}", uuid.uuid4().hex
    if not await redis().set(lock, token, nx=True, ex=settings().turn_timeout_seconds + 30):
        raise Busy
    try:
        pending = await _pending(chat_id)
        if approval:
            request_id, approved = approval
            if not pending or pending.id != request_id or pending.value["type"] != "approval":
                raise NotWaiting
            command = Command(resume={"approved": approved, "text": ""})
        else:
            if pending:
                # A typed reply answers a clarification. For an approval, only the button means yes.
                command = Command(resume={"approved": False, "text": text})
            else:
                command = await _new_turn(media_ids)
                command["messages"] = [HumanMessage(text)]
        if pending:
            choice = None if pending.value["type"] == "clarification" else "approved" if approval and approval[1] else "declined"
            await db().messages.update_one({"chat_id": chat_id, "request.id": pending.id}, {"$set": {"request.resolved": choice or "answered"}})
        if text:
            await _save(chat_id, "user", text)
            await db().chats.update_one({"_id": chat_id, "title": "New chat"}, {"$set": {"title": " ".join(text.split())[:70]}})
        await db().chats.update_one({"_id": chat_id}, {"$set": {"updated_at": now()}})
    except BaseException:
        await redis().delete(lock)
        raise

    queue: asyncio.Queue[dict | None] = asyncio.Queue()

    async def work() -> None:
        try:
            async with asyncio.timeout(settings().turn_timeout_seconds):
                await _turn(chat_id, command, queue)
        except Exception as e:
            log.exception("turn failed in chat %s", chat_id)
            why = "This took too long, so it was stopped." if isinstance(e, TimeoutError) else explain_error(e)[0]
            if why.endswith("processing this file."):
                why = "Something went wrong while answering. Please try again."
            queue.put_nowait({"type": "done", "message": await _save(chat_id, "assistant", why, outcome="error", citations=[])})
        finally:
            if await redis().get(lock) == token:
                await redis().delete(lock)
            queue.put_nowait(None)

    task = asyncio.create_task(work())
    _running.add(task)
    task.add_done_callback(_running.discard)

    async def events() -> AsyncIterator[dict]:
        while (event := await queue.get()) is not None:
            yield event

    return events()


async def _new_turn(media_ids: list[str] | None) -> dict:
    where: dict = {"status": "ready"}
    if media_ids:
        where["_id"] = {"$in": media_ids}
    scope = [m["_id"] async for m in db().media.find(where, {"_id": 1})]
    return {"media_ids": scope, "steps": 0, "approved": [], "repaired": False, "answer": "", "outcome": "", "citations": []}


async def _turn(chat_id: str, command, queue: asyncio.Queue) -> None:
    began = time.perf_counter()
    first_word: float | None = None
    streamed = False
    async for mode, data in graph().astream(command, _config(chat_id), stream_mode=["messages", "custom"]):
        if mode == "custom":
            if streamed and data["type"] in ("status", "reset"):
                queue.put_nowait({"type": "reset"})  # text before a tool call was not the answer
                streamed, first_word = False, None
            if data["type"] != "reset":
                queue.put_nowait(data)
        elif mode == "messages":
            chunk, meta = data
            if meta.get("langgraph_node") == "agent" and chunk.type == "AIMessageChunk" and chunk.text:
                first_word = first_word or time.perf_counter() - began
                streamed = True
                queue.put_nowait({"type": "token", "text": chunk.text})

    seconds = round(time.perf_counter() - began, 2)
    snapshot = await graph().aget_state(_config(chat_id))
    if snapshot.interrupts:
        waiting = snapshot.interrupts[0]
        kind = waiting.value["type"]
        text = waiting.value.get("question", "I need your approval before I continue.")
        extra = {"outcome": kind, "citations": [], "request": {"id": waiting.id, "resolved": None, **waiting.value}}
    else:
        v = snapshot.values
        text = v["answer"]
        extra = {"outcome": v["outcome"], "citations": v["citations"]}
    timing = {"total": seconds, "first_word": round(first_word or seconds, 2)}
    queue.put_nowait({"type": "done", "message": await _save(chat_id, "assistant", text, timing=timing, **extra)})


async def ask(chat_id: str, text: str, media_ids: list[str] | None = None) -> dict:
    """One whole turn, without streaming. Used by MCP and the evaluation."""
    message: dict = {}
    async for event in await start(chat_id, text, media_ids):
        if event["type"] == "done":
            message = event["message"]
    return message

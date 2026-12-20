"""What other AI clients can use, at http://localhost:8000/mcp.

Everything here is read-only. An MCP client can ask a question that leads to a deletion or a long scan,
but the approval itself can only be given by a person in the web app."""

from typing import Annotated

from mcp.server import MCPServer
from pydantic import BaseModel, Field

from . import chat, library
from .db import db
from .search import read, search
from .text import span

mcp = MCPServer(
    "media-assistant",
    instructions=(
        "Search and question the user's local library of images, videos and audio. Use ask for a finished, cited "
        "answer. Use search_media or read_media to work with the raw moments yourself. Times are in seconds."
    ),
)


class File(BaseModel):
    id: str
    name: str
    kind: str
    duration: float
    status: str
    summary: str


class Moment(BaseModel):
    media_id: str
    media_name: str
    kind: str
    start: float | None
    end: float | None
    time: str
    text: str


class Answer(BaseModel):
    status: str = Field(description="answered, unknown, uncited, clarification, approval or error")
    text: str
    citations: list[Moment]
    conversation_id: str = Field(description="Pass this back to ask a follow-up or to answer a clarification")
    options: list[str] = []


def _moment(r: dict) -> Moment:
    keep = {k: r[k] for k in ("media_id", "media_name", "kind", "start", "end", "text")}
    return Moment(**keep, time=span(r["start"], r["end"]))


async def _ready(media_ids: list[str] | None) -> list[str]:
    where: dict = {"status": "ready"}
    if media_ids:
        where["_id"] = {"$in": media_ids}
    return [m["_id"] async for m in db().media.find(where, {"_id": 1})]


@mcp.tool()
async def list_media() -> list[File]:
    """List the files in the library with a short summary of each."""
    docs = await db().media.find().sort("created_at", 1).to_list()
    return [File(**{k: v for k, v in library.public(d).items() if k in File.model_fields}) for d in docs]


@mcp.tool()
async def search_media(
    query: str, media_ids: list[str] | None = None, limit: Annotated[int, Field(ge=1, le=30)] = 8
) -> list[Moment]:
    """Find moments in speech, video frames and images, by meaning and by exact words."""
    return [_moment(r) for r in await search(query, await _ready(media_ids), limit)]


@mcp.tool()
async def read_media(media_id: str, start: float | None = None, end: float | None = None) -> list[Moment]:
    """Read the transcript and frame descriptions of one file in time order. Returns at most 150 moments;
    to continue, pass the last end time as start."""
    rows, _ = await read(media_id, start, end)
    return [_moment(r) for r in rows]


@mcp.tool()
async def ask(question: str, media_ids: list[str] | None = None, conversation_id: str | None = None) -> Answer:
    """Ask the assistant a question and get a cited answer. If status is clarification, call again with the same
    conversation_id and the reply as the question. If status is approval, the user must decide in the web app."""
    if conversation_id and not await db().chats.find_one({"_id": conversation_id}):
        raise ValueError("Unknown conversation_id")
    chat_id = conversation_id or (await chat.create())["_id"]
    try:
        m = await chat.ask(chat_id, question, media_ids)
    except chat.Busy:
        raise ValueError("This conversation is still answering the previous question") from None
    text = m["text"]
    if m["outcome"] == "approval":
        text = "This needs the user's approval. Ask them to open this chat at http://localhost:3000 and decide there."
    return Answer(
        status=m["outcome"],
        text=text,
        citations=[_moment(c) for c in m["citations"]],
        conversation_id=chat_id,
        options=m.get("request", {}).get("options", []),
    )

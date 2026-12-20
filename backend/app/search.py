"""Hybrid search: meaning (vectors) and exact words (full text), merged by rank."""

import asyncio

from . import ai
from .db import TEXT_INDEX, VECTOR_INDEX, db

RRF_K = 60
FIELDS = {"embedding": 0}


def merge_ranks(*rankings: list[dict], limit: int) -> list[dict]:
    """Reciprocal rank fusion: no score calibration needed between the two searches."""
    scores: dict[str, float] = {}
    docs: dict[str, dict] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            scores[doc["_id"]] = scores.get(doc["_id"], 0) + 1 / (RRF_K + rank + 1)
            docs[doc["_id"]] = doc
    best = sorted(scores, key=scores.__getitem__, reverse=True)[:limit]
    return [docs[i] for i in best]


async def search(query: str, media_ids: list[str], limit: int = 8) -> list[dict]:
    if not media_ids or not query.strip():
        return []
    pool = limit * 3

    async def by_meaning() -> list[dict]:
        vector = await ai.embed_query(query)
        stage = {"index": VECTOR_INDEX, "path": "embedding", "queryVector": vector, "limit": pool,
                 "numCandidates": 300, "filter": {"media_id": {"$in": media_ids}}}  # fmt: skip
        return await (await db().segments.aggregate([{"$vectorSearch": stage}, {"$project": FIELDS}])).to_list()

    async def by_words() -> list[dict]:
        compound = {
            "must": [{"text": {"query": query, "path": ["text", "media_name"]}}],
            "filter": [{"in": {"path": "media_id", "value": media_ids}}],
        }
        pipeline = [{"$search": {"index": TEXT_INDEX, "compound": compound}}, {"$limit": pool}, {"$project": FIELDS}]
        return await (await db().segments.aggregate(pipeline)).to_list()

    return merge_ranks(*await asyncio.gather(by_meaning(), by_words()), limit=limit)


async def read(media_id: str, start: float | None, end: float | None, limit: int = 150) -> tuple[list[dict], bool]:
    """Everything indexed for one file in time order, and whether the result was cut short."""
    where: dict = {"media_id": media_id}
    if start is not None:
        where["end"] = {"$gte": start}
    if end is not None:
        where["start"] = {"$lte": end}
    rows = await db().segments.find(where, FIELDS).sort("start", 1).limit(limit + 1).to_list()
    return rows[:limit], len(rows) > limit

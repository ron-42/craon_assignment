"""MongoDB holds everything durable. Redis holds the job queue, live events, locks and caches."""

import asyncio
import json
import logging
from datetime import UTC, datetime
from functools import lru_cache

from pymongo import ASCENDING, AsyncMongoClient
from pymongo.errors import CollectionInvalid, OperationFailure
from pymongo.operations import SearchIndexModel
from redis.asyncio import Redis

from .config import settings

log = logging.getLogger(__name__)

VECTOR_INDEX = "segments_vector"
TEXT_INDEX = "segments_text"
EVENTS = "events"


@lru_cache
def mongo() -> AsyncMongoClient:
    return AsyncMongoClient(settings().mongo_url, tz_aware=True)


def db():
    return mongo()[settings().mongo_db]


@lru_cache
def redis() -> Redis:
    # The socket timeout must be longer than any blocking read (the worker's queue, the event stream).
    return Redis.from_url(settings().redis_url, decode_responses=True, socket_timeout=60, health_check_interval=30)


def now() -> datetime:
    return datetime.now(UTC)


async def publish(event: dict) -> None:
    await redis().publish(EVENTS, json.dumps(event))


async def ensure_indexes() -> None:
    try:
        await db().create_collection("segments")
    except CollectionInvalid:
        pass
    await db().segments.create_index([("media_id", ASCENDING), ("start", ASCENDING)])
    await db().media.create_index("sha256", unique=True)
    await db().messages.create_index([("chat_id", ASCENDING), ("created_at", ASCENDING)])

    wanted = [
        SearchIndexModel(
            name=VECTOR_INDEX,
            type="vectorSearch",
            definition={
                "fields": [
                    {
                        "type": "vector",
                        "path": "embedding",
                        "numDimensions": settings().embed_dims,
                        "similarity": "cosine",
                    },
                    {"type": "filter", "path": "media_id"},
                ]
            },
        ),
        SearchIndexModel(
            name=TEXT_INDEX,
            definition={
                "mappings": {
                    "dynamic": False,
                    "fields": {
                        "text": {"type": "string", "analyzer": "lucene.english"},
                        "media_name": {"type": "string"},
                        "media_id": {"type": "token"},
                    },
                }
            },
        ),
    ]
    # mongot can take a few seconds to accept commands after mongod is up.
    for attempt in range(30):
        try:
            have = {i["name"] async for i in await db().segments.list_search_indexes()}
            missing = [m for m in wanted if m.document["name"] not in have]
            if missing:
                await db().segments.create_search_indexes(missing)
            break
        except OperationFailure as e:
            if attempt == 29:
                raise
            log.info("search service not ready yet: %s", e)
            await asyncio.sleep(2)


async def wait_for_search(timeout: float = 90) -> None:
    async with asyncio.timeout(timeout):
        while True:
            try:
                found = [i async for i in await db().segments.list_search_indexes()]
                if len(found) >= 2 and all(i.get("queryable") for i in found):
                    return
            except OperationFailure:
                pass
            await asyncio.sleep(1)

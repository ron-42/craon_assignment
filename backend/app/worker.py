"""Indexes files from the Redis queue. A job stays on the ACTIVE list until it finishes,
so a file that was in progress when the process stopped is picked up again on restart."""

import asyncio
import logging
import signal

from redis.exceptions import RedisError

from .db import redis, wait_for_search
from .library import ACTIVE, QUEUE, process

log = logging.getLogger("worker")
PARALLEL_FILES = 4


async def loop() -> None:
    while True:
        try:
            media_id = await redis().blmove(QUEUE, ACTIVE, 5, "RIGHT", "LEFT")
        except RedisError as e:
            log.warning("queue unavailable, trying again: %s", e)
            await asyncio.sleep(2)
            continue
        if media_id:
            log.info("indexing %s", media_id)
            await process(media_id)
            await redis().lrem(ACTIVE, 0, media_id)


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    await wait_for_search()
    while await redis().lmove(ACTIVE, QUEUE, "RIGHT", "RIGHT"):
        pass
    log.info("ready")
    tasks = [asyncio.create_task(loop()) for _ in range(PARALLEL_FILES)]
    for sig in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, lambda: [t.cancel() for t in tasks])
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for r in results:
        if isinstance(r, Exception):
            raise r  # let Docker restart the worker


if __name__ == "__main__":
    asyncio.run(main())

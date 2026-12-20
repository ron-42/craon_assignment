"""Scores the running app on the sample files and writes eval/RESULTS.md.

    docker compose run --rm eval              # every case once
    docker compose run --rm eval --repeat 3   # more reliable numbers

Scoring is done by rules, not by another model, so the same answer always gets the same score:
  correct    every expected fact is in the answer, and the agent took the right kind of decision
  citations  every expected file and time range is cited, and no citation points to an unrelated file
"""

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

import httpx2 as httpx

HERE = Path(__file__).parent
API = os.environ.get("API_URL", "http://localhost:8000")
PASS_MARK = 0.9


async def add_samples(http: httpx.AsyncClient) -> tuple[dict[str, str], float | None]:
    """Adds the samples if needed. Returns their ids, and how long indexing took if it was needed."""
    known = {m["id"] for m in (await http.get("/api/media")).json()}
    began = time.perf_counter()
    paths = [p for p in sorted((HERE / "samples").iterdir()) if p.suffix in (".png", ".jpg", ".mp4", ".mp3")]
    reply = (await http.post("/api/media", files=[("files", (p.name, p.read_bytes())) for p in paths])).json()
    if reply["errors"]:
        sys.exit(f"Could not add the samples: {reply['errors']}")
    ids = {m["id"]: p.name for p, m in zip(paths, reply["added"], strict=True)}
    while True:
        mine = [m for m in (await http.get("/api/media")).json() if m["id"] in ids]
        if failed := [m for m in mine if m["status"] == "failed"]:
            sys.exit(f"Indexing failed: {failed[0]['name']}: {failed[0]['error']}")
        if all(m["status"] == "ready" for m in mine):
            return {name: i for i, name in ids.items()}, None if set(ids) <= known else time.perf_counter() - began
        await asyncio.sleep(0.5)


async def ask(http: httpx.AsyncClient, chat: str, text: str, media_ids: list[str]) -> dict:
    began, first = time.perf_counter(), None
    async with http.stream("POST", f"/api/chats/{chat}/messages", json={"text": text, "media_ids": media_ids}) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            if event["type"] == "reset":
                first = None
            elif event["type"] == "token":
                first = first or time.perf_counter() - began
            elif event["type"] == "done":
                total = time.perf_counter() - began
                return {**event["message"], "first": first or total, "total": total}
    raise RuntimeError("The answer stream ended early")


def cites(citations: list[dict], want: list) -> bool:
    name, *window = want
    return any(
        c["media_name"] == name and (not window or (c["start"] is not None and c["start"] < window[1] and c["end"] > window[0]))
        for c in citations
    )


def score(case: dict, m: dict) -> list[str]:
    """What is wrong with the answer. Empty means it passed."""
    problems = []
    text = m["text"].replace("’", "'")
    if m["outcome"] not in case.get("outcome", ["answered"]):
        problems.append(f"outcome was {m['outcome']}")
    problems += [f"missing “{x}”" for x in case.get("expect", []) if not re.search(x, text, re.IGNORECASE)]
    for want in case.get("cite", []):
        if not cites(m["citations"], want):
            problems.append(f"no citation for {want[0]}" + (f" {want[1]}–{want[2]} s" if len(want) > 1 else ""))
    if "cite" in case:
        allowed = {w[0] for w in case["cite"]}
        problems += [f"unrelated citation {c['media_name']}" for c in m["citations"] if c["media_name"] not in allowed]
    return problems


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--only", help="run only cases whose id contains this")
    parser.add_argument("--out", type=Path, default=HERE / "RESULTS.md")
    args = parser.parse_args()
    cases = [c for c in json.loads((HERE / "cases.json").read_text()) if not args.only or args.only in c["id"]]

    async with httpx.AsyncClient(base_url=API, timeout=300) as http:
        health = (await http.get("/api/health")).json()
        ids, indexing = await add_samples(http)
        gate = asyncio.Semaphore(3)  # enough to be quick, few enough not to distort the timings

        async def one(case: dict) -> tuple[dict, dict, list[str]]:
            async with gate:
                chat = (await http.post("/api/chats")).json()["id"]
                try:
                    for text in case["ask"]:
                        m = await ask(http, chat, text, list(ids.values()))
                finally:
                    await http.delete(f"/api/chats/{chat}")
            problems = score(case, m)
            print(f"{'ok  ' if not problems else 'FAIL'} {case['id']:<18} {m['total']:5.1f}s  {'; '.join(problems)}")
            if problems:
                print(f"       {m['text']!r} {[(c['media_name'], c['start'], c['end']) for c in m['citations']]}")
            return case, m, problems

        rows = await asyncio.gather(*(one(c) for _ in range(args.repeat) for c in cases))

    by_type = defaultdict(list)
    for case, m, problems in rows:
        by_type[case["type"]].append((m, problems))
    passed = sum(not p for _, _, p in rows)
    with_cites = [(c, p) for c, _, p in rows if "cite" in c]
    cited = sum(not any("citation" in x for x in p) for _, p in with_cites)
    right = sum(not any("citation" not in x for x in p) for _, _, p in rows)
    first, total = (sorted(m[k] for _, m, _ in rows) for k in ("first", "total"))

    def at(values: list[float], q: float) -> str:
        return f"{values[min(len(values) - 1, round(q * (len(values) - 1)))]:.1f} s"

    report = [
        "# Evaluation results",
        "",
        f"{date.today()} · agent model `{health['model']}`, effort `{health['effort']}` · {len(cases)} cases × {args.repeat} · made by `eval/run.py`",
        "",
        "| Measure | Result |",
        "|---|---|",
        f"| Fully passed | {passed}/{len(rows)} ({passed / len(rows):.0%}) |",
        f"| Right answer or decision | {right}/{len(rows)} |",
        f"| Right citations | {cited}/{len(with_cites)} |",
        f"| First word, median / 90th percentile | {at(first, 0.5)} / {at(first, 0.9)} |",
        f"| Full answer, median / 90th percentile | {at(total, 0.5)} / {at(total, 0.9)} |",
        *([f"| Indexing all samples | {indexing:.0f} s |"] if indexing else []),
        "",
        "| Type | Passed | Median time |",
        "|---|---|---|",
        *(
            f"| {t} | {sum(not p for _, p in r)}/{len(r)} | {statistics.median(m['total'] for m, _ in r):.1f} s |"
            for t, r in by_type.items()
        ),
    ]
    if failures := [(c, m, p) for c, m, p in rows if p]:
        report += ["", "## Failures", ""]
        report += [f"- **{c['id']}**: {'; '.join(p)}. Answer: “{' '.join(m['text'].split())}”" for c, m, p in failures]
    print("\n" + "\n".join(report[4:]))
    if not args.only:
        args.out.write_text("\n".join(report) + "\n")
    sys.exit(0 if passed / len(rows) >= PASS_MARK else 1)


asyncio.run(main())

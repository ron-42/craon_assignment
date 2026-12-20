"""Small text helpers shared by the agent, the index and the tests."""

import re

MARKER = re.compile(r"\[((?:E\d+|[0-9a-f]{12})(?:\s*[,;]\s*(?:E\d+|[0-9a-f]{12}))*)\]")


def clock(seconds: float | None) -> str:
    if seconds is None:
        return ""
    s = int(seconds)
    return f"{s // 3600}:{s // 60 % 60:02}:{s % 60:02}" if s >= 3600 else f"{s // 60:02}:{s % 60:02}"


def span(start: float | None, end: float | None) -> str:
    if start is None:
        return ""
    return clock(start) if end is None or int(end) <= int(start) else f"{clock(start)}–{clock(end)}"


def cited_ids(text: str) -> list[str]:
    """Citation ids in order of first use. Accepts both [E1][E2] and [E1, E2]."""
    found = [i for group in MARKER.findall(text) for i in re.split(r"\s*[,;]\s*", group)]
    return list(dict.fromkeys(found))


def keep_known_citations(text: str, known: set[str]) -> str:
    """Rewrites every marker as [E1][E2] and removes ids that do not exist."""

    def fix(m: re.Match) -> str:
        return "".join(f"[{i}]" for i in re.split(r"\s*[,;]\s*", m[1]) if i in known)

    return re.sub(r" +([.,;:!?])", r"\1", MARKER.sub(fix, text)).strip()

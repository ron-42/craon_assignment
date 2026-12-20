"""The agent's control flow with a scripted model: no network, database or API key."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app import agent, library

VIDEO, AUDIO = "aaaaaaaaaaaa", "bbbbbbbbbbbb"
FILES = [
    {"_id": VIDEO, "name": "tour.mp4", "kind": "video", "duration": 600.0, "summary": "A tour", "stored_as": "x.mp4"},
    {"_id": AUDIO, "name": "call.mp3", "kind": "audio", "duration": 60.0, "summary": "A call", "stored_as": "x.mp3"},
]
HIT = {"_id": f"{AUDIO}:0", "media_id": AUDIO, "media_name": "call.mp3", "kind": "speech", "start": 3.0, "end": 9.0, "text": "March ninth"}


def call(name: str, id: str = "c1", **args) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": id}])


SEARCH = call("search_media", query="launch", media_ids=None)


class Script:
    """Plays back prepared replies and records what the model was sent."""

    def __init__(self, *replies):
        self.replies, self.seen, self.tools = list(replies), [], []

    def bind_tools(self, tools, **_):
        self.tools.append([t.__name__ for t in tools])
        return self

    async def ainvoke(self, prompt):
        self.seen.append(prompt)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0].model_copy(update={"id": None})


@pytest.fixture
def run(monkeypatch):
    removed = []

    async def files(_state):
        return [f for f in FILES if f["_id"] not in removed]

    async def remove(media_id):
        removed.append(media_id)
        return True

    async def search(_query, _ids, limit=8):
        return [HIT]

    monkeypatch.setattr(agent, "files_in_scope", files)
    monkeypatch.setattr(agent, "search", search)
    monkeypatch.setattr(library, "remove", remove)

    class Runner:
        def __init__(self):
            self.graph = agent.build(InMemorySaver())
            self.config = {"configurable": {"thread_id": "t"}, "recursion_limit": 40}
            self.removed = removed

        async def start(self, *replies, text="question"):
            self.script = Script(*replies)
            monkeypatch.setattr(agent, "model", lambda: self.script)
            turn = {"media_ids": [VIDEO, AUDIO], "steps": 0, "approved": [], "repaired": False, "outcome": "", "citations": []}
            return await self.graph.ainvoke({**turn, "messages": [HumanMessage(text)]}, self.config)

        async def resume(self, **reply):
            return await self.graph.ainvoke(Command(resume=reply), self.config)

        async def waiting(self):
            found = (await self.graph.aget_state(self.config)).interrupts
            return found[0].value if found else None

    return Runner()


async def test_answer_carries_the_moment_it_relied_on(run):
    out = await run.start(SEARCH, AIMessage("It is March 9 [E1]."))
    assert out["outcome"] == "answered"
    [c] = out["citations"]
    assert (c["media_name"], c["start"], c["end"]) == ("call.mp3", 3.0, 9.0)


async def test_uncited_answer_is_sent_back_once(run):
    out = await run.start(SEARCH, AIMessage("It is March 9."), AIMessage("It is March 9 [E1]."))
    assert out["outcome"] == "answered"
    out = await run.start(AIMessage("Trust me [E77]."))
    assert out["outcome"] == "uncited" and "[E77]" not in out["answer"]
    assert len(run.script.seen) == 2


async def test_whole_file_is_too_vague_once_moments_are_known(run):
    out = await run.start(SEARCH, AIMessage(f"March 9 [{AUDIO}]."), AIMessage("March 9 [E1]."))
    assert [c["id"] for c in out["citations"]] == ["E1"]


async def test_not_knowing_is_its_own_outcome(run):
    out = await run.start(SEARCH, call("cannot_answer", "c2", explanation="The files do not say."))
    assert (out["outcome"], out["answer"]) == ("unknown", "The files do not say.")


async def test_clarification_pauses_and_the_reply_reaches_the_model(run):
    await run.start(call("ask_clarification", question="Which one?", options=["a", "b"]), AIMessage(f"Done [{VIDEO}]."))
    assert (await run.waiting())["question"] == "Which one?"
    out = await run.resume(text="the tour")
    assert any(isinstance(m, ToolMessage) and "the tour" in m.content for m in run.script.seen[-1])
    assert out["outcome"] == "answered"


async def test_nothing_is_deleted_without_approval(run):
    await run.start(call("delete_media", media_ids=[VIDEO]), AIMessage("Kept it."))
    assert await run.waiting() == {"type": "approval", "actions": [{"action": "delete", "files": ["tour.mp4"]}]}
    assert run.removed == []
    await run.resume(approved=False, text="")
    assert run.removed == []


async def test_only_a_real_yes_counts_as_approval(run):
    await run.start(call("delete_media", media_ids=[VIDEO]), AIMessage("Kept it."))
    await run.resume(approved="yes", text="sure")
    assert run.removed == []


async def test_approved_deletion_happens_once(run):
    await run.start(call("delete_media", media_ids=[VIDEO, VIDEO]), AIMessage("Removed it."))
    await run.resume(approved=True, text="")
    assert run.removed == [VIDEO]


async def test_approval_does_not_carry_over_to_the_next_deletion(run):
    await run.start(call("delete_media", "c1", media_ids=[VIDEO]), call("delete_media", "c2", media_ids=[AUDIO]), AIMessage("ok"))
    await run.resume(approved=True, text="")
    assert run.removed == [VIDEO]
    assert (await run.waiting())["actions"][0]["files"] == ["call.mp3"]


async def test_long_scans_need_approval_and_short_ones_do_not():
    files = {f["_id"]: f for f in FILES}
    look = {"name": "look_closer", "args": {"media_id": VIDEO, "question": "?", "start": 10, "end": 40}}
    assert not agent.needs_approval(look, files)
    look["args"] |= {"start": None, "end": None}
    assert agent.needs_approval(look, files)


async def test_the_agent_stops_after_its_step_limit(run):
    await run.start(SEARCH)
    assert len(run.script.seen) <= agent.settings().max_agent_steps + 1
    assert run.script.tools[-1] == ["cannot_answer"]


async def test_bad_tool_calls_do_not_break_the_turn(run):
    out = await run.start(call("read_media", media_id="nope", start=None, end=None), call("search_media", "c2"), SEARCH, AIMessage("March 9 [E1]."))
    assert out["outcome"] == "answered"


def test_a_turn_cut_off_by_a_crash_does_not_poison_the_chat():
    fixed = agent.model_history([HumanMessage("a"), SEARCH, HumanMessage("b")])
    assert isinstance(fixed[2], ToolMessage) and fixed[2].tool_call_id == "c1"


def test_history_is_limited_to_recent_turns():
    long = [m for i in range(20) for m in (HumanMessage(f"q{i}"), AIMessage(f"a{i}"))]
    assert agent.model_history(long, turns=3)[0].content == "q17"

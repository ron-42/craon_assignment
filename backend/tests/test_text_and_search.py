from app.search import merge_ranks
from app.text import cited_ids, clock, keep_known_citations, span


def test_times_are_readable():
    assert clock(75.9) == "01:15"
    assert clock(3725) == "1:02:05"
    assert span(16.4, 21.7) == "00:16–00:21"
    assert span(16.1, 16.9) == "00:16"
    assert span(None, None) == ""


def test_citations_are_read_in_order_without_repeats():
    assert cited_ids("A [E2][E1]. B [E1, E3]. C [0123456789ab].") == ["E2", "E1", "E3", "0123456789ab"]


def test_invented_citations_are_removed():
    assert keep_known_citations("It is March 9 [E1, E99]. Yes [E42].", {"E1"}) == "It is March 9 [E1]. Yes."


def test_ordinary_brackets_are_left_alone():
    assert keep_known_citations("Use [this] and [E]", set()) == "Use [this] and [E]"


def test_a_hit_in_both_searches_ranks_first():
    a, b, c = ({"_id": x} for x in "abc")
    assert merge_ranks([a, b], [c, b], limit=3)[0] == b
    assert len(merge_ranks([a, b], [c, b], limit=2)) == 2
    assert merge_ranks([], [], limit=5) == []

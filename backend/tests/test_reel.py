from app import reel

FILES = {
    "v": {"_id": "v", "kind": "video", "duration": 100.0},
    "a": {"_id": "a", "kind": "audio", "duration": 1000.0},
    "i": {"_id": "i", "kind": "image", "duration": 0},
}


def cite(media_id, start=None, end=None, text="", kind="speech"):
    return {"media_id": media_id, "start": start, "end": end, "text": text, "kind": kind}


def spans(citations):
    return [(c.media_id, round(c.start, 1), round(c.end, 1)) for c in reel.plan(citations, FILES)]


def test_clips_follow_the_order_of_the_answer():
    assert spans([cite("a", 50, 55), cite("i"), cite("v", 10, 12)]) == [("a", 49.7, 55.3), ("i", 0, 3), ("v", 9.7, 12.3)]


def test_moments_that_touch_become_one_clip_with_both_texts():
    [clip] = reel.plan([cite("a", 10, 15, "two"), cite("a", 5, 10, "one"), cite("a", 14, 16, "two")], FILES)
    assert (round(clip.start, 1), round(clip.end, 1), clip.text) == (4.7, 16.3, "one two")


def test_clips_stay_inside_the_file():
    assert spans([cite("v", 0, 2), cite("v", 98, 100)]) == [("v", 0, 2.3), ("v", 97.7, 100)]


def test_things_that_are_not_a_moment_are_left_out():
    assert spans([cite("v", 0, 100), cite("a"), cite("gone", 1, 2), cite("i"), cite("i")]) == [("i", 0, 3)]


def test_length_is_limited():
    clips = reel.plan([cite("a", i * 50, i * 50 + 40) for i in range(19)], FILES)
    assert all(c.end - c.start <= 30 for c in clips)
    assert sum(c.end - c.start for c in clips) <= 180

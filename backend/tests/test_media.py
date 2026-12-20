import subprocess
from itertools import pairwise

import numpy as np
import pytest
from PIL import Image

from app import media

RATE = media.RATE


def tone(seconds: float, level: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return (np.sin(2 * np.pi * 220 * t) * level * 32767).astype(np.int16)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * RATE), dtype=np.int16)


def test_speech_is_cut_at_pauses_with_exact_times():
    spans = media.split_speech(np.concatenate([tone(6), silence(0.8), tone(7), silence(0.8), tone(3)]))
    assert len(spans) == 3
    for (start, end), (want_start, want_end) in zip(spans, [(0, 6), (6.8, 13.8), (14.6, 17.6)], strict=True):
        assert start == pytest.approx(want_start, abs=0.25)
        assert end == pytest.approx(want_end, abs=0.25)


def test_silence_is_never_sent_for_transcription():
    assert media.split_speech(silence(30)) == []
    assert media.split_speech(np.array([], dtype=np.int16)) == []
    [(start, _)] = media.split_speech(np.concatenate([silence(20), tone(4)]))
    assert start == pytest.approx(20, abs=0.25)


def test_speech_without_pauses_is_still_split_and_nothing_is_lost():
    spans = media.split_speech(tone(60))
    assert all(end - start <= 18.5 for start, end in spans)
    assert spans[0][0] == 0 and spans[-1][1] == pytest.approx(60, abs=0.1)
    assert all(b[0] <= a[1] for a, b in pairwise(spans))


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """4 s of red then 4 s of blue, with a misleading file name."""
    path = tmp_path_factory.mktemp("m") / "clip.txt"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=red:s=320x240:d=4:r=10", "-f", "lavfi", "-i",
         "color=blue:s=320x240:d=4:r=10", "-filter_complex", "[0][1]concat=n=2", "-pix_fmt", "yuv420p", "-f", "mp4", str(path)],
        check=True,
    )  # fmt: skip
    return path


async def test_type_comes_from_content_not_name(clip, tmp_path):
    info = await media.probe(clip)
    assert (info.kind, info.has_audio) == ("video", False)
    assert info.duration == pytest.approx(8, abs=0.2)
    fake = tmp_path / "photo.jpg"
    fake.write_text("not a picture")
    with pytest.raises(media.MediaError):
        await media.probe(fake)


async def test_a_scene_change_gets_its_own_frame_at_the_right_time(clip):
    times = [f.time for f in await media.key_frames(clip, 8)]
    assert times[0] == 0
    assert any(abs(t - 4) < 0.15 for t in times)


async def test_close_look_reports_real_times(clip):
    frames = await media.frames_between(clip, 3, 5, 8)
    assert 7 <= len(frames) <= 10
    assert all(3 <= f.time <= 5 for f in frames)


def test_transparent_images_become_plain_jpeg(tmp_path):
    path = tmp_path / "a.png"
    Image.new("RGBA", (3000, 100), (0, 0, 0, 0)).save(path)
    assert media.load_image(path, 1000)[:2] == b"\xff\xd8"

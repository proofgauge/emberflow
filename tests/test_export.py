"""Encoded geometry, timebase, isolation and Studio packaging regressions."""

import json
import shutil
import subprocess
from html.parser import HTMLParser

import numpy as np
import pytest
from PIL import Image, ImageSequence

from emberflow import render_clip, render_still, simulate_frames
from emberflow.cli import main
from emberflow.media import ClipWriter, write_clip
from emberflow.studio import INDEX_HTML


def samples(count=30):
    # Reuse storage deliberately. The writer must consume the current image.
    frame = np.zeros((49, 65, 3), dtype=np.uint8)
    for i in range(count):
        frame[:] = (i * 7, 0, 0)
        frame[:, -1, :] = (0, 0, 255)
        frame[-1, :, :] = (0, 255, 0)
        yield frame


@pytest.mark.parametrize("fps", [12, 24, 30, 60])
def test_gif_preserves_border_and_cumulative_time(tmp_path, fps):
    path = tmp_path / "clip.gif"
    assert write_clip(samples(), path, fps) == 30
    with Image.open(path) as gif:
        assert gif.size == (65, 49)
        assert gif.n_frames == 30 and gif.info["loop"] == 0
        elapsed = 0
        for i, frame in enumerate(ImageSequence.Iterator(gif)):
            elapsed += frame.info["duration"]
            assert abs(elapsed - 1000 * (i + 1) / fps) <= 5
            rgb = frame.convert("RGB")
            assert rgb.getpixel((0, 0)) == (i * 7, 0, 0)
            assert rgb.getpixel((64, 3)) == (0, 0, 255)
            assert rgb.getpixel((3, 48)) == (0, 255, 0)


def test_repeated_gif_frames_retain_their_timestamps(tmp_path):
    path = tmp_path / "clip.gif"
    write_clip([next(samples())] * 6, path, 30)
    with Image.open(path) as gif:
        assert gif.n_frames == 6
        assert sum(i.info["duration"] for i in ImageSequence.Iterator(gif)) == 200


@pytest.mark.skipif(not all(map(shutil.which, ("ffmpeg", "ffprobe"))), reason="FFmpeg tools required")
def test_mp4_pads_instead_of_cropping(tmp_path):
    path = tmp_path / "clip.mp4"
    write_clip(samples(), path, 30)
    data = subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                                    "stream=width,height,duration,nb_read_frames", "-of", "json", str(path)])
    stream, = json.loads(data)["streams"]
    assert (stream["width"], stream["height"]) == (66, 50)
    assert int(stream["nb_read_frames"]) == 30
    assert float(stream["duration"]) == 1.0


@pytest.mark.parametrize("format", ["gif", "mp4"])
def test_producer_failure_never_publishes_partial_output(tmp_path, format):
    if format == "mp4" and not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg required")
    path = tmp_path / ("file." + format)
    path.write_bytes(b"original")

    def interrupted():
        yield next(samples())
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        write_clip(interrupted(), path, 30)
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("invalid", [np.zeros((49, 65, 3)), np.zeros((49, 65), np.uint8),
                                     np.zeros((48, 65, 3), np.uint8)])
def test_malformed_or_resized_frame_aborts(tmp_path, invalid):
    with pytest.raises(ValueError):
        write_clip([next(samples()), invalid], tmp_path / "out.gif", 30)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("fps", [0, float("inf"), float("nan"), 101])
def test_invalid_gif_rate(tmp_path, fps):
    with pytest.raises(ValueError):
        write_clip(samples(), tmp_path / "out.gif", fps)


def test_empty_input_and_lifecycle(tmp_path):
    with pytest.raises(ValueError, match="no frames"):
        write_clip([], tmp_path / "out.gif", 30)
    with ClipWriter(tmp_path / "out.gif", 65, 49, 30) as writer:
        writer.write(next(samples()))
    writer.close()
    with pytest.raises(RuntimeError, match="closed"):
        writer.write(next(samples()))


def test_render_still_is_one_based_and_cli_rejects_invalid_frame(tmp_path):
    p = "candle-flame"
    actual = render_still(p, 64, 96, seed=3, frame=2, sim_scale=0.3)
    expected = list(simulate_frames(p, 64, 96, seed=3, frames=2, sim_scale=0.3))[1]
    np.testing.assert_array_equal(actual, expected)
    path = tmp_path / "invalid.png"
    assert main(["render", "-o", str(path), "--frame", "0"]) == 2
    assert not path.exists()


def test_loop_keeps_only_the_overlap(monkeypatch):
    consumed = []

    def source(*args):
        for i in range(13):
            consumed.append(i)
            yield np.full((3, 4, 3), i, np.uint8)

    monkeypatch.setattr("emberflow.render.simulate_frames", source)
    it = render_clip("candle-flame", frames=10, loop=True, loop_frames=3)
    assert next(it)[0, 0, 0] == 3
    assert consumed == [0, 1, 2, 3]
    assert len(list(it)) == 9
    assert len(consumed) == 13


def test_studio_script_has_a_real_closing_tag():
    tags = []

    class Parser(HTMLParser):
        def handle_endtag(self, tag):
            tags.append(tag)

    Parser().feed(INDEX_HTML)
    assert tags[-3:] == ["script", "body", "html"]

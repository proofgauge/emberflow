import io

import numpy as np
import pytest
from PIL import Image

from emberflow import render, studio
from emberflow.render import render_clip, render_still, simulate_frames


@pytest.mark.parametrize("preset", ["candle-flame", "wildfire-embers"])
@pytest.mark.parametrize("size", [(64, 96), (65, 99)])
def test_single_composition_matches_continuous_clip(monkeypatch, preset, size):
    reference = list(simulate_frames(preset, *size, seed=3, frames=5, fps=24, sim_scale=0.3))
    calls = []
    compose = render.Renderer.compose

    def counted(self, *args):
        calls.append(1)
        return compose(self, *args)

    monkeypatch.setattr(render.Renderer, "compose", counted)
    actual = render_still(preset, *size, seed=3, frame=5, fps=24, sim_scale=0.3)
    assert calls == [1]
    assert np.array_equal(actual, reference[-1])


def test_spooled_crossfade_matches_memory(monkeypatch):
    def frames(*args):
        for i in range(13):
            yield np.full((7, 5, 3), 10 * i, np.uint8)

    monkeypatch.setattr(render, "simulate_frames", frames)
    expected = list(render_clip("candle-flame", 5, 7, frames=10, loop=True, loop_frames=3))
    monkeypatch.setattr(render, "_OVERLAP_BYTES", 1)
    actual = list(render_clip("candle-flame", 5, 7, frames=10, loop=True, loop_frames=3))
    assert np.array_equal(actual, expected)
    assert [f[0, 0, 0] for f in actual] == [30, 40, 50, 60, 70, 80, 90, 93, 60, 27]


def test_studio_png_selects_requested_source_frame():
    params = dict(preset="candle-flame", width=65, height=97, seed=3, frame=4, fps=24)
    raw, kind, _ = studio.export_bytes({**params, "format": "png"})
    assert kind == "image/png"
    with Image.open(io.BytesIO(raw)) as image:
        assert np.array_equal(image, render_still(**params))


@pytest.mark.parametrize("frame", [None, 0, 721, True, 1.25])
def test_invalid_studio_frame(frame):
    with pytest.raises(ValueError, match="PNG frame"):
        studio.export_bytes({"format": "png", "frame": frame})

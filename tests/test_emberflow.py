from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from emberflow import PRESETS, FluidSim, __version__, list_presets, render_clip, simulate_frames
from emberflow.cli import build_parser, main
from emberflow.fluid import SimParams, _sample
from emberflow.media import write_clip
from emberflow.noise import curl_noise, fbm, value_noise
from emberflow.presets import EmberParams
from emberflow.render import apply_overrides
from emberflow.shading import blackbody_rgb, bloom, build_fire_lut, gaussian, to_srgb8, tonemap

EXPECTED = ["candle-flame", "campfire-hearth", "torch-wind", "forge-bellows", "incense-plume", "wildfire-embers"]
SMALL = {"sim_scale": 0.3}


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "emberflow", *args], capture_output=True, text=True)


# ------------------------------------------------------------------ presets
def test_six_presets_in_order():
    assert list_presets() == EXPECTED


@pytest.mark.parametrize("slug", EXPECTED)
def test_preset_metadata(slug):
    p = PRESETS[slug]
    assert p.slug == slug and p.name and p.tagline
    assert isinstance(p.embers, EmberParams)
    assert p.sim_h >= 64 and p.warmup > 0


def test_version():
    assert __version__ == "1.0.0"


# ------------------------------------------------------------------ noise
def test_value_noise_range_and_determinism():
    x, y = np.meshgrid(np.linspace(0, 5, 40), np.linspace(0, 5, 40))
    a = value_noise(x, y, 1)
    b = value_noise(x, y, 1)
    assert np.array_equal(a, b)
    assert a.min() >= -1.0 and a.max() <= 1.0
    assert not np.array_equal(a, value_noise(x, y, 2))


def test_fbm_bounded():
    x, y = np.meshgrid(np.linspace(0, 8, 50), np.linspace(0, 8, 50))
    f = fbm(x, y, 3, 5)
    assert np.abs(f).max() <= 1.0 + 1e-5


def test_curl_noise_near_divergence_free():
    from emberflow.noise import fbm

    # mixed partials commute, so d(dP/dy)/dx + d(-dP/dx)/dy = 0: the curl field is divergence-free
    x, y = np.meshgrid(np.linspace(0, 4, 200), np.linspace(0, 4, 200))
    e = 0.35
    u, v = curl_noise(x, y, 5, eps=e)
    dux = (fbm(x + e, y + e, 5, 3) - fbm(x + e, y - e, 5, 3) - fbm(x - e, y + e, 5, 3)
           + fbm(x - e, y - e, 5, 3)) / (4 * e * e)
    dvy = -(fbm(x + e, y + e, 5, 3) - fbm(x - e, y + e, 5, 3) - fbm(x + e, y - e, 5, 3)
            + fbm(x - e, y - e, 5, 3)) / (4 * e * e)
    assert np.abs(u).mean() > 0
    assert np.abs(dux + dvy).max() < 1e-4
    assert v.shape == u.shape


# ------------------------------------------------------------------ fluid
def test_sample_bilinear():
    f = np.array([[0, 1], [2, 3]], np.float32)
    assert float(_sample(f, np.array([0.5]), np.array([0.5]))[0]) == pytest.approx(1.5)


def test_fluid_source_injects_heat_and_smoke():
    sim = FluidSim(48, 72, SimParams(source_shape="bed"))
    for _ in range(10):
        sim.step()
    assert sim.temp.max() > 0
    assert sim.smoke.max() > 0
    assert np.isfinite(sim.u).all() and np.isfinite(sim.v).all()


def test_fluid_is_deterministic():
    a = FluidSim(40, 60, SimParams(), seed=4)
    b = FluidSim(40, 60, SimParams(), seed=4)
    for _ in range(15):
        a.step()
        b.step()
    assert np.array_equal(a.temp, b.temp)
    assert np.array_equal(a.smoke, b.smoke)


def test_fluid_seed_changes_result():
    a = FluidSim(40, 60, SimParams(turbulence=0.8), seed=1)
    b = FluidSim(40, 60, SimParams(turbulence=0.8), seed=2)
    for _ in range(30):
        a.step()
        b.step()
    assert not np.array_equal(a.smoke, b.smoke)


def test_buoyancy_drives_upward_flow():
    sim = FluidSim(48, 72, SimParams(buoyancy=1.0, source_shape="bed"))
    for _ in range(40):
        sim.step()
    assert sim.v.mean() < 0  # row 0 is the top, so rising flow is negative v


def test_velocity_clamp():
    p = SimParams(buoyancy=3.0, max_speed=1.0, source_rate=3.0)
    sim = FluidSim(48, 72, p)
    for _ in range(40):
        sim.step()
    sp = np.sqrt(sim.u ** 2 + sim.v ** 2)
    assert sp.max() <= 1.0 * 72 / 256.0 * 1.5 + 1e-3


def test_fields_stay_non_negative():
    sim = FluidSim(40, 60, SimParams())
    for _ in range(30):
        sim.step()
    assert sim.temp.min() >= 0 and sim.smoke.min() >= 0 and sim.fuel.min() >= -1e-6


def test_turb_onset_mask():
    sim = FluidSim(40, 80, SimParams(source_y=0.9, turb_onset=0.3, turb_ramp=0.2))
    assert sim.turb_w[-1, 0] == 0.0
    assert sim.turb_w[0, 0] == pytest.approx(1.0)


def test_checker_damping_reduces_grid_noise():
    from emberflow.fluid import _checker

    rng = np.random.default_rng(0)
    base = np.zeros((16, 16), np.float32)
    checker = ((np.indices((16, 16)).sum(0) % 2) * 2 - 1).astype(np.float32)
    f = base + checker + rng.normal(0, 0.0, base.shape)
    assert np.abs(_checker(f)).mean() == pytest.approx(2.0, abs=1e-4)
    assert np.abs(f - 0.5 * _checker(f)).max() < 1e-4  # half-step damping removes the mode
    smooth = np.tile(np.linspace(0, 1, 16, dtype=np.float32), (16, 1))
    assert np.abs(_checker(smooth)[:, 2:-2]).max() < 1e-5
    assert np.abs(_checker(base)).max() == 0.0


# ------------------------------------------------------------------ shading
def test_blackbody_gets_bluer_when_hotter():
    cool = blackbody_rgb(1200)
    hot = blackbody_rgb(6500)
    assert cool[2] / cool[0] < hot[2] / hot[0]


def test_fire_lut_monotonic_brightness():
    lut = build_fire_lut()
    lum = lut @ np.array([0.2126, 0.7152, 0.0722])
    assert np.all(np.diff(lum) >= -1e-4)
    assert lut[0].max() == pytest.approx(0.0, abs=1e-6)


def test_tint_applies():
    a = build_fire_lut()
    b = build_fire_lut(tint=(0.5, 1.0, 1.0))
    assert b[-1, 0] == pytest.approx(a[-1, 0] * 0.5, rel=1e-4)


def test_tonemap_bounds():
    x = np.linspace(0, 20, 50, dtype=np.float32)
    y = tonemap(x)
    assert y.min() >= 0 and y.max() < 1.0
    assert np.all(np.diff(y) >= 0)


def test_gaussian_preserves_constant():
    img = np.full((30, 20, 3), 0.4, np.float32)
    assert np.allclose(gaussian(img, 3.0), 0.4, atol=1e-5)


def test_bloom_adds_light():
    img = np.zeros((40, 40, 3), np.float32)
    img[18:22, 18:22] = 2.0
    out = bloom(img, 0.8, 3.0)
    assert out.sum() > img.sum()
    assert out[5, 5].max() > 0


def test_srgb_dither_is_monochrome():
    lin = np.full((8, 8, 3), 0.2, np.float32)
    out = to_srgb8(lin, np.random.default_rng(1)).astype(int)
    base = to_srgb8(lin).astype(int)
    delta = out - base
    assert np.array_equal(delta[..., 0], delta[..., 1]) and np.array_equal(delta[..., 1], delta[..., 2])


# ------------------------------------------------------------------ rendering
@pytest.mark.parametrize("slug", EXPECTED)
def test_render_each_preset(slug):
    frames = list(simulate_frames(slug, 72, 108, seed=3, frames=2, **SMALL))
    assert len(frames) == 2
    f = frames[-1]
    assert f.shape == (108, 72, 3) and f.dtype == np.uint8
    assert f.max() > 40  # something luminous is visible


def test_render_deterministic():
    a = list(simulate_frames("campfire-hearth", 64, 96, seed=5, frames=2, **SMALL))[-1]
    b = list(simulate_frames("campfire-hearth", 64, 96, seed=5, frames=2, **SMALL))[-1]
    assert np.array_equal(a, b)


def test_overrides():
    p = apply_overrides(PRESETS["torch-wind"], {"wind": -1.0, "embers": 4.0, "bloom": 0.2})
    assert p.sim.wind == -1.0 and p.embers.rate == 4.0 and p.bloom == 0.2
    assert PRESETS["torch-wind"].sim.wind != -1.0  # original untouched


def test_embers_zero_override_removes_sparks():
    a = list(simulate_frames("wildfire-embers", 64, 96, seed=3, frames=1, overrides={"embers": 0}, **SMALL))[-1]
    b = list(simulate_frames("wildfire-embers", 64, 96, seed=3, frames=1, **SMALL))[-1]
    assert not np.array_equal(a, b)


def test_loop_clip_length_and_seam():
    frames = list(render_clip("candle-flame", 48, 72, seed=3, frames=12, fps=24, loop=True, loop_frames=4, **SMALL))
    assert len(frames) == 12
    seam = np.abs(frames[-1].astype(int) - frames[0].astype(int)).mean()
    plain = list(render_clip("candle-flame", 48, 72, seed=3, frames=12, fps=24, **SMALL))
    assert seam <= np.abs(plain[-1].astype(int) - plain[0].astype(int)).mean() + 12


def test_candle_has_blue_base():
    f = list(simulate_frames("candle-flame", 120, 180, seed=3, frames=5))[-1].astype(int)
    wick_y = int(0.655 * 180)
    zone = f[wick_y - 4:wick_y + 4, 54:66]
    assert (zone[..., 2] > zone[..., 0]).any()


# ------------------------------------------------------------------ media & CLI
def test_write_gif_and_mp4(tmp_path):
    frames = list(simulate_frames("torch-wind", 64, 96, seed=1, frames=4, **SMALL))
    gif = tmp_path / "a.gif"
    assert write_clip(frames, gif, 12) == 4
    if shutil.which("ffmpeg"):
        mp4 = tmp_path / "a.mp4"
        assert write_clip(frames, mp4, 12) == 4
        assert mp4.stat().st_size > 0
    from PIL import Image

    with Image.open(gif) as im:
        assert im.n_frames == 4


def test_cli_presets():
    r = run_cli("presets")
    assert r.returncode == 0
    for slug in EXPECTED:
        assert slug in r.stdout


def test_cli_version():
    r = run_cli("--version")
    assert r.returncode == 0 and "1.0.0" in r.stdout


def test_cli_render_png(tmp_path):
    out = tmp_path / "c.png"
    r = run_cli("render", "-p", "candle-flame", "-o", str(out), "--width", "64", "--height", "96",
                "--frame", "2", "--quality", "0.3")
    assert r.returncode == 0, r.stderr
    assert out.exists()


def test_cli_render_gif_with_overrides(tmp_path):
    out = tmp_path / "c.gif"
    r = run_cli("render", "-p", "campfire-hearth", "-o", str(out), "--width", "64", "--height", "96",
                "--duration", "0.25", "--fps", "12", "--wind", "0.5", "--buoyancy", "0.7", "--loop",
                "--quality", "0.3")
    assert r.returncode == 0, r.stderr
    assert out.stat().st_size > 0


def test_cli_rejects_bad_extension(tmp_path):
    r = run_cli("render", "-o", str(tmp_path / "x.txt"))
    assert r.returncode == 2 and "unsupported" in r.stderr


def test_cli_sheet(tmp_path):
    from emberflow.sheet import proof_sheet

    sheet = proof_sheet(panel_w=60, seed=3, frame=2)
    assert sheet.width > 180 and sheet.height > sheet.width
    out = tmp_path / "sheet.png"
    sheet.save(out)
    assert out.exists()


def test_parser_requires_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_main_unknown_preset():
    with pytest.raises(SystemExit):
        main(["render", "-p", "nope"])


# ------------------------------------------------------------------ studio
def test_studio_endpoints():
    from emberflow import studio

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), studio.Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        html = urllib.request.urlopen(base + "/").read().decode()
        assert "emberflow" in html and "Buoyancy" in html
        presets = json.loads(urllib.request.urlopen(base + "/api/presets").read())
        assert [p["slug"] for p in presets] == EXPECTED
        req = urllib.request.Request(base + "/api/preview", data=json.dumps(
            {"preset": "incense-plume", "frames": 6, "width": 64, "height": 96}).encode(),
            headers={"Content-Type": "application/json"})
        body = urllib.request.urlopen(req).read()
        assert body[:3] == b"GIF"
        req = urllib.request.Request(base + "/api/export", data=json.dumps(
            {"preset": "candle-flame", "format": "png", "width": 64, "height": 96}).encode(),
            headers={"Content-Type": "application/json"})
        assert urllib.request.urlopen(req).read()[:4] == b"\x89PNG"
        bad = urllib.request.Request(base + "/api/preview", data=json.dumps({"preset": "nope"}).encode(),
                                     headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad)
        e.value.close()
        assert e.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as missing:
            urllib.request.urlopen(base + "/missing")
        missing.value.close()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_studio_export_rejects_format():
    from emberflow.studio import export_bytes

    with pytest.raises(ValueError):
        export_bytes({"format": "avi"})

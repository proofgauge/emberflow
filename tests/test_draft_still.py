"""Check the Studio preview on synthetic frames without running a fluid simulation."""

import io
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from emberflow import render, studio


def post_preview(body):
    replies = []
    handler = object.__new__(studio.Handler)
    handler.path = "/api/preview"
    handler._json_body = lambda: body
    handler._send = lambda *args: replies.append(args)
    handler.do_POST()
    return replies[0]


@pytest.mark.parametrize("count,first", [(6, 2), (36, 12), (90, 14)])
def test_poster_is_one_composition_at_the_first_unquantized_loop_frame(monkeypatch, count, first):
    drawn = []
    clip = []
    inputs = []

    def source(preset, width, height, seed, frames, fps, overrides, sim_scale, *, start=0):
        inputs.append((preset, width, height, seed, fps, overrides, sim_scale))
        for i in range(start, frames):
            drawn.append(i)
            yield np.full((height, width, 3), i, dtype=np.uint8)

    def encode(frames, path, fps):
        assert fps == 24
        clip.extend(frames)
        path.write_bytes(b"encoded")

    monkeypatch.setattr(render, "simulate_frames", source)
    monkeypatch.setattr(studio, "write_clip", encode)
    body = dict(preset="campfire-hearth", width=65, height=97, seed="9007199254740993", wind=0.1)
    if count != 36:
        body["frames"] = count
    status, png, kind = post_preview({**body, "poster": True})
    assert (status, kind) == (200, "image/png")
    assert drawn == [first] and not clip
    drawn.clear()
    assert post_preview(body) == (200, b"encoded", "image/gif")
    assert inputs == [("campfire-hearth", 65, 97, 2**53 + 1, 24, {"wind": 0.1}, 0.7)] * 2
    assert drawn == list(range(count + first))
    assert len(clip) == count
    with Image.open(io.BytesIO(png)) as poster:
        assert poster.format == "PNG" and poster.size == (65, 97)
        np.testing.assert_array_equal(poster, clip[0])


@pytest.mark.parametrize("settings", [
    {"poster": "false"}, {"poster": True, "frames": 5}, {"poster": True, "seed": -1},
])
def test_invalid_poster_never_starts_rendering(monkeypatch, settings):
    monkeypatch.setattr(render, "simulate_frames", lambda *a, **kw: pytest.fail("started rendering"))
    assert post_preview(settings)[0] == 400


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for Studio controls")
def test_automatic_stills_cannot_replace_manual_loops_or_exact_pngs():
    script = studio.INDEX_HTML.split("<script>")[1].split("</script>")[0].split("\nboot();")[0]
    controls = """
    const assert = require("node:assert/strict");
    const nodes = {};
    const control = id => nodes[id] ??= {
        value:"", src:"", reportValidity:()=>true, append(){},
        removeAttribute(k){this[k] = "";}
    };
    control("size").value = "540x810";
    control("seed").value = "3";
    control("pngFrame").value = "30";
    const document = {
        getElementById:control, querySelectorAll:()=>[],
        createElement:()=>({dataset:{}, append(){}, click(){}})
    };
    const URL = {createObjectURL: b => "blob:"+b, revokeObjectURL(){}};
    const requests = [];
    let hold = false, release;
    async function fetch(path, options) {
        if (path === "/api/presets") return {json:()=>[
            {slug:"campfire-hearth"}, {slug:"candle-flame"}
        ]};
        const body = JSON.parse(options.body);
        requests.push(body);
        if (hold) await new Promise(done => release = done);
        return {ok:true, blob:()=>body.format || (body.poster ? body.preset : "loop")};
    }
    const tick = () => new Promise(setImmediate);
    """
    exercise = """
    (async () => {
        await boot(); await tick();
        assert.equal(el("view").src, "blob:campfire-hearth");
        selectPreset("candle-flame"); await tick();
        assert.equal(el("view").src, "blob:candle-flame");
        selectPreset("campfire-hearth"); await tick();
        assert.equal(el("view").src, "blob:campfire-hearth");
        assert.equal(requests.length, 2);
        assert.ok(requests.every(r => r.poster && r.width === 240 && r.height === 360));
        hold = true;
        el("size").value = "720x1280"; el("size").onchange();
        assert.equal(requests[2].poster, true);
        assert.equal(requests[2].width, 203);
        el("preview").onclick({type:"click"});
        hold = false; release(); await tick();
        assert.equal(requests[3].poster, undefined);
        assert.equal(el("view").src, "blob:loop");
        assert.ok(el("status").textContent.includes("24 fps · 1.5 s"));
        await el("stillPreview").onclick();
        assert.equal(requests[4].format, "png");
        assert.equal(requests[4].width, 720);
        assert.equal(el("view").src, "blob:png");
    })().catch(error => { console.error(error); process.exitCode = 1; });
    """
    subprocess.run(["node", "-"], input=controls + script + exercise, text=True, check=True)

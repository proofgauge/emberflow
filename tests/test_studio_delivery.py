"""Exercise Studio controls and file publication with tiny synthetic RGB frames."""

import io
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from emberflow import cli, media, studio
from emberflow.noise import value_noise


def tile():
    return np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)


def request(**settings):
    body = dict(
        preset="candle-flame", format="gif", width=65, height=97, duration=0.25, fps=4, loop=False
    )
    return dict(body, **settings)


def test_one_frame_export_matches_cli_and_declared_duration(monkeypatch, tmp_path):
    def frames(preset, width, height, seed, n, fps, overrides=None, **kwargs):
        for i in range(n):
            yield np.full((height, width, 3), 10 + i, np.uint8)

    monkeypatch.setattr(studio, "render_clip", frames)
    monkeypatch.setattr(cli, "render_clip", frames)
    path = tmp_path / "local.gif"
    args = [
        "render",
        "-p",
        "candle-flame",
        "-o",
        str(path),
        "--fps",
        "4",
        "--duration",
        "0.25",
        "--width",
        "65",
        "--height",
        "97",
    ]
    assert cli.main(args) == 0
    raw, content_type, _ = studio.export_bytes(request())
    assert content_type == "image/gif"
    with Image.open(io.BytesIO(raw)) as image:
        assert image.size == (65, 97)
        assert image.n_frames == 1
        assert image.info["duration"] == 250
    assert raw == path.read_bytes()


@pytest.mark.parametrize(
    "field,value",
    [
        ("width", 62),
        ("height", 1921),
        ("fps", 3.9),
        ("fps", 0),
        ("fps", 61),
        ("seed", 1.5),
        ("seed", True),
        ("loop", "false"),
    ],
)
def test_invalid_settings_never_render_a_different_clip(monkeypatch, field, value):
    def unexpected(*args, **kwargs):
        pytest.fail("started rendering with altered settings")

    monkeypatch.setattr(studio, "render_clip", unexpected)
    with pytest.raises(ValueError, match=field):
        studio.export_bytes(request(**{field: value}))


def test_large_decimal_seed_reaches_the_renderer_intact():
    seed = 2**53 + 1
    assert studio._params(request(seed=str(seed)))[1] == seed
    xy = np.array([[0.1, 0.4], [0.6, 0.95]])
    # The texture lattice repeats every 2**32. Only its arithmetic wraps.
    np.testing.assert_array_equal(value_noise(xy, xy, seed), value_noise(xy, xy, 1))


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for local control checks")
def test_stale_preview_cannot_replace_current_settings():
    # Use the shipped Studio script with local controls and delayed data.
    script = studio.INDEX_HTML.split("<script>")[1].split("</script>")[0].split("\nboot();")[0]
    controls = """
    const controls = {};
    const control = id => controls[id] ??= {
        value: "", src: "", reportValidity: () => true, append(){},
        removeAttribute(key){this[key] = "";}
    };
    control("size").value = "65x97";
    control("pngFrame").value = "4";
    control("seed").value = "3";
    let release, requests = 0;
    const document = {
        getElementById: control, querySelectorAll: () => [],
        createElement: () => ({dataset: {}, append(){}, click(){}})
    };
    const URL = {createObjectURL: blob => "blob:"+blob, revokeObjectURL: () => {}};
    const setTimeout = () => {};
    async function fetch(path) {
        if (path === "/api/presets") return {json: () => [{slug:"candle-flame"}]};
        if (path === "/api/preview") {
            return new Promise(done => release = () => done({ok:true, blob: () => "stale"}));
        }
        if (path === "/api/export") return {ok:true, blob: () => "file"+ ++requests};
        throw Error("unexpected input");
    }
    """
    exercise = """
    current = "candle-flame";
    (async () => {
        await boot();
        el("seed").value = "9007199254740993";
        el("seed").oninput?.();
        release();
        await new Promise(setImmediate);
        const delayed = el("view").src;
        await exportFmt("png",true);
        await exportFmt("png");
        const reused = requests === 1;
        el("pngFrame").value = "5";
        el("pngFrame").oninput?.();
        const old = el("view").src;
        await exportFmt("png");
        console.log(JSON.stringify([String(vals().seed),delayed,reused,old,requests,el("view").src]));
    })();
    """
    result = subprocess.run(
        ["node", "-"],
        input=controls + script + exercise,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == [str(2**53 + 1), "", True, "", 2, "blob:file2"]


def link(path, target):
    try:
        path.symlink_to(target)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"symlinks unavailable on this filesystem: {error}")


@pytest.mark.parametrize("kind", ["image", "clip", "sheet"])
def test_backtracking_through_a_missing_folder_preserves_links(tmp_path, monkeypatch, kind):
    original = tmp_path / "original"
    original.write_bytes(b"old")
    alias = tmp_path / ("linked.gif" if kind == "clip" else "linked.png")
    link(alias, original)
    out = tmp_path / "new" / ".." / alias.name
    if kind == "sheet":
        monkeypatch.setattr(
            "emberflow.sheet.proof_sheet", lambda **kw: pytest.fail("rendered sheet")
        )
        assert cli.main(["sheet", "-o", str(out)]) == 2
    elif kind == "image":
        with pytest.raises(ValueError):
            media.save_image(tile(), out)
    else:
        with pytest.raises(ValueError):
            media.write_clip([tile()], out, 4)
    assert alias.is_symlink()
    assert original.read_bytes() == b"old"
    assert set(tmp_path.iterdir()) == {alias, original}


def test_writer_rechecks_the_destination_before_rename(tmp_path):
    original = tmp_path / "prior"
    original.write_bytes(b"old")
    out = tmp_path / "linked.gif"
    with pytest.raises(ValueError), media.ClipWriter(out, 16, 16, 4) as writer:
        writer.write(tile())
        link(out, original)
    assert out.is_symlink()
    assert original.read_bytes() == b"old"
    assert set(tmp_path.iterdir()) == {out, original}


@pytest.mark.parametrize("data", [b"", b"partial output"])
def test_damaged_still_never_replaces_last_good_image(monkeypatch, tmp_path, data):
    out = tmp_path / "existing.png"
    media.save_image(tile(), out)
    prior = out.read_bytes()
    monkeypatch.setattr(Image.Image, "save", lambda self, dest, **kw: Path(dest).write_bytes(data))
    with pytest.raises((OSError, RuntimeError)):
        media.save_image(tile(), out)
    assert out.read_bytes() == prior
    assert list(tmp_path.iterdir()) == [out]


@pytest.mark.parametrize("name,fps", [("file.gif", 101), ("file.unknown", 30)])
def test_unusable_output_does_not_consume_the_first_frame(tmp_path, name, fps):
    def frames():
        pytest.fail("advanced the producer")
        yield tile()

    with pytest.raises(ValueError):
        media.write_clip(frames(), tmp_path / name, fps)
    assert not list(tmp_path.iterdir())


def test_draft_scales_both_edges_together(monkeypatch):
    requested = []

    def capture(preset, width, height, seed, count, fps, *args, **kwargs):
        requested.append((width, height, count, fps))
        return []

    def save(frames, path, fps):
        path.write_bytes(b"draft")

    monkeypatch.setattr(studio, "render_clip", capture)
    monkeypatch.setattr(studio, "write_clip", save)
    assert studio.preview_gif(request(width=720, height=1280)) == b"draft"
    assert requested == [(405, 720, 36, 24)]


def test_storage_failure_returns_a_readable_error_without_a_download(monkeypatch):
    # Exercise the local handler directly, with no socket or file writes.
    response = []
    handler = object.__new__(studio.Handler)
    handler.path = "/api/export"
    monkeypatch.setattr(handler, "_json_body", request)
    monkeypatch.setattr(handler, "_send", lambda *values: response.append(values))

    def fail(body):
        raise OSError("no space left")

    monkeypatch.setattr(studio, "export_bytes", fail)
    handler.do_POST()
    ((status, data, kind),) = response
    assert status == 500
    assert kind == "application/json"
    assert "disk" in json.loads(data)["error"].lower()

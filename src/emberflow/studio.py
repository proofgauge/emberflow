"""Local dark-mode web studio served by the standard library."""

from __future__ import annotations

import io
import json
import math
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

from emberflow import __version__
from emberflow.media import clip_frame_count, save_image, write_clip
from emberflow.presets import PRESETS, list_presets
from emberflow.render import _loop_overlap, render_clip, render_still

MAX_BODY = 64 * 1024
_DRAFT_FPS = 24
_DRAFT_SCALE = 0.7
_render_lock = threading.Lock()


def presets_payload() -> list[dict]:
    out = []
    for slug in list_presets():
        p = PRESETS[slug]
        out.append({
            "slug": slug,
            "name": p.name,
            "tagline": p.tagline,
            "buoyancy": p.sim.buoyancy,
            "turbulence": p.sim.turbulence,
            "wind": p.sim.wind,
            "embers": p.embers.rate,
        })
    return out


def _integer(req: dict, key: str, default: int, minimum: int, maximum: int | None = None) -> int:
    """Accept decimal strings without truncating or rounding the user's selection."""
    value = req.get(key, default)
    if ((isinstance(value, str) and value.strip().isdecimal())
            or (isinstance(value, float) and value.is_integer() and abs(value) < 2**53)):
        value = int(value)
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        bounds = f"at least {minimum}" if maximum is None else f"between {minimum} and {maximum}"
        raise ValueError(f"{key} must be an integer {bounds}")
    return value


def _params(req: dict) -> tuple[str, int, dict]:
    preset = req.get("preset", "campfire-hearth")
    if preset not in PRESETS:
        raise ValueError(f"unknown preset: {preset}")
    seed = _integer(req, "seed", 3, 0)
    ov = {}
    for k in ("buoyancy", "turbulence", "wind", "embers"):
        if req.get(k) is not None:
            ov[k] = float(req[k])
    return preset, seed, ov


def _draft_params(req: dict) -> tuple[str, int, dict, int, int, int]:
    preset, seed, ov = _params(req)
    w = _integer(req, "width", 240, 64, 1920)
    h = _integer(req, "height", 360, 64, 1920)
    scale = min(1.0, 480 / w, 720 / h)
    w, h = round(w * scale), round(h * scale)
    if min(w, h) < 64:
        raise ValueError("draft size must fit within 480x720 with at least 64 pixels per side")
    n = _integer(req, "frames", 36, 6, 90)
    return preset, seed, ov, w, h, n


def preview_poster(req: dict) -> bytes:
    """Show the first source frame of the rotated loop, before palette conversion."""
    preset, seed, ov, w, h, n = _draft_params(req)
    first = _loop_overlap(n, _DRAFT_FPS) + 1
    with _render_lock:
        frame = render_still(
            preset, w, h, seed, first, fps=_DRAFT_FPS, overrides=ov, sim_scale=_DRAFT_SCALE
        )
        data = io.BytesIO()
        Image.fromarray(frame).save(data, format="PNG")
        return data.getvalue()


def preview_gif(req: dict) -> bytes:
    preset, seed, ov, w, h, n = _draft_params(req)
    with _render_lock:
        frames = render_clip(preset, w, h, seed, n, _DRAFT_FPS, ov, sim_scale=_DRAFT_SCALE, loop=True)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "preview.gif"
            write_clip(frames, path, _DRAFT_FPS)
            return path.read_bytes()


def export_bytes(req: dict) -> tuple[bytes, str, str]:
    preset, seed, ov = _params(req)
    fmt = str(req.get("format", "mp4")).lower()
    if fmt not in ("png", "gif", "mp4"):
        raise ValueError("format must be png, gif or mp4")
    w = _integer(req, "width", 540, 64, 1920)
    h = _integer(req, "height", 810, 64, 1920)
    fps = _integer(req, "fps", 30, 1, 60)
    duration = float(req.get("duration", 3.0))
    if not math.isfinite(duration) or not 0 < duration <= 12:
        raise ValueError("duration must be positive and at most 12 seconds")
    with _render_lock, tempfile.TemporaryDirectory() as td:
        path = Path(td) / f"emberflow.{fmt}"
        if fmt == "png":
            index = req.get("frame", 30)
            if type(index) is not int or not 1 <= index <= 720:
                raise ValueError("PNG frame must be an integer between 1 and 720")
            frame = render_still(preset, w, h, seed, index, fps=fps, overrides=ov)
            save_image(frame, path)
            return path.read_bytes(), "image/png", f"emberflow-{preset}.png"
        loop = req.get("loop", fmt == "gif")
        if type(loop) is not bool:
            raise ValueError("loop must be a JSON boolean")
        n = clip_frame_count(duration, fps)
        frames = render_clip(preset, w, h, seed, n, fps, ov, loop=loop)
        write_clip(frames, path, fps)
        ctype = "image/gif" if fmt == "gif" else "video/mp4"
        return path.read_bytes(), ctype, f"emberflow-{preset}.{fmt}"


class Handler(BaseHTTPRequestHandler):
    server_version = "emberflow/" + __version__

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json_body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 <= n <= MAX_BODY:
            raise ValueError("request too large")
        data = json.loads(self.rfile.read(n) or b"{}")
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        return data

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/presets":
            self._send(200, json.dumps(presets_payload()).encode(), "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        try:
            req = self._json_body()
            if self.path == "/api/preview":
                poster = req.get("poster", False)
                if type(poster) is not bool:
                    raise ValueError("poster must be a JSON boolean")
                if poster:
                    result = (200, preview_poster(req), "image/png")
                else:
                    result = (200, preview_gif(req), "image/gif")
            elif self.path == "/api/export":
                body, ctype, name = export_bytes(req)
                result = (200, body, ctype, {"Content-Disposition": f'attachment; filename="{name}"'})
            else:
                result = (404, b"not found", "text/plain")
        except (ValueError, KeyError, TypeError, RuntimeError, OverflowError) as exc:
            result = (400, json.dumps({"error": str(exc)}).encode(), "application/json")
        except OSError:
            message = "Could not prepare the render. Check temporary disk space and write access."
            result = (500, json.dumps({"error": message}).encode(), "application/json")
        self._send(*result)


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    httpd = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{httpd.server_address[1]}/"
    print(f"emberflow studio at {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


INDEX_HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>emberflow studio</title>
<style>
  :root { --bg:#0c0a09; --panel:#161210; --line:#2c221c; --ink:#f4e8d6; --muted:#a8927c; --accent:#ec9240; }
  * { box-sizing: border-box; }
  body { margin:0; background: radial-gradient(1200px 500px at 50% -10%, #2a160c 0%, var(--bg) 60%);
         color: var(--ink); font: 15px/1.45 "Segoe UI", system-ui, sans-serif; }
  header { display:flex; align-items:baseline; gap:14px; padding:22px 28px 8px; }
  header h1 { margin:0; font-size:26px; letter-spacing:.2px; }
  header span { color: var(--muted); }
  main { display:grid; grid-template-columns: 320px 1fr; gap:22px; padding: 12px 28px 32px; }
  .card { background: var(--panel); border:1px solid var(--line); border-radius:16px; padding:18px; }
  label, #preset-title { display:block; color: var(--muted); font-size:12px; letter-spacing:.08em; text-transform:uppercase; margin: 14px 0 6px; }
  select, input[type=number], #seed { width:100%; background:#0e0b0a; color:var(--ink); border:1px solid var(--line);
         border-radius:10px; padding:9px 10px; }
  input[type=range] { width:100%; accent-color: var(--accent); }
  .presets { display:grid; gap:8px; }
  .preset { text-align:left; background:#100d0b; color:var(--ink); border:1px solid var(--line); border-radius:12px;
            padding:10px 12px; cursor:pointer; }
  .preset small { display:block; color:var(--muted); margin-top:2px; }
  .preset.active { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent) inset; }
  .stage { display:flex; flex-direction:column; align-items:center; gap:14px; }
  .stage img { max-width: 100%; max-height: 72vh; border-radius: 14px; border:1px solid var(--line); background:#000; min-width:240px; min-height:200px; }
  .actions { display:flex; gap:10px; flex-wrap:wrap; justify-content:center; }
  button.act { background: var(--accent); color:#1a0e06; border:0; border-radius:999px; padding:10px 16px;
               font-weight:650; cursor:pointer; }
  button.ghost { background: transparent; color: var(--ink); border:1px solid var(--line); }
  #status { color: var(--muted); min-height: 1.2em; }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }

:root { color-scheme: dark; }
input:focus-visible, select:focus-visible, textarea:focus-visible,
button:focus-visible, a:focus-visible {
  outline: 3px solid #88dbff;
  outline-offset: 2px;
}
@media (forced-colors: active) {
  :focus-visible { outline-color: Highlight; }
}
</style>
</head>
<body>
<header><h1>emberflow</h1><span>studio · fire &amp; smoke fluid simulator</span></header>
<main>
  <section class="card">
    <div id="preset-title">Preset</div>
    <div class="presets" id="presets" role="group" aria-labelledby="preset-title"></div>
    <label for="seed">Seed</label>
    <input type="text" id="seed" required inputmode="numeric" pattern="[0-9]+" value="3">
    <label for="buoyancy">Buoyancy <span id="bv"></span></label>
    <input type="range" id="buoyancy" min="0" max="2" step="0.01">
    <label for="turbulence">Turbulence <span id="tv"></span></label>
    <input type="range" id="turbulence" min="0" max="1.5" step="0.01">
    <label for="wind">Wind <span id="wv"></span></label>
    <input type="range" id="wind" min="-4" max="4" step="0.05">
    <label for="embers">Embers <span id="ev"></span></label>
    <input type="range" id="embers" min="0" max="12" step="0.1">
    <label for="pngFrame">PNG source frame (1–720)</label>
    <input type="number" id="pngFrame" required value="30" min="1" max="720" step="1">
    <label for="size">Export size</label>
    <select id="size">
      <option value="360x540">360 × 540</option>
      <option value="540x810" selected>540 × 810</option>
      <option value="720x1280">720 × 1280</option>
      <option value="1080x1920">1080 × 1920</option>
    </select>
  </section>
  <section class="card stage">
    <img id="view" alt="preview">
    <div id="status" role="status">Pick a preset for a still preview.</div>
    <div class="actions">
      <button class="act" id="preview">Draft loop</button>
      <button class="act ghost" id="stillPreview">Preview exact PNG</button>
      <button class="act ghost" data-fmt="png">Export PNG</button>
      <button class="act ghost" data-fmt="gif">Export GIF</button>
      <button class="act ghost" data-fmt="mp4">Export MP4</button>
    </div>
  </section>
</main>
<script>
let presets = [], current = "campfire-hearth", busy = false, queued = null;
const posters = new Map();
const el = (id) => document.getElementById(id);
function vals() {
  const [w, h] = el("size").value.split("x").map(Number);
  return {
    preset: current, seed: el("seed").value,
    buoyancy: Number(el("buoyancy").value), turbulence: Number(el("turbulence").value),
    wind: Number(el("wind").value), embers: Number(el("embers").value),
    width: w, height: h, duration: 3, fps: 30, frame: Number(el("pngFrame").value)
  };
}
function syncLabels() {
  el("bv").textContent = Number(el("buoyancy").value).toFixed(2);
  el("tv").textContent = Number(el("turbulence").value).toFixed(2);
  el("wv").textContent = Number(el("wind").value).toFixed(2);
  el("ev").textContent = Number(el("embers").value).toFixed(1);
}
function selectPreset(slug) {
  settingsChanged();
  current = slug;
  const p = presets.find(x => x.slug === slug);
  el("buoyancy").value = p.buoyancy;
  el("turbulence").value = p.turbulence;
  el("wind").value = p.wind;
  el("embers").value = p.embers;
  syncLabels();
  document.querySelectorAll(".preset").forEach(b => b.classList.toggle("active", b.dataset.slug === slug));
  preview("poster");
}
async function preview(kind = "loop") {
  if (exporting || !el("seed").reportValidity()) return;
  if (busy) { queued = kind; return; }
  busy = true;
  const version = ++previewVersion;
  el("status").textContent = "Simulating…";
  try {
    const body = vals();
    body.width = Math.round(360 * body.width / body.height); body.height = 360;
    if (kind === "poster") body.poster = true;
    const key = JSON.stringify(body);
    let blob = posters.get(key);
    if (!blob) {
      const res = await fetch("/api/preview", {method:"POST", headers:{"Content-Type":"application/json"}, body:key});
      if (!res.ok) throw new Error((await res.json()).error || "Preview failed");
      blob = await res.blob();
    }
    if (queued || exporting || version !== previewVersion) return;
    if (kind === "poster") {
      // Bound the tab's cache by the number of presets.
      posters.delete(key);
      posters.set(key, blob);
      if (posters.size > presets.length) posters.delete(posters.keys().next().value);
    }
    const prior = el("view").src;
    el("view").src = URL.createObjectURL(blob);
    if (prior.startsWith("blob:")) URL.revokeObjectURL(prior);
    el("status").textContent = current + (kind === "poster"
      ? " · draft still · select Draft loop to animate"
      : " · draft loop · 24 fps · 1.5 s");
  } catch (error) {
    if (version === previewVersion) el("status").textContent = "Preview failed. " + error.message;
  } finally {
    busy = false;
    if (queued) { const next = queued; queued = null; preview(next); }
  }
}
let exporting = false, lastPNG = null, previewVersion = 0;
function settingsChanged() {
  // A pending request and a cached PNG both belong to the previous controls.
  previewVersion++;
  queued = null;
  lastPNG = null;
  const view = el("view");
  if (view.src.startsWith("blob:")) {
    URL.revokeObjectURL(view.src);
    view.removeAttribute("src");
  }
  el("status").textContent = "Settings changed. Render a new preview.";
}
async function exportFmt(fmt, show = false) {
  if (exporting || !el("seed").reportValidity()) return;
  const body = vals();
  body.format = fmt;
  if (fmt === "png" && !el("pngFrame").reportValidity()) return;
  exporting = true;
  previewVersion++;
  queued = null;
  const controls = document.querySelectorAll("button, input, select");
  controls.forEach(node => node.disabled = true);
  const key = JSON.stringify(body);
  el("status").textContent = "Rendering " + fmt.toUpperCase() + "…";
  try {
    let blob = fmt === "png" && lastPNG?.key === key ? lastPNG.blob : null;
    if (!blob) {
      const res = await fetch("/api/export", {method:"POST", headers:{"Content-Type":"application/json"}, body:key});
      if (!res.ok) throw new Error((await res.json()).error || "Render failed");
      blob = await res.blob();
      if (fmt === "png") lastPNG = {key, blob};
    }
    if (fmt === "png") {
      const prior = el("view").src;
      el("view").src = URL.createObjectURL(blob);
      if (prior.startsWith("blob:")) URL.revokeObjectURL(prior);
      el("status").textContent = "Source frame " + body.frame + " · " + body.width + " × " + body.height;
      if (show) return;
    }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "emberflow-" + body.preset + "." + fmt;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
    el("status").textContent = "Saved " + a.download +
      (fmt === "png" ? " · source frame " + body.frame : " · " + body.fps + " fps · " + body.duration + " s");
  } catch (error) {
    el("status").textContent = "Export failed. " + error.message;
  } finally {
    exporting = false;
    controls.forEach(node => node.disabled = false);
  }
}
async function boot() {
  presets = await (await fetch("/api/presets")).json();
  const box = el("presets");
  presets.forEach(p => {
    const b = document.createElement("button");
    b.className = "preset"; b.dataset.slug = p.slug;
    const t = document.createElement("b"); t.textContent = p.name;
    const s = document.createElement("small"); s.textContent = p.tagline;
    b.append(t, s);
    b.onclick = () => selectPreset(p.slug);
    box.append(b);
  });
  ["buoyancy","turbulence","wind","embers"].forEach(id => {
    el(id).oninput = () => { syncLabels(); settingsChanged(); };
  });
  ["seed","pngFrame"].forEach(id => el(id).oninput = settingsChanged);
  el("size").onchange = () => { settingsChanged(); preview("poster"); };
  el("preview").onclick = () => preview("loop");
  el("stillPreview").onclick = () => exportFmt("png", true);
  document.querySelectorAll("[data-fmt]").forEach(b => b.onclick = () => exportFmt(b.dataset.fmt));
  selectPreset(current);
}
boot();
</script>
</body>
</html>
'''

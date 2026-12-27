"""Frame compositing: blackbody emission, lit smoke, bloom, sparks and scene props."""

from __future__ import annotations

import math
import tempfile
from dataclasses import replace
from itertools import islice

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from emberflow.fluid import FluidSim
from emberflow.noise import fbm
from emberflow.presets import PRESETS, EmberParams, Preset
from emberflow.shading import (
    apply_lut,
    bloom,
    build_fire_lut,
    gaussian,
    resize_field,
    to_srgb8,
    tonemap,
)


# --------------------------------------------------------------------- sparks
class EmberField:
    """Glowing sparks advected by the fluid, drawn with fading motion trails."""

    def __init__(self, sim: FluidSim, ep: EmberParams, seed: int, scale: float):
        self.sim = sim
        self.ep = ep
        self.scale = scale
        self.rng = np.random.default_rng(seed * 7919 + 17)
        self.px = np.zeros(0, np.float32)
        self.py = np.zeros(0, np.float32)
        self.vx = np.zeros(0, np.float32)
        self.vy = np.zeros(0, np.float32)
        self.age = np.zeros(0, np.float32)
        self.life = np.zeros(0, np.float32)
        self.size = np.zeros(0, np.float32)
        self.hist: list[tuple[np.ndarray, np.ndarray]] = []
        self.ids = np.zeros(0, np.int64)
        self.next_id = 0
        self.tracks: dict[int, list[tuple[float, float]]] = {}

    def step(self) -> None:
        ep, sim = self.ep, self.sim
        n_new = 0
        if ep.rate > 0:
            n_new = int(self.rng.poisson(ep.rate))
        if n_new:
            m = sim.src_mask
            ys, xs = np.nonzero(m > 0.25)
            if len(xs):
                pick = self.rng.integers(0, len(xs), n_new)
                self.px = np.concatenate([self.px, xs[pick] + self.rng.normal(0, 1.5 * ep.spread, n_new)]).astype(np.float32)
                self.py = np.concatenate([self.py, ys[pick] + self.rng.normal(0, 1.0, n_new)]).astype(np.float32)
                self.vx = np.concatenate([self.vx, self.rng.normal(0, 0.6, n_new)]).astype(np.float32)
                self.vy = np.concatenate([self.vy, -self.rng.uniform(0.6, 1.8, n_new) * ep.speed]).astype(np.float32)
                self.age = np.concatenate([self.age, np.zeros(n_new)]).astype(np.float32)
                self.life = np.concatenate([self.life, self.rng.uniform(*ep.life, n_new) * sim.fps / 1.0]).astype(np.float32)
                self.size = np.concatenate([self.size, self.rng.uniform(0.6, 1.3, n_new) * ep.size]).astype(np.float32)
                self.ids = np.concatenate([self.ids, np.arange(self.next_id, self.next_id + n_new)])
                self.next_id += n_new
        if len(self.px) == 0:
            return
        from emberflow.fluid import _sample
        fu = _sample(sim.u, self.px, self.py)
        fv = _sample(sim.v, self.px, self.py)
        self.vx = 0.82 * self.vx + 0.18 * fu + self.rng.normal(0, 0.12, len(self.px)) + ep.drift * 0.05
        self.vy = 0.82 * self.vy + 0.18 * fv - 0.10 * ep.speed * (sim.h / 256.0)
        self.px = self.px + self.vx
        self.py = self.py + self.vy
        self.age += 1
        for i, pid in enumerate(self.ids):
            tr = self.tracks.setdefault(int(pid), [])
            tr.append((float(self.px[i]), float(self.py[i])))
            if len(tr) > ep.trail + 1:
                del tr[0]
        alive = (self.age < self.life) & (self.py > -4) & (self.px > -4) & (self.px < sim.w + 4)
        for pid in self.ids[~alive]:
            self.tracks.pop(int(pid), None)
        for arr in ("px", "py", "vx", "vy", "age", "life", "size", "ids"):
            setattr(self, arr, getattr(self, arr)[alive])

    def draw(self, w: int, h: int) -> np.ndarray:
        layer = Image.new("RGB", (w, h), (0, 0, 0))
        d = ImageDraw.Draw(layer)
        sx, sy = w / self.sim.w, h / self.sim.h
        for i, pid in enumerate(self.ids):
            t = 1.0 - self.age[i] / max(self.life[i], 1)
            flick = 0.75 + 0.25 * np.sin(self.age[i] * 0.9 + pid)
            b = float(np.clip(t, 0, 1) ** 0.7 * flick * self.ep.glow)
            col = (int(255 * b), int(190 * b * (0.55 + 0.45 * t)), int(80 * b * t))
            tr = self.tracks.get(int(pid), [])
            pts = [(x * sx, y * sy) for x, y in tr]
            for k in range(1, len(pts)):
                f = k / len(pts)
                c = tuple(int(v * f * 0.55) for v in col)
                d.line([pts[k - 1], pts[k]], fill=c, width=max(1, int(round(self.size[i] * sx * 0.6))))
            r = max(0.7, self.size[i] * sx * 0.75)
            x, y = self.px[i] * sx, self.py[i] * sy
            d.ellipse([x - r, y - r, x + r, y + r], fill=col)
            if b > 0.6:
                d.point((x, y), fill=(255, 240, 200))
        arr = np.asarray(layer, np.float32) / 255.0
        glow = gaussian(arr, 2.2 * sx * 0.8)
        return arr + 0.9 * glow


# --------------------------------------------------------------------- scenes
def _grid(w: int, h: int):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return xx / w, yy / h


def background(p: Preset, w: int, h: int, seed: int) -> np.ndarray:
    x, y = _grid(w, h)
    t = y[..., None]
    top = np.array(p.bg_top, np.float32)
    bot = np.array(p.bg_bottom, np.float32)
    bg = top * (1 - t) + bot * t
    if p.scene == "torch":
        # rough stone block wall
        bw, bh = 0.25, 0.11
        row = np.floor(y / bh)
        xo = x + 0.5 * bw * (row % 2)
        col = np.floor(xo / bw)
        tone = ((np.sin(row * 12.9898 + col * 78.233 + seed) * 43758.5453) % 1.0)
        fx = np.abs((xo / bw) % 1.0 - 0.5)
        fy = np.abs((y / bh) % 1.0 - 0.5)
        edge = np.minimum(np.clip((0.5 - fx) * bw * w / 3.0, 0, 1), np.clip((0.5 - fy) * bh * h / 3.0, 0, 1))
        n = fbm(x * 9, y * 9, seed + 2, 4)
        stone = (0.030 + 0.022 * tone + 0.012 * n) * (0.35 + 0.65 * edge)
        bg = np.stack([stone * 1.0, stone * 0.92, stone * 0.86], -1).astype(np.float32)
    elif p.scene == "forge":
        n = fbm(x * 5, y * 5, seed + 4, 4)
        base = 0.012 + 0.008 * n
        bg = np.stack([base * 1.1, base * 0.95, base * 0.9], -1).astype(np.float32)
    elif p.scene == "wildfire":
        n = fbm(x * 3, y * 3, seed + 6, 3)
        base = 0.003 + 0.002 * n
        bg = np.stack([base * 0.9, base * 0.95, base * 1.3], -1).astype(np.float32)
    return bg.astype(np.float32)


def _soft_mask(img: Image.Image, blur: float = 0.8) -> np.ndarray:
    return np.asarray(img.filter(ImageFilter.GaussianBlur(blur)), np.float32) / 255.0


def _stone_sprite(sw: int, sh: int, shade: float, rng) -> Image.Image:
    """Rounded river stone with top-left key light, warm rim from the fire and fine grain."""
    ss = 3
    W, H = max(4, sw) * ss, max(4, sh) * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W / 2) / (W / 2)
    ny = (yy - H / 2) / (H / 2)
    wob = 1.0 + 0.05 * np.sin(np.arctan2(ny, nx) * 3 + rng.uniform(0, 6.28))
    rad = np.sqrt(nx * nx + ny * ny) / wob
    inside = np.clip((1.0 - rad) * W / 3.0, 0, 1)
    # fake sphere normal
    nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))
    lam = np.clip(-0.45 * nx - 0.55 * ny + 0.7 * nz, 0, 1)
    base = shade / 255.0
    lum = base * (0.45 + 1.15 * lam)
    grain = fbm(xx / (3.0 * ss), yy / (3.0 * ss), int(rng.integers(0, 999)), 3)
    lum *= 1.0 + 0.18 * grain
    warm = np.clip(-ny, 0, 1) ** 2 * np.clip(1 - rad, 0, 1) * 0.10
    rgb = np.stack([lum * 1.0 + warm * 1.2, lum * 0.93 + warm * 0.6, lum * 0.86 + warm * 0.2], -1)
    arr = np.dstack([np.clip(rgb, 0, 1) * 255, inside * 255]).astype(np.uint8)
    return Image.fromarray(arr, "RGBA").resize((max(4, sw), max(4, sh)), Image.Resampling.LANCZOS)


def draw_props_back(p: Preset, w: int, h: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (colour, opacity) of props drawn behind the flame."""
    col = Image.new("RGB", (w, h), (0, 0, 0))
    msk = Image.new("L", (w, h), 0)
    dm = ImageDraw.Draw(msk)
    s = p.sim
    cx = s.source_x * w
    if p.scene == "campfire":
        rng = np.random.default_rng(seed + 3)
        gy = s.source_y * h
        # stones ring
        for i in range(11):
            a = np.pi * (0.05 + 0.9 * i / 10)
            rx = w * 0.40
            sx_ = cx + np.cos(a) * rx * (1 if i % 2 else 0.96)
            sy_ = gy + h * 0.075 + np.sin(a) * h * 0.035
            rr = w * rng.uniform(0.045, 0.062)
            box = [sx_ - rr, sy_ - rr * 0.72, sx_ + rr, sy_ + rr * 0.72]
            shade = rng.uniform(24, 38)
            st = _stone_sprite(int(rr * 2) + 2, int(rr * 1.44) + 2, shade, rng)
            px_, py_ = int(sx_ - st.width / 2), int(sy_ - st.height / 2)
            col.paste(st, (px_, py_), st)
            msk.paste(st.split()[3], (px_, py_), st.split()[3])
        # crossed logs
        for ang, off, ln in ((-22, -0.10, 0.46), (20, 0.10, 0.46), (4, 0.0, 0.40)):
            log = Image.new("RGBA", (int(w * ln), int(h * 0.055)), (0, 0, 0, 0))
            dl = ImageDraw.Draw(log)
            dl.rounded_rectangle([0, 0, log.width - 1, log.height - 1], radius=log.height // 2, fill=(58, 36, 22, 255))
            for k in range(5):
                yy = int(log.height * (0.2 + 0.15 * k))
                dl.line([(log.height // 2, yy), (log.width - log.height // 2, yy + 1)], fill=(40, 24, 14, 255), width=1)
            dl.ellipse([log.width - log.height, 0, log.width - 1, log.height - 1], fill=(96, 66, 40, 255))
            dl.ellipse([log.width - log.height * 0.8, log.height * 0.2, log.width - log.height * 0.2, log.height * 0.8],
                       outline=(60, 38, 22, 255))
            log = log.rotate(ang, expand=True, resample=Image.Resampling.BICUBIC)
            px = int(cx + off * w - log.width / 2)
            py = int(gy + h * 0.035 - log.height / 2)
            col.paste(log, (px, py), log)
            msk.paste(log.split()[3], (px, py), log.split()[3])
    if p.scene == "forge":
        # bed of glowing coals and a dark iron rim of the hearth
        rng = np.random.default_rng(seed + 5)
        gy = s.source_y * h + h * 0.03
        heat = Image.new("RGB", (w, h), (0, 0, 0))
        dh = ImageDraw.Draw(heat)
        coals = []
        for _ in range(30):
            cxx = cx + rng.uniform(-0.24, 0.24) * w
            cyy = gy + rng.uniform(-0.01, 0.035) * h
            rr = w * rng.uniform(0.024, 0.044)
            coals.append((cxx, cyy, rr, rng.uniform(0, 1)))
        coals.sort(key=lambda c: c[1])
        for cxx, cyy, rr, q in coals:
            box = [cxx - rr, cyy - rr * 0.7, cxx + rr, cyy + rr * 0.7]
            base = (int(16 + 12 * q), int(11 + 7 * q), int(9 + 4 * q))
            dh.ellipse(box, fill=base)
            dh.arc(box, 200, 330, fill=(int(48 + 30 * q), int(26 + 14 * q), 14), width=max(1, w // 300))
            dm.ellipse(box, fill=255)
        glow = np.asarray(heat, np.float32) / 255.0
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        hot = np.zeros((h, w), np.float32)
        for cxx, cyy, rr, q in coals:
            hot += (0.35 + 0.65 * q) * np.exp(-(((xx - cxx) / (rr * 0.9)) ** 2 + ((yy - cyy) / (rr * 0.65)) ** 2))
        hot = np.clip(hot, 0, 1)
        ember = np.stack([0.95 * hot ** 1.2, 0.32 * hot ** 1.8, 0.06 * hot ** 2.6], -1)
        m = np.asarray(msk, np.float32) / 255.0
        return (glow * (1 - 0.55 * hot[..., None]) + ember * 0.75).astype(np.float32), m[..., None]
    return np.asarray(col, np.float32) / 255.0, np.asarray(msk, np.float32)[..., None] / 255.0


def draw_props_front(p: Preset, w: int, h: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    col = Image.new("RGB", (w, h), (0, 0, 0))
    msk = Image.new("L", (w, h), 0)
    dc, dm = ImageDraw.Draw(col), ImageDraw.Draw(msk)
    s = p.sim
    cx = s.source_x * w
    sy = s.source_y * h
    if p.scene == "candle":
        cw = w * 0.13
        top = sy + h * 0.035
        # wick
        dc.line([(cx, sy - h * 0.004), (cx + w * 0.004, top + h * 0.004)], fill=(18, 14, 12), width=max(2, w // 150))
        dm.line([(cx, sy - h * 0.004), (cx + w * 0.004, top + h * 0.004)], fill=255, width=max(2, w // 150))
        # body with cylindrical shading
        body = Image.new("RGB", (w, h), (0, 0, 0))
        db = ImageDraw.Draw(body)
        db.rectangle([cx - cw / 2, top, cx + cw / 2, h], fill=(255, 255, 255))
        db.ellipse([cx - cw / 2, top - cw * 0.16, cx + cw / 2, top + cw * 0.16], fill=(255, 255, 255))
        m = np.asarray(body.convert("L"), np.float32) / 255.0
        xs = np.clip((np.arange(w) - (cx - cw / 2)) / cw, 0, 1)
        shade = 0.55 + 0.45 * np.sin(np.clip(xs * 1.15, 0, 1) * np.pi) ** 0.7
        wax = np.array([0.93, 0.84, 0.66], np.float32)
        c = wax[None, None, :] * shade[None, :, None]
        # warm translucency near the top from the flame
        yy = np.arange(h)[:, None, None]
        warm = np.exp(-np.maximum(yy - top, 0) / (h * 0.07))
        c = c * (1 - 0.35 * warm) + np.array([1.0, 0.62, 0.25], np.float32) * 0.55 * warm
        col = c
        msk_np = m
        wick = Image.new("L", (w, h), 0)
        ImageDraw.Draw(wick).line([(cx, sy - h * 0.004), (cx + w * 0.004, top + h * 0.004)], fill=255,
                                  width=max(2, w // 150))
        wm = np.asarray(wick, np.float32) / 255.0
        col = col * (1 - wm[..., None]) + np.array([0.05, 0.035, 0.03]) * wm[..., None]
        return col.astype(np.float32), np.maximum(msk_np, wm)[..., None]
    if p.scene == "incense":
        top = sy + h * 0.004
        dc.line([(cx, top), (cx + w * 0.01, h)], fill=(92, 52, 30), width=max(2, w // 170))
        dm.line([(cx, top), (cx + w * 0.01, h)], fill=255, width=max(2, w // 170))
        r = max(2, w // 120)
        dc.ellipse([cx - r, top - r, cx + r, top + r], fill=(255, 110, 40))
        dm.ellipse([cx - r, top - r, cx + r, top + r], fill=255)
        hw = w * 0.16
        hy = h * 0.955
        dc.ellipse([cx - hw, hy - h * 0.02, cx + hw + w * 0.01, hy + h * 0.025], fill=(34, 28, 26))
        dm.ellipse([cx - hw, hy - h * 0.02, cx + hw + w * 0.01, hy + h * 0.025], fill=255)
    if p.scene == "torch":
        # iron wall bracket and wrapped torch head, angled
        head = Image.new("RGBA", (int(w * 0.13), int(h * 0.16)), (0, 0, 0, 0))
        dh = ImageDraw.Draw(head)
        dh.polygon([(head.width * 0.15, 0), (head.width * 0.85, 0), (head.width * 0.68, head.height),
                    (head.width * 0.32, head.height)], fill=(46, 34, 28, 255))
        for k in range(4):
            yy = head.height * (0.15 + 0.2 * k)
            dh.line([(head.width * 0.18, yy), (head.width * 0.82, yy + head.height * 0.08)], fill=(78, 60, 44, 255),
                    width=max(2, w // 160))
        head = head.rotate(-18, expand=True, resample=Image.Resampling.BICUBIC)
        px, py = int(cx - head.width * 0.5), int(sy + h * 0.005)
        col.paste(head, (px, py), head)
        msk.paste(head.split()[3], (px, py), head.split()[3])
        dc.line([(px + head.width * 0.62, py + head.height * 0.8), (w * 0.98, h * 0.99)], fill=(52, 36, 24),
                width=max(4, w // 40))
        dm.line([(px + head.width * 0.62, py + head.height * 0.8), (w * 0.98, h * 0.99)], fill=255,
                width=max(4, w // 40))
    return np.asarray(col, np.float32) / 255.0, np.asarray(msk, np.float32)[..., None] / 255.0


# --------------------------------------------------------------------- render
class Renderer:
    """Turns simulation fields into lit, bloomed, dithered frames."""

    def __init__(self, preset: Preset, width: int, height: int, seed: int = 0):
        self.p = preset
        self.w, self.h = int(width), int(height)
        self.seed = seed
        self.lut = build_fire_lut(tint=preset.tint, hot_k=preset.hot_k, blue_base=preset.blue_base)
        self.bg = background(preset, self.w, self.h, seed)
        self.back_c, self.back_m = draw_props_back(preset, self.w, self.h, seed)
        self.front_c, self.front_m = draw_props_front(preset, self.w, self.h, seed)
        self.rng = np.random.Generator(np.random.PCG64(seed + 99))
        x, y = _grid(self.w, self.h)
        self.x, self.y = x, y

    def _blue_zone(self, s: np.ndarray, sim: FluidSim) -> np.ndarray:
        """Store a spatial mask of the candle's blue reaction zone at the wick."""
        sy = self.p.sim.source_y
        sx = self.p.sim.source_x
        dx = (self.x - sx) / 0.045
        dy = (self.y - sy + 0.004) / 0.022
        self.blue_mask = np.exp(-(dx * dx + dy * dy)).astype(np.float32)
        return s

    def compose(self, sim: FluidSim, sparks: np.ndarray | None = None) -> np.ndarray:
        p = self.p
        w, h = self.w, self.h
        temp = resize_field(sim.temp, w, h)
        smoke = resize_field(sim.smoke, w, h)
        fuel = resize_field(sim.fuel, w, h)
        flame = np.maximum(p.flame_fuel * fuel + p.flame_temp * temp, 0.0)
        if p.flame_gamma != 1.0:
            flame = flame ** p.flame_gamma
        s = 1.0 - np.exp(-flame * p.emission)
        if p.blue_base > 0:
            s = self._blue_zone(s, sim)
        fire = apply_lut(s, self.lut)
        if p.blue_base > 0:
            bm = self.blue_mask * np.clip(s * 3.0, 0, 1) * p.blue_base
            blue = np.array([0.18, 0.32, 1.0], np.float32) * 0.9
            fire = fire * (1 - 0.75 * bm[..., None]) + blue * bm[..., None] * (0.35 + 0.65 * np.clip(s * 2, 0, 1)[..., None])

        # smoke: opacity from density, colour lit by ambient + scattered firelight
        dens = np.maximum(smoke, 0) * p.smoke_gain
        alpha = (1.0 - np.exp(-dens * 1.4)) * p.smoke_opacity
        alpha *= np.clip(1.0 - s * 1.6, 0.0, 1.0)
        light = gaussian(fire, w * 0.05)
        lum = light.mean(-1, keepdims=True)
        amb = 0.55 + 0.45 * (1.0 - self.y[..., None])
        scol = np.array(p.smoke_color, np.float32) * amb * 0.35
        scol = scol + p.smoke_light * (light * 1.6 + lum * np.array([1.0, 0.55, 0.25], np.float32))
        # self-shadowing: smoke is slightly darker where dense
        scol = scol / (1.0 + 0.35 * dens[..., None])
        if p.smoke_relief > 0:
            # directional relief: light the smoke from the upper left so folds read as silky sheets
            tau = gaussian(np.maximum(dens, 0).astype(np.float32), max(1.0, w / 240.0))
            gy, gx = np.gradient(tau)
            lit = np.clip(0.5 - (gx * 0.8 - gy * 0.6) * (w / 6.0) * p.smoke_relief, 0.08, 1.0)
            scol = scol * (0.45 + 1.1 * lit)[..., None]

        img = self.bg.copy()
        img = img * (1 - self.back_m) + self.back_c * self.back_m
        # firelight on the scene around the source
        fx = np.exp(-(((self.x - p.sim.source_x) / 0.55) ** 2 + ((self.y - p.sim.source_y) / 0.45) ** 2))
        flick = 0.8 + 0.2 * float(np.clip(temp.max() / 2.0, 0, 1))
        glow_amt = 0.035 if p.scene in ("wildfire", "campfire") else (0.012 if p.scene == "incense" else 0.10)
        img = img + fx[..., None] * np.array([0.10, 0.045, 0.015], np.float32) * flick * (0.4 + p.smoke_light) * (glow_amt / 0.10)
        img = img * (1 - alpha[..., None]) + scol * alpha[..., None]
        img = img + fire
        if sparks is not None:
            img = img + sparks
        img = img * (1 - self.front_m) + self.front_c * (0.35 + 0.65 * fx[..., None] * flick) * self.front_m
        img = bloom(img, p.bloom, p.bloom_radius * w / 360.0)
        # gentle vignette
        vig = 1.0 - 0.35 * np.clip(((self.x - 0.5) ** 2 + (self.y - 0.5) ** 2) / 0.5, 0, 1) ** 1.5
        img = img * vig[..., None]
        out = tonemap(img * p.exposure)
        return to_srgb8(out, self.rng)


def simulate_frames(preset: str | Preset, width: int = 360, height: int = 540, seed: int = 0,
                    frames: int = 1, fps: int = 30, overrides: dict | None = None,
                    sim_scale: float = 1.0, *, start: int = 0):
    """Yield RGB uint8 images from zero-based start to frames (exclusive)."""
    if isinstance(preset, str) and preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    if not isinstance(frames, int) or frames < 1:
        raise ValueError("frames must be a positive integer")
    if type(start) is not int or not 0 <= start < frames:
        raise ValueError("start must be a zero-based frame index")
    if not all(isinstance(x, int) and x >= 2 for x in (width, height)):
        raise ValueError("width and height must be at least two whole pixels")
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(sim_scale) or sim_scale <= 0:
        raise ValueError("fps and sim_scale must be positive and finite")
    p = PRESETS[preset] if isinstance(preset, str) else preset
    if overrides:
        p = apply_overrides(p, overrides)
    sh = max(64, int(p.sim_h * sim_scale))
    sw = max(32, int(round(sh * width / height)))
    sim = FluidSim(sw, sh, p.sim, seed=seed, fps=fps)
    sparks = EmberField(sim, p.embers, seed, 1.0)
    ren = Renderer(p, width, height, seed)
    for _ in range(p.warmup + start):
        sim.step()
        sparks.step()
    # to_srgb8 consumes two float32 arrays per frame, exactly one PCG64
    # output per pixel even at odd dimensions. Skip only raster work.
    if start:
        ren.rng.bit_generator.advance(start * width * height)
    for _ in range(start, frames):
        sim.step()
        sparks.step()
        sp = sparks.draw(width, height) if p.embers.rate > 0 else None
        yield ren.compose(sim, sp)


def apply_overrides(p: Preset, ov: dict) -> Preset:
    sim_keys = {"buoyancy", "turbulence", "wind", "vorticity", "cooling"}
    unknown = set(ov) - sim_keys - {"embers", "bloom", "exposure", "smoke_opacity"}
    if unknown:
        raise ValueError(f"unknown override(s): {', '.join(sorted(unknown))}")
    for key, value in ov.items():
        if value is not None and not math.isfinite(float(value)):
            raise ValueError(f"{key} must be finite")
    sp = {k: float(v) for k, v in ov.items() if k in sim_keys and v is not None}
    sim = replace(p.sim, **sp) if sp else p.sim
    emb = p.embers
    if ov.get("embers") is not None:
        emb = replace(emb, rate=float(ov["embers"]))
    kw = {"sim": sim, "embers": emb}
    for k in ("bloom", "exposure", "smoke_opacity"):
        if ov.get(k) is not None:
            kw[k] = float(ov[k])
    return replace(p, **kw)


_OVERLAP_BYTES = 32 * 1024 * 1024


def _loop_overlap(frames: int, fps: int, loop_frames: int | None = None) -> int:
    """Number of opening source frames moved into the final crossfade."""
    k = loop_frames if loop_frames is not None else max(2, min(frames // 3, int(fps * 0.6)))
    if not isinstance(k, int) or k < 1:
        raise ValueError("loop_frames must be a positive integer")
    return min(k, frames - 1)


def render_clip(preset, width: int = 360, height: int = 540, seed: int = 0,
                frames: int = 90, fps: int = 30, overrides: dict | None = None,
                sim_scale: float = 1.0, loop: bool = False, loop_frames: int | None = None):
    """Yield clip frames; with loop the tail is crossfaded into the head for a seamless loop."""
    if not loop or frames == 1:
        yield from simulate_frames(preset, width, height, seed, frames, fps, overrides, sim_scale)
        return
    if not isinstance(frames, int) or frames < 1:
        raise ValueError("frames must be a positive integer")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    k = _loop_overlap(frames, fps, loop_frames)
    # Rotate the cycle by k frames. Large overlaps spill to one temporary
    # file so full-resolution loops use at most one head frame at a time.
    source = simulate_frames(preset, width, height, seed, frames + k, fps, overrides, sim_scale)
    with tempfile.SpooledTemporaryFile(max_size=_OVERLAP_BYTES) as head:
        for frame in islice(source, k):
            head.write(memoryview(np.ascontiguousarray(frame)))
        head.seek(0)
        yield from islice(source, frames - k)
        for i, end in enumerate(source):
            start = np.frombuffer(head.read(end.nbytes), np.uint8).reshape(end.shape)
            a = (i + 0.5) / k
            a = a * a * (3 - 2 * a)
            mixed = end.astype(np.float32) * (1 - a) + start.astype(np.float32) * a
            yield np.clip(np.rint(mixed), 0, 255).astype(np.uint8)


def render_still(preset, width=360, height=540, seed=0, frame=1, **kwargs) -> np.ndarray:
    """Render one 1-based frame while advancing earlier simulation steps without drawing them."""
    if not isinstance(frame, int) or frame < 1:
        raise ValueError("frame must be a positive integer")
    return next(simulate_frames(preset, width, height, seed, frame, start=frame - 1, **kwargs))

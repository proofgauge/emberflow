"""Proof sheet: a 3x2 showcase of the six fire and smoke presets."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from emberflow.presets import PRESETS, list_presets
from emberflow.render import simulate_frames

BG = (12, 10, 10)
INK = (244, 232, 214)
MUTED = (168, 146, 124)
ACCENT = (236, 146, 64)

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
_BOLD_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for path in (_BOLD_CANDIDATES if bold else _FONT_CANDIDATES):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _shadow(canvas: Image.Image, box: tuple[int, int, int, int], blur: int, alpha: int) -> None:
    x0, y0, x1, y1 = box
    pad = blur * 3
    sh = Image.new("L", (x1 - x0 + pad * 2, y1 - y0 + pad * 2), 0)
    ImageDraw.Draw(sh).rectangle([pad, pad, pad + x1 - x0, pad + y1 - y0], fill=alpha)
    sh = sh.filter(ImageFilter.GaussianBlur(blur))
    canvas.paste(Image.new("RGB", sh.size, (0, 0, 0)), (x0 - pad, y0 - pad + blur // 2), sh)


def proof_sheet(panel_w: int = 420, seed: int = 3, frame: int = 24) -> Image.Image:
    """Render all six presets and lay them out as a labelled 3x2 sheet."""
    slugs = list_presets()
    cols, rows = 3, 2
    pw = int(panel_w)
    ph = int(round(pw * 1.5))
    gap_x, gap_y = int(pw * 0.09), int(pw * 0.1)
    side = int(pw * 0.14)
    head_h = int(pw * 0.40)
    label_h = int(pw * 0.2)
    W = side * 2 + cols * pw + (cols - 1) * gap_x
    H = head_h + rows * (ph + label_h) + (rows - 1) * gap_y + int(pw * 0.12)

    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    xx = np.linspace(-1, 1, W, dtype=np.float32)[None, :]
    glow = np.exp(-((xx / 0.9) ** 2 + ((yy - 0.0) / 0.35) ** 2))
    bg = np.zeros((H, W, 3), np.float32)
    bg[...] = np.array(BG, np.float32) / 255.0
    bg += glow[..., None] * np.array([0.07, 0.035, 0.015], np.float32)
    canvas = Image.fromarray((np.clip(bg, 0, 1) * 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(canvas)

    f_title = _font(int(pw * 0.105), bold=True)
    f_sub = _font(int(pw * 0.042))
    f_name = _font(int(pw * 0.052), bold=True)
    f_tag = _font(int(pw * 0.034))
    d.text((side, int(head_h * 0.30)), "emberflow", font=f_title, fill=INK)
    d.text((side, int(head_h * 0.66)), "Procedural fire, candle flame, campfire and smoke fluid simulator  ·  six presets",
           font=f_sub, fill=MUTED)
    d.line([(side, head_h - int(pw * 0.04)), (W - side, head_h - int(pw * 0.04))], fill=(58, 42, 32), width=2)

    for i, slug in enumerate(slugs):
        p = PRESETS[slug]
        r, c = divmod(i, cols)
        x = side + c * (pw + gap_x)
        y = head_h + r * (ph + label_h + gap_y)
        frames = list(simulate_frames(slug, pw, ph, seed, frame))
        panel = Image.fromarray(frames[-1], "RGB")
        _shadow(canvas, (x, y, x + pw, y + ph), blur=max(6, pw // 30), alpha=170)
        canvas.paste(panel, (x, y))
        d.rectangle([x - 1, y - 1, x + pw, y + ph], outline=(64, 46, 34))
        ty = y + ph + int(pw * 0.035)
        d.text((x, ty), p.name, font=f_name, fill=INK)
        d.text((x + pw, ty + int(pw * 0.012)), slug, font=f_tag, fill=ACCENT, anchor="ra")
        d.text((x, ty + int(pw * 0.075)), p.tagline, font=f_tag, fill=MUTED)
    return canvas

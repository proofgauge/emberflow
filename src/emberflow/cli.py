"""Command-line interface for emberflow."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from emberflow import __version__
from emberflow.media import (
    IMAGE_EXTS,
    VIDEO_EXTS,
    _gif_ticks,
    _target,
    clip_frame_count,
    save_image,
    write_clip,
)
from emberflow.presets import PRESETS, list_presets
from emberflow.render import render_clip, render_still


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="emberflow",
        description="Procedural fire, candle flame, campfire and smoke plume fluid simulator.",
    )
    p.add_argument("--version", action="version", version=f"emberflow {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("render", help="render a preset to PNG, GIF or MP4")
    r.add_argument("-p", "--preset", default="campfire-hearth", choices=list_presets())
    r.add_argument("-o", "--output", default="emberflow.mp4", help="output path (.png .jpg .gif .mp4)")
    r.add_argument("--seed", type=int, default=3)
    r.add_argument("--duration", type=float, default=3.0, help="clip length in seconds")
    r.add_argument("--fps", type=int, default=30)
    r.add_argument("--width", type=int, default=540)
    r.add_argument("--height", type=int, default=810)
    r.add_argument("--buoyancy", type=float, default=None, help="override buoyancy")
    r.add_argument("--turbulence", type=float, default=None, help="override curl-noise turbulence")
    r.add_argument("--wind", type=float, default=None, help="override horizontal wind (+ right, - left)")
    r.add_argument("--embers", type=float, default=None, help="override ember spawn rate per frame")
    r.add_argument("--vorticity", type=float, default=None, help="override vorticity confinement")
    r.add_argument("--bloom", type=float, default=None, help="override bloom strength")
    r.add_argument("--exposure", type=float, default=None, help="override exposure")
    r.add_argument("--frame", type=int, default=30, help="for PNG: 1-based frame after warm-up to save")
    r.add_argument("--loop", action="store_true", help="crossfade the clip ends into a seamless loop")
    r.add_argument("--quality", type=float, default=1.0, help="simulation resolution scale (0.5 = faster)")

    s = sub.add_parser("sheet", help="render the 3x2 six-preset proof sheet")
    s.add_argument("-o", "--output", default="proof-sheet.png")
    s.add_argument("--panel-width", type=int, default=420)
    s.add_argument("--seed", type=int, default=3)

    st = sub.add_parser("studio", help="launch the local dark-mode web studio")
    st.add_argument("--host", default="127.0.0.1")
    st.add_argument("--port", type=int, default=8765)
    st.add_argument("--no-browser", action="store_true")

    sub.add_parser("presets", help="list the six fire and smoke presets")
    return p


def overrides_from_args(ns: argparse.Namespace) -> dict:
    keys = ("buoyancy", "turbulence", "wind", "embers", "vorticity", "bloom", "exposure")
    return {k: getattr(ns, k) for k in keys if getattr(ns, k, None) is not None}


def cmd_render(ns: argparse.Namespace) -> int:
    out = Path(ns.output)
    ext = out.suffix.lower()
    if ext not in IMAGE_EXTS | VIDEO_EXTS:
        raise ValueError(f"unsupported output type '{ext}'; use .png, .jpg, .gif or .mp4")
    if ns.width < 32 or ns.height < 32 or ns.width > 4096 or ns.height > 4096:
        raise ValueError("width and height must be between 32 and 4096")
    ov = overrides_from_args(ns)
    if ext in IMAGE_EXTS:
        _target(out, IMAGE_EXTS)
        frame = render_still(ns.preset, ns.width, ns.height, ns.seed, ns.frame,
                             fps=ns.fps, overrides=ov, sim_scale=ns.quality)
        save_image(frame, out)
        print(f"wrote {out} ({ns.width}x{ns.height}, {ns.preset})")
        return 0
    n = clip_frame_count(ns.duration, ns.fps)
    frames = render_clip(ns.preset, ns.width, ns.height, ns.seed, n, fps=ns.fps, overrides=ov,
                         sim_scale=ns.quality, loop=ns.loop)
    count = write_clip(frames, out, ns.fps)
    seconds = _gif_ticks(count, ns.fps) / 100 if ext == ".gif" else count / ns.fps
    w, h = ns.width, ns.height
    if ext == ".mp4":
        w, h = w + w % 2, h + h % 2
    unit = "frame" if count == 1 else "frames"
    print(f"wrote {out} ({count} {unit}, {w}x{h}, {seconds:.6g} s, {ns.preset})")
    return 0


def cmd_sheet(ns: argparse.Namespace) -> int:
    from emberflow.sheet import proof_sheet

    _target(ns.output, IMAGE_EXTS)
    sheet = proof_sheet(panel_w=ns.panel_width, seed=ns.seed)
    save_image_pil(sheet, ns.output)
    print(f"wrote {ns.output} ({sheet.width}x{sheet.height})")
    return 0


def save_image_pil(img, path) -> None:
    import numpy as np

    save_image(np.asarray(img.convert("RGB")), path)


def cmd_presets() -> int:
    for slug in list_presets():
        p = PRESETS[slug]
        print(f"{slug:<18} {p.name:<18} {p.tagline}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ns = build_parser().parse_args(argv)
    try:
        if ns.cmd == "render":
            return cmd_render(ns)
        if ns.cmd == "sheet":
            return cmd_sheet(ns)
        if ns.cmd == "presets":
            return cmd_presets()
        if ns.cmd == "studio":
            from emberflow.studio import serve

            serve(ns.host, ns.port, open_browser=not ns.no_browser)
            return 0
    except (ValueError, OSError, RuntimeError, OverflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

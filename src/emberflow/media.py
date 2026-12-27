"""Staged stills, palette GIFs and streamed H.264 MP4 output."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path

import numpy as np
from PIL import GifImagePlugin, Image

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_EXTS = {".gif", ".mp4"}


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg was not found on PATH. It is required for MP4 output")
    return exe


def _target(path: str | Path, supported: set[str]) -> Path:
    p = Path(path)
    if p.suffix.lower() not in supported:
        raise ValueError(f"unsupported extension {p.suffix}")
    # A missing directory can hide a final symlink in new/../link.png.
    # Resolve the parent alone so a dangling link remains visible.
    entry = p.parent.resolve() / p.name
    if entry.is_symlink() or (entry.exists() and not entry.is_file()):
        raise ValueError("output must be a regular file")
    return p


def _clip_target(path: str | Path, fps: float) -> Path:
    p = _target(path, VIDEO_EXTS)
    if (isinstance(fps, bool) or not math.isfinite(fps) or fps <= 0
            or (p.suffix.lower() == ".gif" and not 1 <= fps <= 100)):
        raise ValueError("fps must be finite and positive, and 1 to 100 for GIF")
    return p


def clip_frame_count(duration: float, fps: float) -> int:
    """Round the requested duration to whole frames, including one-frame clips."""
    if duration <= 0 or fps <= 0 or not math.isfinite(duration * fps):
        raise ValueError("duration and fps must be positive and finite")
    return max(1, round(duration * fps))


def _gif_ticks(count: int, fps: float) -> int:
    return math.floor(100 * count / fps + 0.5)


def _rgb(frame: np.ndarray) -> np.ndarray:
    if (not isinstance(frame, np.ndarray) or np.ma.isMaskedArray(frame) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3 or not all(frame.shape)):
        raise ValueError("expected an H x W x 3 uint8 RGB frame")
    return frame


def save_image(arr: np.ndarray, path: str | Path) -> None:
    p = _target(path, IMAGE_EXTS)
    img = Image.fromarray(_rgb(arr))
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=p.parent, prefix=".emberflow-") as tmp:
        staged = Path(tmp) / ("still" + p.suffix)
        if p.suffix.lower() in (".jpg", ".jpeg"):
            img.save(staged, quality=95, subsampling=0)
        else:
            img.save(staged)
        # Validate the staged file before replacing a previous good image.
        try:
            with Image.open(staged) as saved:
                if saved.size != img.size:
                    raise RuntimeError("encoder produced unexpected image dimensions")
                saved.verify()
        except (OSError, SyntaxError, EOFError) as exc:
            raise OSError("could not verify the encoded image") from exc
        staged.replace(_target(p, IMAGE_EXTS))


class ClipWriter:
    """Write a single-pass RGB sequence, publishing only a complete clip."""

    def __init__(self, path: str | Path, width: int, height: int, fps: float, crf: int = 15):
        if not (isinstance(width, int) and isinstance(height, int)
                and 0 < width <= 65535 and 0 < height <= 65535):
            raise ValueError("invalid clip dimensions")
        self.path = _clip_target(path, fps)
        self.gif = self.path.suffix.lower() == ".gif"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.w, self.h = width, height
        self.fps = fps
        self.count = 0
        self.proc = None
        self.closed = False
        self.temp = tempfile.TemporaryDirectory(dir=self.path.parent, prefix=".emberflow-")
        self.work = Path(self.temp.name)
        self.staged = self.work / ("result" + self.path.suffix)
        self.log = self.work / "encoder.log"
        if not self.gif:
            try:
                cmd = [ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                       "-s", f"{self.w}x{self.h}", "-r", str(fps), "-i", "-",
                       "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "slow",
                       "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.staged)]
                # A disk log cannot deadlock a full stderr pipe during a stdin write.
                with self.log.open("wb") as err:
                    self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err)
            except BaseException:
                self.abort()
                raise

    def write(self, arr: np.ndarray) -> None:
        if self.closed:
            raise RuntimeError("writer is closed")
        try:
            if _rgb(arr).shape != (self.h, self.w, 3):
                raise ValueError(f"frame {self.count} must be {self.w}x{self.h}")
            if self.gif:
                Image.fromarray(arr).save(self.work / f"{self.count}.png", compress_level=1)
            else:
                assert self.proc is not None and self.proc.stdin is not None
                try:
                    self.proc.stdin.write(arr.tobytes())
                except BrokenPipeError as exc:
                    raise self._failure() from exc
            self.count += 1
        except BaseException:
            self.abort()
            raise

    def _failure(self) -> RuntimeError:
        return RuntimeError("ffmpeg failed: " + self.log.read_text(errors="replace").strip())

    def _save_gif(self) -> None:
        # Bound the global palette sample independently of frame size and count.
        w, h = min(self.w, 256), min(self.h, 256)
        limit = min(256, (24 * 256 * 256) // (w * h))
        sample = np.linspace(0, self.count - 1, min(limit, self.count), dtype=int)
        strip = Image.new("RGB", (w, h * len(sample)))
        for i, index in enumerate(sample):
            with Image.open(self.work / f"{index}.png") as frame:
                strip.paste(frame.resize((w, h), Image.Resampling.NEAREST), (0, i * h))
        palette = strip.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        # Pillow's multi-frame save coalesces repeats and buffers the full clip.
        # Encode one complete image block at a time with a common colour table.
        ticks = 0
        with self.staged.open("wb") as out:
            for i in range(self.count):
                with Image.open(self.work / f"{i}.png") as frame:
                    indexed = frame.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG)
                if i == 0:
                    header, _ = GifImagePlugin.getheader(indexed, info={"loop": 0, "optimize": False})
                    out.writelines(header)
                boundary = _gif_ticks(i + 1, self.fps)
                delay = 10 * (boundary - ticks)
                out.writelines(GifImagePlugin.getdata(indexed, duration=delay, disposal=1))
                ticks = boundary
            out.write(b";")

    def abort(self) -> None:
        """Discard staged data and reap the encoder, including on producer errors."""
        if self.closed:
            return
        self.closed = True
        try:
            if self.proc is not None:
                if self.proc.poll() is None:
                    self.proc.kill()
                if self.proc.stdin:
                    with suppress(BrokenPipeError):
                        self.proc.stdin.close()
                self.proc.wait()
        finally:
            self.temp.cleanup()

    def close(self) -> None:
        if self.closed:
            return
        try:
            if not self.count:
                raise ValueError("no frames to write")
            if self.gif:
                self._save_gif()
            else:
                assert self.proc is not None and self.proc.stdin is not None
                with suppress(BrokenPipeError):
                    self.proc.stdin.close()
                if self.proc.wait() != 0:
                    raise self._failure()
            if not self.staged.is_file() or not self.staged.stat().st_size:
                raise RuntimeError("encoder produced no output")
            self.staged.replace(_target(self.path, VIDEO_EXTS))
        finally:
            self.abort()

    def __enter__(self) -> ClipWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.abort()
        else:
            self.close()


def write_clip(frames: Iterable[np.ndarray], path: str | Path, fps: float) -> int:
    # The first frame can be expensive or come from a one-shot producer.
    target = _clip_target(path, fps)
    if target.suffix.lower() == ".mp4":
        ffmpeg_exe()
    it = iter(frames)
    try:
        first = _rgb(next(it))
    except StopIteration as exc:
        raise ValueError("no frames to write") from exc
    h, w = first.shape[:2]
    with ClipWriter(target, w, h, fps) as cw:
        cw.write(first)
        for f in it:
            cw.write(f)
        return cw.count

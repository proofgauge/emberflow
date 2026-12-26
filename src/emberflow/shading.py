"""Planck-derived blackbody colour ramp, bloom and frame compositing."""

from __future__ import annotations

import numpy as np
from PIL import Image


def _cie_xyz(lam_nm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytic multi-lobe fit to the CIE 1931 colour matching functions (Wyman et al. 2013)."""
    def g(x, a, mu, s1, s2):
        s = np.where(x < mu, s1, s2)
        return a * np.exp(-0.5 * ((x - mu) / s) ** 2)

    x = g(lam_nm, 0.362, 442.0, 16.0, 26.7) + g(lam_nm, 1.056, 599.8, 37.9, 31.0) + g(lam_nm, -0.065, 501.1, 20.4, 26.2)
    y = g(lam_nm, 0.821, 568.8, 46.9, 40.5) + g(lam_nm, 0.286, 530.9, 16.3, 31.1)
    z = g(lam_nm, 1.217, 437.0, 11.8, 36.0) + g(lam_nm, 0.681, 459.0, 26.0, 13.8)
    return x, y, z


_XYZ_TO_RGB = np.array([[3.2406, -1.5372, -0.4986],
                        [-0.9689, 1.8758, 0.0415],
                        [0.0557, -0.2040, 1.0570]], dtype=np.float64)


# All temperatures share the same equally spaced wavelength grid. Fold
# trapezoidal endpoint weights into the matching curves once. This works
# on NumPy 1.26 as well as 2.x and bounds the working set for large ramps.
_LAM_NM = np.linspace(380.0, 780.0, 161)
_LAM_M = _LAM_NM * 1e-9
_MATCH = np.stack(_cie_xyz(_LAM_NM), axis=1) * (_LAM_NM[1] - _LAM_NM[0])
_MATCH[[0, -1]] *= 0.5
_MATCH.flags.writeable = False
_RAMP_BLOCK = 128


def _chromaticities(temperatures: np.ndarray) -> np.ndarray:
    temps = np.asarray(temperatures, dtype=np.float64)
    if not np.isfinite(temps).all() or np.any(temps <= 0):
        raise ValueError("Colour temperature must be finite and positive")
    result = np.empty((len(temps), 3), dtype=np.float32)
    for start in range(0, len(temps), _RAMP_BLOCK):
        block = temps[start:start + _RAMP_BLOCK, None]
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            spectrum = 3.741771e-16 / (_LAM_M ** 5 * np.expm1(1.4388e-2 / (_LAM_M * block)))
            rgb = np.maximum((spectrum @ _MATCH) @ _XYZ_TO_RGB.T, 0.0)
        peak = rgb.max(axis=1, keepdims=True)
        if not np.isfinite(peak).all() or np.any(peak == 0):
            raise ValueError("Colour temperature outside the representable range")
        result[start:start + len(block)] = rgb / peak
    return result


def blackbody_rgb(kelvin: float) -> np.ndarray:
    """Linear-sRGB chromaticity of a Planck radiator, normalised to max channel = 1."""
    return _chromaticities(np.array([kelvin]))[0]


def build_fire_lut(n: int = 1024, tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
                   hot_k: float = 2600.0, blue_base: float = 0.0) -> np.ndarray:
    """Map normalised emission coordinate s in [0, 1] to linear RGB.

    The chromaticity follows the Planck locus from deep ember red (~950 K) through
    amber and golden yellow to a white-hot core; radiance follows a soft
    Stefan-Boltzmann-like power curve so the faint edges stay deep red.
    """
    if n < 1:
        raise ValueError("The colour ramp needs at least one entry")
    if not np.isfinite(hot_k) or hot_k <= 0:
        raise ValueError("Colour temperature must be finite and positive")
    s = np.linspace(0.0, 1.0, n, dtype=np.float32)
    kelvin = 950.0 + (hot_k - 950.0) * np.clip(s, 0, 1) ** 0.85 + 3800.0 * np.clip((s - 0.82) / 0.18, 0, 1) ** 1.5
    chroma = _chromaticities(kelvin)
    rad = np.clip(s, 0, 1) ** 1.55 * 1.0 + 0.9 * np.clip((s - 0.75) / 0.25, 0, 1) ** 2.0
    lut = chroma * rad[:, None]
    lut *= np.asarray(tint, np.float32)[None, :]
    return lut.astype(np.float32)


def apply_lut(s: np.ndarray, lut: np.ndarray) -> np.ndarray:
    n = lut.shape[0]
    idx = np.clip(s, 0.0, 1.0) * (n - 1)
    i0 = idx.astype(np.int32)
    i1 = np.minimum(i0 + 1, n - 1)
    f = (idx - i0)[..., None]
    return lut[i0] * (1 - f) + lut[i1] * f


def _box1d(a: np.ndarray, r: int, axis: int) -> np.ndarray:
    if r < 1:
        return a
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis, dtype=np.float64)
    n = a.shape[axis]
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return ((hi - lo) / (2 * r + 1)).astype(np.float32)


def gaussian(img: np.ndarray, radius: float) -> np.ndarray:
    """Fast separable Gaussian approximation: three box blurs per axis (pure NumPy)."""
    if radius <= 0:
        return img
    r = max(1, int(round(radius * 0.6)))
    out = img.astype(np.float32)
    single = out.ndim == 2
    if single:
        out = out[..., None]
    for _ in range(3):
        out = _box1d(out, r, 0)
        out = _box1d(out, r, 1)
    return out[..., 0] if single else out


def bloom(hdr: np.ndarray, strength: float = 0.6, radius: float = 6.0, threshold: float = 0.35) -> np.ndarray:
    if strength <= 0:
        return hdr
    bright = np.maximum(hdr - threshold, 0.0)
    acc = np.zeros_like(hdr)
    for k, wgt in ((1.0, 0.5), (2.6, 0.32), (6.5, 0.18)):
        acc += wgt * gaussian(bright, radius * k)
    return hdr + strength * acc


def tonemap(hdr: np.ndarray) -> np.ndarray:
    """Filmic curve that keeps the core white-hot without clipping colour to flat blocks."""
    x = np.maximum(hdr, 0.0)
    y = 1.0 - np.exp(-x * 1.15)
    y = y / (1.0 + 0.12 * y)
    return y


def to_srgb8(lin: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    x = np.clip(lin, 0.0, 1.0)
    s = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    v = s * 255.0
    if rng is not None:  # triangular dither kills gradient banding in dark smoke
        # monochrome triangular dither: removes banding without coloured speckles
        dth = (rng.random(v.shape[:2], dtype=np.float32) - rng.random(v.shape[:2], dtype=np.float32)) * 0.8
        v = v + dth[..., None]
    return np.clip(np.rint(v), 0, 255).astype(np.uint8)


def resize_field(f: np.ndarray, w: int, h: int) -> np.ndarray:
    im = Image.fromarray(f.astype(np.float32), mode="F").resize((w, h), Image.Resampling.BICUBIC)
    return np.asarray(im, dtype=np.float32)

"""Seeded value noise, fractal sums and divergence-free curl noise."""

from __future__ import annotations

import numpy as np


def _hash(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    # The texture lattice wraps at 32 bits. Reduce its seed contribution
    # before NumPy arithmetic so a large scene seed cannot overflow int64.
    offset = (int(seed) & 0xFFFFFFFF) * 1442695041
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + offset) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float32) / float(0xFFFFFF)


def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def value_noise(x: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """Smooth value noise in [-1, 1] sampled at arbitrary float coordinates."""
    x0 = np.floor(x)
    y0 = np.floor(y)
    fx = _fade(x - x0)
    fy = _fade(y - y0)
    ix = x0.astype(np.int64)
    iy = y0.astype(np.int64)
    if ix.ndim == iy.ndim == 2 and ix.shape[0] == iy.shape[1] == 1 and ix.size and iy.size:
        # On dense Cartesian grids, evaluate each lattice corner only once.
        # Include the far neighbour. Avoid allocating a huge lattice for
        # widely spaced coordinates, which take the ordinary path below.
        x_min, y_min = int(ix.min()), int(iy.min())
        w = int(ix.max()) - x_min + 2
        h = int(iy.max()) - y_min + 2
        if w <= ix.size and h <= iy.size:
            cols = np.arange(w, dtype=np.int64) + x_min
            rows = np.arange(h, dtype=np.int64) + y_min
            lattice = _hash(cols, rows[:, None], seed)
            i, j = ix[0] - x_min, iy[:, 0] - y_min
            left = lattice.take(i, axis=1)
            right = lattice.take(i + 1, axis=1)
            lines = left + (right - left) * fx
            top, bot = lines[j], lines[j + 1]
            return (top + (bot - top) * fy) * 2.0 - 1.0
    a = _hash(ix, iy, seed)
    b = _hash(ix + 1, iy, seed)
    c = _hash(ix, iy + 1, seed)
    d = _hash(ix + 1, iy + 1, seed)
    top = a + (b - a) * fx
    bot = c + (d - c) * fx
    return (top + (bot - top) * fy) * 2.0 - 1.0


def fbm(x: np.ndarray, y: np.ndarray, seed: int = 0, octaves: int = 4, lacunarity: float = 2.03,
        gain: float = 0.5) -> np.ndarray:
    total = np.zeros(np.broadcast(x, y).shape, dtype=np.float32)
    # Keep separable coordinates as row and column vectors across octaves.
    # Arbitrary warped fields must still sample every position individually.
    if (
        isinstance(x, np.ndarray) and isinstance(y, np.ndarray)
        and x.ndim == y.ndim == 2 and x.shape == y.shape
        and np.all(x == x[:1]) and np.all(y == y[:, :1])
    ):
        x, y = x[:1], y[:, :1]
    amp, norm, freq = 1.0, 0.0, 1.0
    for o in range(octaves):
        total += amp * value_noise(x * freq, y * freq, seed + 131 * o)
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / norm


def curl_noise(x: np.ndarray, y: np.ndarray, seed: int = 0, octaves: int = 3, eps: float = 0.35
               ) -> tuple[np.ndarray, np.ndarray]:
    """Curl of an fbm potential: (dP/dy, -dP/dx). Divergence-free by construction."""
    dpdy = (fbm(x, y + eps, seed, octaves) - fbm(x, y - eps, seed, octaves)) / (2 * eps)
    dpdx = (fbm(x + eps, y, seed, octaves) - fbm(x - eps, y, seed, octaves)) / (2 * eps)
    return dpdy, -dpdx

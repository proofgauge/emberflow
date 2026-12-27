"""Byte-level regression checks against point sampling and the basic stencil."""

import numpy as np
import pytest

from emberflow import FluidSim, SimParams
from emberflow.fluid import _sample, _sample_fields
from emberflow.noise import curl_noise, fbm, value_noise


def _same(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["dense", "sparse", "warped", "wide"])
def test_grid_noise_matches_point_sampling(dtype, kind):
    x, y = np.meshgrid(
        np.linspace(-1.25, 2, 37, dtype=dtype),
        np.linspace(2.25, -2, 41, dtype=dtype),
    )
    if kind == "sparse":
        x, y = x[:1], y[:, :1]
    elif kind == "warped":
        x[-1, -1] += 0.375
    elif kind == "wide":
        x[:, -1] = 100_000
        y[-1, :] = -100_000

    # A flat list of independent points bypasses the Cartesian grid shortcut.
    xx, yy = np.broadcast_arrays(x, y)
    seed = 2**43 + 19
    for func in (value_noise, fbm, curl_noise):
        actual = np.asarray(func(x, y, seed))
        points = np.asarray(func(xx.ravel(), yy.ravel(), seed))
        _same(actual, points.reshape(*points.shape[:-1], *xx.shape))


def _bilinear(field, x, y):
    h, w = field.shape
    x = np.clip(x, 0.0, w - 1.001)
    y = np.clip(y, 0.0, h - 1.001)
    i, j = x.astype(np.int32), y.astype(np.int32)
    fx, fy = (x - i).astype(np.float32), (y - j).astype(np.float32)
    top = field[j, i] * (1 - fx) + field[j, i + 1] * fx
    bottom = field[j + 1, i] * (1 - fx) + field[j + 1, i + 1] * fx
    return top * (1 - fy) + bottom * fy


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_shared_sampling_matches_independent_fields(dtype):
    rng = np.random.default_rng(4)
    f = rng.standard_normal((17, 23)).astype(np.float32)
    fields = (f, f[:, ::-1], np.asfortranarray(f * -3))
    x = np.array([[-0.25, 0.0, 2.875, 14, 23]], dtype=dtype)
    y = np.array([[-1, 0.75, 11.3, 17]], dtype=dtype).T
    for actual, field in zip(_sample_fields(fields, x, y), fields, strict=True):
        expected = _bilinear(field, x, y)
        _same(actual, expected)
        _same(_sample(field, x, y), expected)


@pytest.mark.parametrize("iterations", [0, 1, 2, 9, 28])
def test_pressure_matches_replicated_edges(iterations):
    sim = FluidSim(17, 23, SimParams(jacobi=iterations))
    rng = np.random.default_rng(42)
    sim.u[:] = rng.standard_normal(sim.u.shape)
    sim.v[:] = rng.standard_normal(sim.v.shape)
    u, v = sim.u.copy(), sim.v.copy()
    div = np.zeros_like(u)
    div[:, 1:-1] += (u[:, 2:] - u[:, :-2]) * 0.5
    div[1:-1] += (v[2:] - v[:-2]) * 0.5
    pressure = np.zeros_like(u)
    for _ in range(iterations):
        p = np.pad(pressure, 1, mode="edge")
        neighbours = p[1:-1, :-2] + p[1:-1, 2:] + p[:-2, 1:-1] + p[2:, 1:-1]
        pressure = (neighbours - div) * 0.25
        pressure[0] = 0
    u[:, 1:-1] -= (pressure[:, 2:] - pressure[:, :-2]) * 0.5
    v[1:-1] -= (pressure[2:] - pressure[:-2]) * 0.5
    sim._project()
    _same(sim.u, u)
    _same(sim.v, v)

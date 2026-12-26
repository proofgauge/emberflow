"""Compare the batched blackbody shader with a scalar interval integral."""

import math

import numpy as np
import pytest

from emberflow import shading


def _reference(k):
    wavelength = np.linspace(380.0, 780.0, 161)
    values = []
    for channel in shading._cie_xyz(wavelength):
        samples = []
        for nm, response in zip(wavelength, channel, strict=True):
            m = nm * 1e-9
            samples.append(response / (m**5 * math.expm1(1.4388e-2 / (m * k))))
        values.append(math.fsum((a + b) * 1.25 for a, b in zip(samples[:-1], samples[1:], strict=True)))
    rgb = np.maximum(shading._XYZ_TO_RGB @ values, 0)
    return rgb / rgb.max()


def test_interval_integral_across_block_boundary(monkeypatch):
    # Exercise the declared NumPy 1.26 interface even on a newer runner.
    monkeypatch.delattr(np, "trapezoid", raising=False)
    k = np.linspace(950.0, 9000.0, 2 * shading._RAMP_BLOCK + 1)
    colors = shading._chromaticities(k)
    assert colors.shape == (len(k), 3)
    assert colors.dtype == np.float32
    for i in (0, 1, 127, 128, 129, -1):
        np.testing.assert_allclose(colors[i], _reference(k[i]), rtol=2e-6, atol=1e-7)
        np.testing.assert_array_equal(colors[i], shading.blackbody_rgb(k[i]))
    lut = shading.build_fire_lut(n=len(k))
    assert np.isfinite(lut).all()
    np.testing.assert_array_equal(lut[0], np.zeros(3))


@pytest.mark.parametrize("temp", [0.0, -1.0, float("inf"), float("nan")])
def test_reject_invalid_temperatures(temp):
    with pytest.raises(ValueError, match="temperature"):
        shading.blackbody_rgb(temp)
    with pytest.raises(ValueError, match="temperature"):
        shading.build_fire_lut(hot_k=temp)


def test_empty_or_unrepresentable_ramps():
    with pytest.raises(ValueError, match="entry"):
        shading.build_fire_lut(n=0)
    with pytest.raises(ValueError, match="representable"):
        shading.blackbody_rgb(1e-10)

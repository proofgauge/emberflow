"""2D buoyant fluid solver: semi-Lagrangian advection, pressure projection,
buoyancy, vorticity confinement, curl-noise turbulence, cooling and dissipation."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from emberflow.noise import curl_noise, fbm


@dataclass
class SimParams:
    """Physical knobs of the solver. Lengths are in grid cells, time in frames."""

    buoyancy: float = 0.55          # upward acceleration per unit temperature
    smoke_weight: float = 0.02     # downward pull of heavy smoke
    vorticity: float = 1.6         # vorticity confinement strength
    turbulence: float = 0.35       # curl-noise forcing amplitude
    turb_scale: float = 0.055      # curl-noise spatial frequency (1/cells)
    turb_speed: float = 0.035      # curl-noise evolution speed
    wind: float = 0.0              # mean horizontal wind (cells/frame, + = right)
    gust: float = 0.0              # gust amplitude
    cooling: float = 0.012         # temperature decay per frame
    smoke_decay: float = 0.006     # smoke decay per frame
    fuel_burn: float = 0.16        # fraction of fuel converted per frame
    soot: float = 0.55             # smoke produced per unit fuel burned
    temp_gain: float = 1.0         # heat produced per unit fuel burned
    diffusion: float = 0.06        # mild scalar smoothing (0..0.25)
    jacobi: int = 28               # pressure iterations
    substeps: int = 1
    source_x: float = 0.5          # source centre, fraction of width
    source_y: float = 0.86         # source centre, fraction of height (0 = top)
    source_w: float = 0.16         # source half width, fraction of width
    source_h: float = 0.025        # source half height, fraction of height
    source_rate: float = 1.0       # fuel injected per frame
    source_shape: str = "ellipse"  # ellipse | wick | bed | torch | stick
    source_flicker: float = 0.18   # source intensity modulation
    source_vel: float = 0.6        # upward velocity injected at the source
    pulse: float = 0.0             # bellows pulse depth (0 = steady)
    pulse_rate: float = 0.9        # bellows pulses per second
    open_sides: bool = False
    draft: float = 0.0             # gentle side-to-side draft amplitude
    max_speed: float = 2.2         # velocity clamp in cells/frame at 256-row grids
    checker_damp: float = 0.6      # damping of grid-scale velocity noise per step (0..1)
    turb_onset: float = 0.0        # height above the source (fraction of grid) where turbulence starts
    turb_ramp: float = 0.2         # vertical distance over which turbulence ramps to full strength
    extra: dict = field(default_factory=dict)

    def scaled(self, **kw) -> SimParams:
        return replace(self, **kw)


def _sample(f: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return _sample_fields((f,), x, y)[0]


def _sample_fields(fields: tuple[np.ndarray, ...], x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, ...]:
    """Share departure points and bilinear weights for fields on the same grid."""
    h, w = fields[0].shape
    x = np.clip(x, 0.0, w - 1.001)
    y = np.clip(y, 0.0, h - 1.001)
    x0 = x.astype(np.intp)
    y0 = y.astype(np.intp)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    # Gather adjacent corners by linear index, in the same interpolation order.
    left = y0 * w + x0
    right = left + 1
    below_left, below_right = left + w, right + w
    wx, wy = 1 - fx, 1 - fy
    result = []
    for f in fields:
        flat = f.ravel()
        a = flat[left] * wx + flat[right] * fx
        b = flat[below_left] * wx + flat[below_right] * fx
        result.append(a * wy + b * fy)
    return tuple(result)


def _checker(f: np.ndarray) -> np.ndarray:
    """Component of f in the (+,-;-,+) checkerboard mode (zero for smooth fields)."""
    c = f - 0.25 * (np.roll(f, 1, 0) + np.roll(f, -1, 0) + np.roll(f, 1, 1) + np.roll(f, -1, 1))
    return c.astype(np.float32)


def _blur3(f: np.ndarray) -> np.ndarray:
    p = np.pad(f, 1, mode="edge")
    return (p[1:-1, 1:-1] * 4 + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 8.0


class FluidSim:
    """Stam-style stable fluid on a collocated grid (row 0 = top)."""

    def __init__(self, width: int, height: int, params: SimParams, seed: int = 0, fps: float = 30.0):
        self.w = int(width)
        self.h = int(height)
        self.p = params
        self.seed = int(seed)
        self.fps = float(fps)
        self.rng = np.random.default_rng(self.seed)
        h, w = self.h, self.w
        self.u = np.zeros((h, w), np.float32)
        self.v = np.zeros((h, w), np.float32)
        self.temp = np.zeros((h, w), np.float32)
        self.smoke = np.zeros((h, w), np.float32)
        self.fuel = np.zeros((h, w), np.float32)
        self.frame = 0
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        self.yy, self.xx = yy, xx
        self.src_mask = self._build_source()
        rise = (params.source_y * h - yy) / h  # height above the source, fraction of grid
        self.turb_w = np.clip((rise - params.turb_onset) / max(params.turb_ramp, 1e-3), 0.0, 1.0) ** 1.5
        self.turb_w = (self.turb_w * self.turb_w * (3 - 2 * self.turb_w)).astype(np.float32)
        self.obstacle = np.zeros((h, w), bool)

    # ------------------------------------------------------------------ source
    def _build_source(self) -> np.ndarray:
        p = self.p
        cx = p.source_x * self.w
        cy = p.source_y * self.h
        rx = max(p.source_w * self.w, 1.0)
        ry = max(p.source_h * self.h, 1.0)
        dx = (self.xx - cx) / rx
        dy = (self.yy - cy) / ry
        shape = p.source_shape
        if shape == "wick":
            m = np.exp(-(dx * dx) * 1.6 - (dy * dy) * 0.9)
            m = np.where(m > 0.05, m, 0.0)
        elif shape == "bed":
            m = np.exp(-(np.abs(dx) ** 3.2) - (dy * dy) * 1.2)
            tex = 0.65 + 0.35 * fbm(self.xx * 0.09, self.yy * 0.09, self.seed + 7, 3)
            m = m * tex
        elif shape == "torch":
            m = np.exp(-(dx * dx) * 1.1 - (dy * dy) * 0.8)
        elif shape == "stick":
            m = np.exp(-(dx * dx) * 3.0 - (dy * dy) * 1.5)
        else:
            m = np.exp(-(dx * dx) - (dy * dy))
        m = m.astype(np.float32)
        mx = float(m.max()) or 1.0
        return m / mx

    def source_intensity(self) -> float:
        p = self.p
        t = self.frame / self.fps
        n = float(fbm(np.array([t * 2.3]), np.array([0.37]), self.seed + 3, 3)[0])
        n2 = float(fbm(np.array([t * 6.1]), np.array([1.9]), self.seed + 5, 2)[0])
        val = 1.0 + p.source_flicker * (0.7 * n + 0.3 * n2) * 1.8
        if p.pulse > 0:
            ph = (t * p.pulse_rate) % 1.0
            beat = np.exp(-((ph - 0.18) / 0.16) ** 2) if ph < 0.6 else 0.0
            val *= 1.0 - p.pulse + p.pulse * (0.45 + 1.25 * float(beat))
        return max(val, 0.05)

    # ---------------------------------------------------------------- physics
    def _boundaries(self) -> None:
        self.v[-1, :] = np.minimum(self.v[-1, :], 0.0)
        self.v[0, :] = np.minimum(self.v[0, :], 0.0)
        if not self.p.open_sides:
            self.u[:, 0] = np.maximum(self.u[:, 0], 0.0)
            self.u[:, -1] = np.minimum(self.u[:, -1], 0.0)

    def _project(self) -> None:
        u, v = self.u, self.v
        div = np.zeros_like(u)
        div[:, 1:-1] += 0.5 * (u[:, 2:] - u[:, :-2])
        div[1:-1, :] += 0.5 * (v[2:, :] - v[:-2, :])
        pr = np.zeros_like(u)
        # Keep one snapshot with replicated edges for every Jacobi pass.
        # Corners are never read by the five-point stencil.
        pp = np.empty((pr.shape[0] + 2, pr.shape[1] + 2), dtype=pr.dtype)
        for _ in range(self.p.jacobi):
            pp[1:-1, 1:-1] = pr
            pp[1:-1, 0], pp[1:-1, -1] = pr[:, 0], pr[:, -1]
            pp[0, 1:-1], pp[-1, 1:-1] = pr[0], pr[-1]
            np.add(pp[1:-1, :-2], pp[1:-1, 2:], out=pr)
            pr += pp[:-2, 1:-1]
            pr += pp[2:, 1:-1]
            pr -= div
            pr *= 0.25
            pr[0, :] = 0.0  # open top: fixed pressure
        u[:, 1:-1] -= 0.5 * (pr[:, 2:] - pr[:, :-2])
        v[1:-1, :] -= 0.5 * (pr[2:, :] - pr[:-2, :])

    def _vorticity_confinement(self, dt: float) -> None:
        if self.p.vorticity <= 0:
            return
        u, v = self.u, self.v
        # damp the grid-scale (checkerboard) mode of the collocated grid before measuring curl,
        # otherwise confinement feeds back on it and the velocity turns to salt-and-pepper noise
        uf = u - 0.5 * _checker(u)
        vf = v - 0.5 * _checker(v)
        curl = np.zeros_like(u)
        curl[1:-1, 1:-1] = 0.5 * (vf[1:-1, 2:] - vf[1:-1, :-2]) - 0.5 * (uf[2:, 1:-1] - uf[:-2, 1:-1])
        ac = np.abs(curl)
        gx = np.zeros_like(u)
        gy = np.zeros_like(u)
        gx[:, 1:-1] = 0.5 * (ac[:, 2:] - ac[:, :-2])
        gy[1:-1, :] = 0.5 * (ac[2:, :] - ac[:-2, :])
        norm = np.sqrt(gx * gx + gy * gy) + 1e-5
        nx, ny = gx / norm, gy / norm
        eps = self.p.vorticity * dt
        if self.p.turb_onset > 0:
            eps = eps * self.turb_w
        # force = eps * (N x curl): (ny * curl, -nx * curl)
        u += eps * ny * curl
        v -= eps * nx * curl

    def _forces(self, dt: float) -> None:
        p = self.p
        t = self.frame / self.fps
        scale = self.h / 256.0  # accelerations scale with grid size
        self.v -= p.buoyancy * self.temp * dt * scale
        self.v += p.smoke_weight * self.smoke * dt * scale
        if p.turbulence > 0:
            k = p.turb_scale * (256.0 / self.h)
            cx, cy = curl_noise(self.xx * k + t * p.turb_speed * 20.0 * 0.3, self.yy * k + t * p.turb_speed * 30.0,
                                self.seed + 11, 3)
            active = np.clip(self.temp * 1.2 + self.smoke * 0.9, 0.0, 1.5)
            if p.turb_onset > 0:
                active = active * self.turb_w
            self.u += p.turbulence * cx * active * dt * scale * 2.2
            self.v += p.turbulence * cy * active * dt * scale * 2.2
        if p.wind or p.gust or p.draft:
            g = float(fbm(np.array([t * 0.9]), np.array([2.2]), self.seed + 21, 3)[0])
            d = float(fbm(np.array([t * 0.45]), np.array([5.1]), self.seed + 23, 2)[0])
            target = p.wind * (1.0 + p.gust * g * 1.6) + p.draft * d * 1.5
            height_w = np.clip((self.h - self.yy) / self.h, 0.0, 1.0) ** 0.6
            # relax toward the target wind speed (never accumulate unbounded drift)
            self.u += (target * scale - self.u) * 0.05 * dt * (0.3 + 0.7 * height_w)

    def _clamp(self) -> None:
        lim = self.p.max_speed * self.h / 256.0
        sp = np.sqrt(self.u * self.u + self.v * self.v)
        k = np.where(sp > lim, lim / np.maximum(sp, 1e-6), 1.0).astype(np.float32)
        self.u *= k
        self.v *= k

    def _advect(self, *fields: np.ndarray, dt: float) -> tuple[np.ndarray, ...]:
        return _sample_fields(fields, self.xx - dt * self.u, self.yy - dt * self.v)

    def step(self) -> None:
        p = self.p
        for _ in range(max(1, p.substeps)):
            dt = 1.0 / max(1, p.substeps)
            inten = self.source_intensity()
            inj = self.src_mask * p.source_rate * inten * dt
            self.fuel += inj
            self.v -= self.src_mask * p.source_vel * inten * dt * (self.h / 256.0)

            burn = self.fuel * min(1.0, p.fuel_burn * dt * 1.0)
            self.fuel -= burn
            self.temp += burn * p.temp_gain
            self.smoke += burn * p.soot

            self._forces(dt)
            self._vorticity_confinement(dt)
            self._project()
            self._boundaries()
            self._clamp()
            if p.checker_damp > 0:
                self.u -= p.checker_damp * _checker(self.u)
                self.v -= p.checker_damp * _checker(self.v)

            # Both velocities use the old velocity. All scalars use the new one.
            self.u, self.v = self._advect(self.u, self.v, dt=dt)
            self.temp, self.smoke, self.fuel = self._advect(self.temp, self.smoke, self.fuel, dt=dt)
            self._project()
            self._boundaries()

            self.temp *= max(0.0, 1.0 - p.cooling * dt)
            self.smoke *= max(0.0, 1.0 - p.smoke_decay * dt)
            self.fuel *= max(0.0, 1.0 - 0.25 * dt)
            if p.diffusion > 0:
                a = min(p.diffusion, 0.25) * dt
                self.temp = self.temp * (1 - a) + _blur3(self.temp) * a
                self.smoke = self.smoke * (1 - a) + _blur3(self.smoke) * a
            # fade scalars near the very top so nothing pops at the boundary
            fade = np.clip(self.yy / (0.06 * self.h), 0.0, 1.0)
            self.temp *= 0.5 + 0.5 * fade
            self.smoke *= 0.6 + 0.4 * fade
        self.frame += 1

    def warmup(self, frames: int) -> None:
        for _ in range(frames):
            self.step()

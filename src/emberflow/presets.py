"""Preset definitions, scene props, ember sparks and the frame renderer."""

from __future__ import annotations

from dataclasses import dataclass, field

from emberflow.fluid import SimParams


@dataclass
class EmberParams:
    rate: float = 0.0            # sparks spawned per frame
    life: tuple[float, float] = (0.8, 2.2)
    speed: float = 1.0
    size: float = 1.0
    trail: int = 6
    spread: float = 1.0
    drift: float = 0.0
    glow: float = 1.0


@dataclass
class Preset:
    slug: str
    name: str
    tagline: str
    sim: SimParams
    scene: str
    emission: float = 1.0        # flame-field -> emission scale
    flame_fuel: float = 1.0      # weight of the fuel (combustion zone) in the flame field
    flame_temp: float = 0.35     # weight of hot gas in the flame field
    flame_gamma: float = 1.0     # contrast of the flame field
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    hot_k: float = 2700.0
    blue_base: float = 0.0
    smoke_color: tuple[float, float, float] = (0.42, 0.40, 0.38)
    smoke_opacity: float = 0.55
    smoke_gain: float = 1.0
    smoke_light: float = 0.6     # firelight scattered into smoke
    smoke_relief: float = 0.0    # directional gradient lighting of smoke folds
    bloom: float = 0.7
    bloom_radius: float = 5.0
    exposure: float = 1.0
    embers: EmberParams = field(default_factory=EmberParams)
    sim_h: int = 288
    warmup: int = 110
    bg_top: tuple[float, float, float] = (0.004, 0.004, 0.006)
    bg_bottom: tuple[float, float, float] = (0.010, 0.008, 0.008)


PRESETS: dict[str, Preset] = {}


def _add(p: Preset) -> None:
    PRESETS[p.slug] = p


_add(Preset(
    slug="candle-flame", name="Candle Flame", tagline="Laminar teardrop, blue base, gentle draft",
    sim=SimParams(buoyancy=0.28, vorticity=0.15, turbulence=0.02, cooling=0.04, smoke_decay=0.012,
                  fuel_burn=0.011, soot=0.05, source_shape="wick", source_x=0.5, source_y=0.655,
                  source_w=0.055, source_h=0.022, source_rate=1.0, source_flicker=0.10,
                  draft=0.035, diffusion=0.02, source_vel=1.0),
    scene="candle", emission=2.6, flame_temp=0.15, blue_base=0.5, hot_k=3000, smoke_opacity=0.18, smoke_gain=0.6,
    bloom=0.85, bloom_radius=6.0, embers=EmberParams(rate=0.0), warmup=120,
))

_add(Preset(
    slug="campfire-hearth", name="Campfire Hearth", tagline="Licking orange flames, curling smoke, golden embers",
    sim=SimParams(buoyancy=0.6, vorticity=2.8, turbulence=0.6, cooling=0.028, smoke_decay=0.006,
                  fuel_burn=0.03, soot=0.40, source_shape="bed", source_x=0.5, source_y=0.80, max_speed=4.5,
                  source_w=0.20, source_h=0.03, source_rate=1.1, source_flicker=0.22,
                  diffusion=0.04, source_vel=0.6),
    scene="campfire", emission=2.2, flame_fuel=0.9, flame_temp=0.8, flame_gamma=1.35, hot_k=2500,
    smoke_opacity=0.30, smoke_gain=0.9, smoke_light=0.6, bloom=0.75,
    embers=EmberParams(rate=1.6, life=(1.2, 3.0), speed=1.0, size=1.0, trail=7, spread=2.5),
))

_add(Preset(
    slug="torch-wind", name="Torch in Wind", tagline="Wall torch streaming sideways in gusts",
    sim=SimParams(buoyancy=0.9, vorticity=2.2, turbulence=0.45, cooling=0.028, smoke_decay=0.008,
                  fuel_burn=0.03, soot=0.30, source_shape="torch", source_x=0.62, source_y=0.70, max_speed=4.5,
                  source_w=0.07, source_h=0.035, source_rate=1.2, source_flicker=0.25,
                  wind=-2.6, gust=0.45, diffusion=0.04, source_vel=0.5, open_sides=True),
    scene="torch", emission=2.4, flame_fuel=0.7, flame_temp=1.0, flame_gamma=1.3, hot_k=2500,
    smoke_opacity=0.28, smoke_gain=0.9, bloom=0.75,
    embers=EmberParams(rate=1.2, life=(0.8, 2.0), speed=1.0, size=0.9, trail=8, spread=1.5, drift=-1.0),
))

_add(Preset(
    slug="forge-bellows", name="Forge Bellows", tagline="White-blue-gold blacksmith blast",
    sim=SimParams(buoyancy=0.7, vorticity=3.0, turbulence=0.6, cooling=0.032, smoke_decay=0.010,
                  fuel_burn=0.03, soot=0.22, source_shape="bed", source_x=0.5, source_y=0.78, max_speed=5.0,
                  source_w=0.17, source_h=0.035, source_rate=1.4, source_flicker=0.12,
                  pulse=0.55, pulse_rate=0.8, diffusion=0.03, source_vel=0.8),
    scene="forge", emission=3.0, flame_fuel=0.9, flame_temp=0.9, flame_gamma=1.2, hot_k=5200,
    tint=(0.95, 0.98, 1.08), smoke_opacity=0.22, smoke_gain=0.8, bloom=0.95,
    embers=EmberParams(rate=2.4, life=(0.6, 1.6), speed=1.4, size=0.9, trail=6, spread=2.0),
))

_add(Preset(
    slug="incense-plume", name="Incense Plume", tagline="Silver smoke, laminar thread to turbulent curls",
    sim=SimParams(buoyancy=0.16, vorticity=2.6, turbulence=0.30, cooling=0.004, smoke_decay=0.008,
                  fuel_burn=0.25, soot=1.0, source_shape="stick", source_x=0.5, source_y=0.90,
                  source_w=0.012, source_h=0.008, source_rate=0.9, source_flicker=0.08,
                  diffusion=0.0, source_vel=0.4, draft=0.13, turb_onset=0.25, turb_ramp=0.22),
    scene="incense", emission=0.0, flame_fuel=0.0, flame_temp=0.0,
    smoke_color=(0.72, 0.74, 0.80), smoke_opacity=0.92, smoke_gain=1.3, smoke_light=0.15, smoke_relief=0.9,
    bloom=0.25, exposure=1.1, sim_h=420,
))


_add(Preset(
    slug="wildfire-embers", name="Wildfire Embers", tagline="Night ember storm with glowing ash trails",
    sim=SimParams(buoyancy=0.50, vorticity=2.4, turbulence=0.70, cooling=0.024, smoke_decay=0.006,
                  fuel_burn=0.03, soot=0.5, source_shape="bed", source_x=0.5, source_y=0.97, max_speed=4.5,
                  source_w=0.55, source_h=0.03, source_rate=0.62, source_flicker=0.25,
                  wind=0.25, gust=0.6, diffusion=0.04, source_vel=0.5),
    scene="wildfire", emission=1.25, flame_fuel=0.7, flame_temp=0.8, flame_gamma=1.5, hot_k=2300,
    smoke_opacity=0.35, smoke_gain=0.7, smoke_light=0.6, bloom=0.8,
    embers=EmberParams(rate=7.0, life=(2.0, 4.5), speed=1.2, size=1.1, trail=10, spread=6.0, drift=0.5),
))


def list_presets() -> list[str]:
    return list(PRESETS)

"""emberflow: procedural fire, candle flame, campfire and smoke plume fluid simulator."""

from emberflow.fluid import FluidSim, SimParams
from emberflow.presets import PRESETS, EmberParams, Preset, list_presets
from emberflow.render import Renderer, render_clip, render_still, simulate_frames

__version__ = "1.0.0"
__all__ = [
    "PRESETS",
    "EmberParams",
    "FluidSim",
    "Preset",
    "Renderer",
    "SimParams",
    "list_presets",
    "render_clip",
    "render_still",
    "simulate_frames",
    "__version__",
]

<div align="center">

# emberflow

**Procedural fire, candle flame, campfire and smoke plume fluid simulator.**

A CPU-only 2D buoyant fluid solver (semi-Lagrangian advection, pressure projection, buoyancy, vorticity confinement and curl-noise turbulence) feeding a Planck blackbody fire shader with bloom, lit smoke and drifting ember sparks with motion trails. Six curated presets, PNG / GIF / MP4 export and a local dark-mode studio. NumPy + Pillow + FFmpeg.

![emberflow demo](docs/demo.gif)

</div>

## Proof sheet

![Six fire and smoke presets](docs/proof-sheet.png)

| Preset | Look |
|---|---|
| `candle-flame` | Laminar teardrop candle flame, faint blue base, gentle draft flicker |
| `campfire-hearth` | Licking orange campfire over crossed logs and river stones, curling smoke, golden embers |
| `torch-wind` | Medieval wall torch streaming sideways in gusty wind |
| `forge-bellows` | White-hot blacksmith forge blast over glowing coals, pulsing with the bellows |
| `incense-plume` | Silver incense smoke: a laminar thread that breaks into turbulent curls |
| `wildfire-embers` | Night ember storm with glowing ash trails and firelight at the bottom |

## Install

```bash
pip install git+https://github.com/proofgauge/emberflow
# FFmpeg is only needed for GIF and MP4 output
```

## Quickstart

```bash
# 3-second campfire clip
emberflow render -p campfire-hearth -o campfire.mp4 --duration 3

# Seamless looping GIF of the candle
emberflow render -p candle-flame -o candle.gif --loop --width 360 --height 540

# A single still frame
emberflow render -p wildfire-embers -o wildfire.png --frame 40

# Gustier torch, more embers
emberflow render -p torch-wind --wind -3.5 --embers 3 -o torch.mp4

# 3x2 proof sheet of all six presets
emberflow sheet -o proof-sheet.png

# Local dark-mode studio
emberflow studio
```

## CLI reference

```
emberflow render [-p PRESET] [-o OUTPUT] [options]
    --seed N              random seed (default 3)
    --duration S          clip length in seconds (default 3)
    --fps N               frames per second (default 30)
    --width W --height H  output resolution (default 540x810)
    --frame N             PNG only: frame after warm-up to save
    --buoyancy F          override buoyancy
    --turbulence F        override curl-noise turbulence
    --wind F              override horizontal wind (+ right, - left)
    --embers F            override ember spawn rate per frame
    --vorticity F         override vorticity confinement
    --bloom F             override bloom strength
    --exposure F          override exposure
    --loop                crossfade clip ends into a seamless loop
    --quality F           simulation resolution scale (0.5 = faster preview)
emberflow sheet [-o OUTPUT] [--panel-width PX] [--seed N]
emberflow studio [--host HOST] [--port PORT] [--no-browser]
emberflow presets
```

## Python API

```python
import numpy as np
from PIL import Image
from emberflow import list_presets, render_clip, simulate_frames

print(list_presets())

# One still frame (RGB uint8 array)
frame = list(simulate_frames("candle-flame", 540, 810, seed=3, frames=30))[-1]
Image.fromarray(frame).save("candle.png")

# A looping clip with overridden wind and embers
frames = render_clip(
    "torch-wind", 540, 810, seed=7, frames=90, fps=30,
    overrides={"wind": -3.2, "embers": 2.5}, loop=True,
)
```

`overrides` accepts `buoyancy`, `turbulence`, `wind`, `vorticity`, `cooling`, `embers`, `bloom`, `exposure` and `smoke_opacity`.

## Studio

`emberflow studio` serves a local dark-mode web UI at `http://127.0.0.1:8765/` (standard-library `http.server`, nothing leaves your machine). Pick one of the six presets, move the buoyancy, turbulence, wind and ember sliders, set a seed, and render a looping live preview. Export the result as PNG, GIF or MP4 at 360x540 up to 1080x1920.

## How it works

1. **Fuel injection.** Each preset injects fuel, heat and upward velocity from a shaped source (wick, log bed, torch head, incense tip).
2. **Forces.** Hot gas rises by buoyancy; curl noise and vorticity confinement add turbulent swirls. The incense preset keeps the lower plume laminar and lets turbulence start only above a set height.
3. **Projection.** A Jacobi pressure solve keeps the velocity divergence-free, and grid-scale checkerboard noise is damped so flames stay smooth.
4. **Advection and decay.** Velocity and the fuel, temperature and smoke fields are advected semi-Lagrangian; temperature cools and smoke dissipates.
5. **Shading.** Emission follows a Planck blackbody ramp from deep crimson through amber and gold to a white-hot core, with a blue reaction zone at the candle wick. Smoke is lit by scattered firelight and directional relief, then multi-scale bloom and a filmic tone curve finish the frame.
6. **Embers.** Sparks are carried by the flow, cool over their lifetime and leave fading motion trails.

## License

MIT

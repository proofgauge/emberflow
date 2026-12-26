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
# FFmpeg with libx264 is only needed for MP4 output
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
    --frame N             still image frame after warm-up, counting from 1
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
from emberflow import list_presets, render_clip, render_still

print(list_presets())

# One still frame (RGB uint8 array)
frame = render_still("candle-flame", 540, 810, seed=3, frame=30)
Image.fromarray(frame).save("candle.png")

# A looping clip with overridden wind and embers
frames = render_clip(
    "torch-wind", 540, 810, seed=7, frames=90, fps=30,
    overrides={"wind": -3.2, "embers": 2.5}, loop=True,
)
```

`overrides` accepts `buoyancy`, `turbulence`, `wind`, `vorticity`, `cooling`, `embers`, `bloom`, `exposure` and `smoke_opacity`.

## Checking exported media

The original writer cropped the final row and column of odd-sized images and rounded every GIF delay separately. The following synthetic check used to give 64×48 and 900 ms. It now gives 65×49 and 1,000 ms with the final green row intact.

```python
import numpy as np
from PIL import Image, ImageSequence
from emberflow.media import write_clip

def frames():
    for i in range(30):
        frame = np.zeros((49, 65, 3), np.uint8)
        frame[:, :, 0] = 7 * i
        frame[-1] = (0, 255, 0)
        yield frame

write_clip(frames(), "timing.gif", 30)
with Image.open("timing.gif") as gif:
    assert gif.size == (65, 49) and gif.n_frames == 30
    assert gif.convert("RGB").getpixel((64, 48)) == (0, 255, 0)
    assert sum(f.info["duration"] for f in ImageSequence.Iterator(gif)) == 1000
```

- Pass RGB uint8 arrays with a consistent height and width. A successful write replaces its destination. A cancelled producer, mismatched frame or failed encoder leaves the previous output intact.
- GIF export uses Pillow and a shared palette sampled across the clip. It uses temporary lossless frames beside the output to limit memory. Frame boundaries round to the nearest centisecond. Some viewers stretch short frame delays. For MP4, FFmpeg receives streamed RGB and pads odd dimensions on the right and bottom for YUV 4:2:0.
- A loop crossfades the end into the beginning. The sequence starts after the overlap, a cyclic shift from the original release. Only the overlap is buffered. Simulation updates are per frame, so changing fps can affect the appearance. These are procedural illustrations.
- Run `python -m pytest -q tests/test_export.py` for decoder and failure cases. Install ffprobe alongside FFmpeg to verify MP4 geometry and duration independently.

## Studio

`emberflow studio` serves a local dark-mode web UI at `http://127.0.0.1:8765/` (standard-library `http.server`, nothing leaves your machine). Pick one of the six presets, move the buoyancy, turbulence, wind and ember sliders, set a seed, and render a looping live preview. Export the result as PNG, GIF or MP4 at 360x540 up to 1080x1920.

### Choosing an exact still

Choose a **PNG source frame** in Studio (1–720, default 30). **Preview exact PNG**
renders that one-based frame after warm-up at export resolution. **Export PNG**
reuses the same bytes until a setting changes. **Draft loop** shows a
lower-resolution crossfaded animation at 24 fps. Its frame numbers differ
from those of the original simulation.

```sh
emberflow render -p candle-flame --width 65 --height 99 --frame 7 --quality 0.35 -o flame.png
python -m pytest -q tests/test_still_seek.py
```

For stills the fluid and sparks advance through every step, while expensive
drawing and shading run once. `simulate_frames(..., frames=12, start=8)`
returns source frames 9–12. The offset is zero-based in Python.
Loop crossfades use a temporary file when the raw RGB overlap exceeds
32 MiB. Leave space for that overlap plus any staged GIF frames.

## How it works

1. **Fuel injection.** Each preset injects fuel, heat and upward velocity from a shaped source (wick, log bed, torch head, incense tip).
2. **Forces.** Hot gas rises by buoyancy; curl noise and vorticity confinement add turbulent swirls. The incense preset keeps the lower plume laminar and lets turbulence start only above a set height.
3. **Projection.** A Jacobi pressure solve keeps the velocity divergence-free, and grid-scale checkerboard noise is damped so flames stay smooth.
4. **Advection and decay.** Velocity and the fuel, temperature and smoke fields are advected semi-Lagrangian; temperature cools and smoke dissipates.
5. **Shading.** Emission follows a Planck blackbody ramp from deep crimson through amber and gold to a white-hot core, with a blue reaction zone at the candle wick. Smoke is lit by scattered firelight and directional relief, then multi-scale bloom and a filmic tone curve finish the frame.
6. **Embers.** Sparks are carried by the flow, cool over their lifetime and leave fading motion trails.

## License

MIT

## Colour ramp compatibility

The blackbody shader supports NumPy 1.26 and 2.x. It integrates 161 wavelengths from 380 to 780 nm, with half weights at the endpoints. The shader processes up to 128 temperatures at once. Use positive, finite temperatures. Values outside the representable range raise an error. The output is a normalized display colour for visual effects.

### Check keyboard access and preview sizing

The check verifies form labels and confirms that the preview and controls fit at eight window widths, including 320 px.

Start Studio on the loopback interface. With Node.js, Playwright and its Chromium
browser installed for testing, run this command in another terminal from the
repository root, substituting the local URL printed by Studio.

```sh
node tests/check-studio.cjs http://127.0.0.1:8000/
```

Set `STUDIO_BROWSER` to `firefox` or `webkit` to run the same test with the
corresponding installed Playwright browser.

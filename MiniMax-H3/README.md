# RACE for MiniMax-H3

## Installation

From the repository root:

```bash
python -m venv .venv-h3
source .venv-h3/bin/activate
python -m pip install -r MiniMax-H3/requirements.txt
```

## Generate a video

Run from the repository root:

```bash
python MiniMax-H3/race_generate.py \
  --model MiniMaxAI/MiniMax-H3 \
  --prompt "A camera moves through a city square, with footsteps and distant traffic sounds." \
  --height 544 --width 960 --frames 124 --steps 50 \
  --race-threshold 0.3 --seed 42 \
  --output outputs/minimax_h3.mp4
```

The command saves one MP4 with the generated audio and prints full/reuse counts. The initial noise uses a CPU random generator, matching the H3 pipeline.

- Add `--offload` to move idle components to CPU through the official ComponentsManager. This is whole-component offload, not layer-wise or multi-GPU inference: the selected transformer and its activations must still fit on one GPU. Both resident and offloaded modes require substantial host memory to load the large checkpoint.
- Height and width must be positive multiples of 32. Video is generated at 24 FPS; frame requests cover 5 to 15 seconds and are rounded **up** to `17*n+5`. The default 124 is already aligned; the largest accepted aligned count is 345.
- H3's `--steps 50` specifies 50 sigma grid points including terminal zero, normally giving **49 model evaluations**, not 50. The adapter uses the actual scheduler grids.
- `--race-threshold 0` evaluates the original model at every step. Larger values generally allow more reuse. The default 0.3 is a starting point, not a quality or speed guarantee.

## Pipeline integration

```python
import sys
import torch
from diffusers import ModularPipeline

sys.path.insert(0, "MiniMax-H3")
from race_pipeline import enable_race, disable_race

pipe = ModularPipeline.from_pretrained("MiniMaxAI/MiniMax-H3", workflow="t2va")
pipe.load_components(dtype=torch.bfloat16)
cache = enable_race(pipe, threshold=0.3)
pipe.to("cuda")
result = pipe(
    prompt="A camera moves through a city square, with footsteps and traffic sounds.",
    height=544, width=960, num_frames=124, num_inference_steps=50,
    generator=torch.Generator("cpu").manual_seed(42),
    output=["videos", "audio", "sampling_rate"],
)
print(cache.summary())
disable_race(pipe)
```

The adapter patches only this pipeline instance and resets its state on every generation, including after an interrupted call. `disable_race` restores the original transformer and denoising loop. Select one workflow before loading components and enabling RACE.

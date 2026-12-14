# RACE for FLUX

## Installation

From the repository root:

```bash
python -m pip install -r FLUX/requirements.txt
```

## Generate an image

Run from the repository root:

```bash
python FLUX/race_generate.py \
  --model black-forest-labs/FLUX.1-dev \
  --prompt "A small wooden cabin beside a lake at sunrise" \
  --height 1024 --width 1024 --steps 50 --guidance 3.5 \
  --race-threshold 0.3 --seed 42 \
  --output outputs/flux.png
```

Add `--offload` to reduce GPU memory use. 

Higher `--race-threshold` values generally allow more reuse. A threshold of `0` refreshes every step. 

## Pipeline integration

```python
import torch
from diffusers import FluxPipeline
from FLUX.race_forward import enable_race

pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16)
enable_race(pipe, threshold=0.3, num_steps=50)
pipe.to("cuda")
image = pipe(
    "A red fox in a snowy forest", num_inference_steps=50, guidance_scale=3.5,
    generator=torch.Generator("cuda").manual_seed(42),
).images[0]
image.save("fox.png")
```

The adapter supports one image per call with deterministic `FlowMatchEulerDiscreteScheduler`. Keep `true_cfg_scale=1` (the pipeline default); `guidance_scale` remains supported. 

RACE automatically resets after a completed trajectory. Call `enable_race` again before changing the number of steps or resuming after an interrupted call. The correction is converted to a velocity adjustment for the Euler update.
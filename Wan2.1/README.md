# RACE for Wan2.1
## Installation

Install the dependencies and download a checkpoint following the [official Wan2.1 instructions](https://github.com/Wan-Video/Wan2.1). Keep the two repositories side by side:

```text
workspace/
├── RACE/
└── Wan2.1/             # Official Wan2.1 repository, containing wan/
```

From the RACE repository root, expose the official Python package:

```bash
export PYTHONPATH="$(realpath ../Wan2.1):${PYTHONPATH:-}"
```

## Text-to-video

```bash
python Wan2.1/race_generate.py \
  --task t2v-1.3B \
  --ckpt-dir /path/to/Wan2.1-T2V-1.3B \
  --size '832*480' --frames 65 --steps 50 \
  --solver unipc --shift 5 --guidance-scale 5 \
  --attention-backend auto \
  --prompt "Two cats wearing boxing gloves compete in a brightly lit ring." \
  --seed 42 --race-threshold 0.2 \
  --output outputs/wan_t2v.mp4
```

This example uses 50 denoising steps and 65 frames. For the 14B model, select `--task t2v-14B` and its checkpoint. Use `--size '1280*720'` for 720p. The 1.3B model supports 480p landscape or portrait output.

## Image-to-video

```bash
python Wan2.1/race_generate.py \
  --task i2v-14B \
  --ckpt-dir /path/to/Wan2.1-I2V-14B-480P \
  --image /path/to/input.jpg --size '832*480' \
  --prompt "The eagle spreads its wings and flies over the forest." \
  --frames 81 --steps 40 --shift 3 \
  --attention-backend auto \
  --seed 42 --race-threshold 0.2 \
  --output outputs/wan_i2v.mp4
```

Use the corresponding 720p I2V checkpoint with `--size '1280*720' --shift 5`. I2V preserves the input aspect ratio; `--size` controls maximum area. Input orientation is corrected from EXIF metadata and converted to RGB before the official first-frame conditioning procedure.

For text-to-image, use `--task t2i-14B`, the T2V-14B checkpoint, and `--output outputs/wan.png`. The frame count defaults to one.

## Integration details

- `--race-threshold`: cumulative spectral-change threshold. Larger values generally allow more reuse. `0` runs every transformer step without extrapolation or displacement correction. The default `0.2` is a starting point, not a fixed speedup guarantee.
- `--solver unipc` (default) or `--solver dpm++`: retain the official scheduler and its actual sigma sequence.
- `--attention-backend auto` (default): use PyTorch SDPA on Blackwell GPUs (CUDA capability 10+, including B200), and upstream FlashAttention elsewhere. Select `sdpa` or `flash` explicitly if needed; `flash` requires a compatible installation. SDPA covers the transformer's self/cross attention and the I2V CLIP image encoder, preserving their BF16/FP16 dtypes. This single-video backend supports global attention without padded sequences. Use the same backend when comparing outputs.
- `--offload-model` (default): move inactive model components to CPU between stages. Latents and RACE histories stay on the GPU during sampling. Use `--no-offload-model` when all components fit in GPU memory, or `--t5-cpu` to encode text on CPU.
- `--negative-prompt`: override the checkpoint's default negative prompt.
- `--frames`: use `4n+1` frames. `--seed` controls the initial noise.

Conditional and unconditional CFG calls maintain independent spectral gates and two-point state/output histories. Reuse extrapolates the complete model output. A refresh stores the raw model output and closes the preceding reuse interval with a sigma-weighted displacement. The two displacements are combined using the same CFG scale and applied **after** `scheduler.step`, keeping the multistep solver's velocity history free of displacement terms.

The forward is bound to the current model instance only and restored after generation. Each generation creates fresh cache state. This entry point supports one video on one GPU; distributed inference, batched videos, VACE, and first/last-frame conditioning are outside its scope.

For integration into an existing pipeline, wrap the RACE `generate(...)` call in `with attention_backend("wan", "sdpa")`, importing `attention_backend` from `race.attention`. Its attention bindings are process-wide while active and restored on exit; use one generation at a time in the process.

```bash
python Wan2.1/race_generate.py --help
```

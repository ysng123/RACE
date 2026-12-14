# RACE for HunyuanVideo

## Installation

Install [Tencent/HunyuanVideo](https://github.com/Tencent/HunyuanVideo) and download its checkpoints following the upstream instructions. Keep this repository intact; its shared `race` package is required.

Use the upstream Python environment with a CUDA-enabled PyTorch build that supports your GPU, and its VAE and video-export dependencies. The expected checkpoint layout is:

```text
/path/to/ckpts/
├── hunyuan-video-t2v-720p/
│   ├── transformers/mp_rank_00_model_states.pt
│   └── vae/
├── text_encoder/
└── text_encoder_2/
```

## Generate a video

Run from the RACE repository root:

```bash
python HunyuanVideo/race_generate.py \
  --model-base /path/to/ckpts \
  --prompt "A cat walks on the grass, realistic style." \
  --video-size 480 640 \
  --video-length 65 \
  --infer-steps 50 \
  --race-threshold 0.19 \
  --attention-backend auto \
  --seed 42 \
  --use-cpu-offload \
  --save-path ./race_results
```

Increase `--race-threshold` for more reuse; `--race-threshold 0` refreshes at every step. `--flow-shift` defaults to 7, and `--embedded-cfg-scale` defaults to 6. Frame count must be `4n+1`; other output sizes remain configurable. CPU offloading is optional and trades speed for device memory.

`--attention-backend auto` selects SDPA on Blackwell GPUs (CUDA capability 10+, including B200) and upstream FlashAttention elsewhere. Use `--attention-backend sdpa` to force SDPA, or `--attention-backend flash` with a compatible FlashAttention installation. SDPA preserves the separate attention sequences for valid image/text tokens and trailing text padding, and handles the text refiner's attention mask. Keep the same backend when comparing outputs; different kernels can produce different floating-point results.

```bash
python HunyuanVideo/race_generate.py --help
```

## Integration details

The entry point supports one prompt and one video on a single GPU, with the original guidance-distilled checkpoint and reverse Euler flow sampling. Sequence parallelism, external classifier-free guidance and alternate solvers are outside this entry point's scope.

`race_forward.py` patches only the supplied transformer instance. The active scheduler is read from the pipeline on each forward because `HunyuanVideoSampler.predict()` replaces it. The correction is computed from the actual sigma grid and added once through the Euler velocity; cached observations always contain raw model outputs. Reuse skips the transformer blocks and final output head.

For an existing sampler, import `enable_race` from `race_forward.py` and call `cache = enable_race(sampler.pipeline, num_steps=50, threshold=0.19)` before prediction. Call `cache.reset()` before each subsequent video and keep the sampling step count unchanged.

For SDPA in an existing sampler, wrap `sampler.predict(...)` in `with attention_backend("hunyuan", "sdpa")`, importing `attention_backend` from `race.attention`. The context changes the upstream attention function bindings for that generation and restores them on exit; use one generation at a time in the process.

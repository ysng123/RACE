"""Generate an image or video using RACE and the official Wan2.1 models."""

import argparse
import logging
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["t2v-1.3B", "t2v-14B", "i2v-14B", "t2i-14B"], default="t2v-1.3B")
    parser.add_argument("--ckpt-dir", type=Path, required=True, help="Local Wan2.1 checkpoint directory")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--image", type=Path, help="Input image for i2v-14B")
    parser.add_argument("--size", default="832*480", help="Width*height; for I2V this specifies the maximum area")
    parser.add_argument("--frames", type=int, help="4n+1; defaults to 81, or 1 for T2I")
    parser.add_argument("--steps", type=int, help="Defaults to 50 for T2V/T2I, 40 for I2V")
    parser.add_argument("--shift", type=float, help="Defaults to 3 for 480p I2V, otherwise 5")
    parser.add_argument("--solver", choices=["unipc", "dpm++"], default="unipc")
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--race-threshold", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attention-backend", choices=("auto", "sdpa", "flash"), default="auto",
                        help="auto uses PyTorch SDPA on Blackwell and upstream FlashAttention elsewhere")
    parser.add_argument("--t5-cpu", action="store_true", help="Encode text on CPU")
    parser.add_argument("--offload-model", action=argparse.BooleanOptionalAction, default=True,
                        help="Move inactive model components to CPU between generation stages")
    parser.add_argument("--output", type=Path, help="Output .mp4, or .png for T2I")
    args = parser.parse_args()
    args.steps = args.steps if args.steps is not None else (40 if args.task == "i2v-14B" else 50)
    args.frames = args.frames if args.frames is not None else (1 if args.task == "t2i-14B" else 81)
    args.shift = args.shift if args.shift is not None else (
        3.0 if args.task == "i2v-14B" and args.size in {"832*480", "480*832"} else 5.0
    )
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("Use a single GPU; distributed inference is not supported")
    if args.steps < 2 or args.frames < 1 or (args.frames - 1) % 4:
        parser.error("Use at least two steps and a frame count of 4n+1")
    if args.task == "t2i-14B" and args.frames != 1:
        parser.error("T2I requires --frames 1")
    if (args.task == "i2v-14B") != (args.image is not None):
        parser.error("--image is required for I2V and only supported for I2V")
    if args.shift <= 0 or not math.isfinite(args.shift):
        parser.error("--shift must be positive and finite")
    if args.race_threshold < 0 or not math.isfinite(args.race_threshold):
        parser.error("--race-threshold must be nonnegative and finite")
    if not math.isfinite(args.guidance_scale):
        parser.error("--guidance-scale must be finite")
    if not args.ckpt_dir.is_dir():
        parser.error("--ckpt-dir must be a local checkpoint directory")
    if args.image is not None and not args.image.is_file():
        parser.error("--image does not exist")
    args.output = args.output or Path("race.png" if args.task == "t2i-14B" else "race.mp4")
    expected_suffix = ".png" if args.task == "t2i-14B" else ".mp4"
    if args.output.suffix.lower() != expected_suffix:
        parser.error(f"--output must end in {expected_suffix}")
    return args


def main():
    args = parse_args()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Wan2.1 generation requires a CUDA GPU")
    from PIL import Image, ImageOps
    import wan
    from wan.configs import SIZE_CONFIGS, SUPPORTED_SIZES, WAN_CONFIGS
    from wan.utils.utils import cache_image, cache_video
    from race_pipeline import generate
    from race.attention import attention_backend

    if args.size not in SUPPORTED_SIZES[args.task]:
        raise ValueError(f"Unsupported size for {args.task}: choose {SUPPORTED_SIZES[args.task]}")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config = WAN_CONFIGS[args.task]
    pipeline_class = wan.WanI2V if args.task == "i2v-14B" else wan.WanT2V
    pipeline = pipeline_class(config=config, checkpoint_dir=str(args.ckpt_dir),
                              device_id=torch.cuda.current_device(), rank=0, t5_cpu=args.t5_cpu)
    image = None
    if args.image is not None:
        with Image.open(args.image) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    with attention_backend("wan", args.attention_backend) as backend:
        logging.info("Attention backend: %s", backend)
        video = generate(
            pipeline, args.prompt, size=SIZE_CONFIGS[args.size], frames=args.frames,
            steps=args.steps, shift=args.shift, solver=args.solver, guidance_scale=args.guidance_scale,
            threshold=args.race_threshold, seed=args.seed, negative_prompt=args.negative_prompt,
            image=image, offload=args.offload_model,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.task == "t2i-14B":
        cache_image(tensor=video.squeeze(1)[None], save_file=str(args.output), nrow=1,
                    normalize=True, value_range=(-1, 1))
    else:
        cache_video(tensor=video[None], save_file=str(args.output), fps=config.sample_fps,
                    nrow=1, normalize=True, value_range=(-1, 1))
    logging.info("Saved %s", args.output)


if __name__ == "__main__":
    main()

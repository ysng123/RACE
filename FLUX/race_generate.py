#!/usr/bin/env python3
"""Generate one image with FLUX and RACE."""

import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="black-forest-labs/FLUX.1-dev", help="Hugging Face model ID or local directory")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/image.png"))
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=3.5)
    parser.add_argument("--race-threshold", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offload", action="store_true", help="Offload idle pipeline components to CPU")
    args = parser.parse_args()
    if args.steps < 1 or min(args.height, args.width) < 16 or args.height % 16 or args.width % 16:
        parser.error("steps must be positive; height and width must be positive multiples of 16")
    if not math.isfinite(args.race_threshold) or args.race_threshold < 0:
        parser.error("--race-threshold must be finite and nonnegative")

    import torch
    from diffusers import FluxPipeline
    from race_forward import enable_race

    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")
    pipeline = FluxPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    enable_race(pipeline, threshold=args.race_threshold, num_steps=args.steps)
    if args.offload:
        pipeline.enable_model_cpu_offload()
    else:
        pipeline.to("cuda")
    image = pipeline(
        prompt=args.prompt, height=args.height, width=args.width,
        num_inference_steps=args.steps, guidance_scale=args.guidance,
        generator=torch.Generator("cuda").manual_seed(args.seed),
    ).images[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

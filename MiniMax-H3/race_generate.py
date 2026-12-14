#!/usr/bin/env python3
"""Generate one video with native stereo audio using MiniMax-H3 and RACE."""

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="MiniMaxAI/MiniMax-H3",
                        help="Hugging Face model ID or local Diffusers-format directory")
    parser.add_argument("--workflow", choices=("t2va", "fl2va", "ref2va"), default="t2va")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--last-image", type=Path)
    parser.add_argument("--references", type=Path, help="Ordered JSON list of image/video/audio reference files")
    parser.add_argument("--height", type=int, default=544)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--frames", "--num-frames", dest="num_frames", type=int, default=124)
    parser.add_argument("--steps", "--num-inference-steps", dest="num_inference_steps", type=int, default=50,
                        help="Sigma grid points including terminal zero; normally N-1 model evaluations")
    parser.add_argument("--race-threshold", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offload", "--cpu-offload", dest="cpu_offload", action="store_true",
                        help="Offload whole components via the official ComponentsManager")
    parser.add_argument("--output", type=Path, default=Path("outputs/minimax_h3.mp4"))
    args = parser.parse_args(argv)
    if not args.prompt.strip():
        parser.error("--prompt must not be empty")
    if args.num_inference_steps < 2:
        parser.error("--steps must be >= 2")
    if min(args.height, args.width) <= 0 or args.height % 32 or args.width % 32:
        parser.error("--height and --width must be positive multiples of 32")
    if not 120 <= args.num_frames <= 360:
        parser.error("--frames must request 5 to 15 seconds at 24 fps")
    aligned_frames = args.num_frames + (5 - args.num_frames) % 17
    if aligned_frames > 360:
        parser.error("The official 17*n+5 alignment exceeds 15 seconds; use <=345 frames")
    if not math.isfinite(args.race_threshold) or args.race_threshold < 0:
        parser.error("--race-threshold must be finite and nonnegative")
    if args.workflow != "fl2va" and (args.image or args.last_image):
        parser.error("--image and --last-image require --workflow fl2va")
    if args.workflow == "fl2va" and not (args.image or args.last_image):
        parser.error("fl2va requires --image and/or --last-image")
    if (args.workflow == "ref2va") != (args.references is not None):
        parser.error("--references is required exactly for --workflow ref2va")
    for path in (args.image, args.last_image, args.references):
        if path is not None and not path.is_file():
            parser.error(f"Input file does not exist: {path}")
    if args.output.suffix.lower() != ".mp4":
        parser.error("--output must end in .mp4")
    return args


def load_references(path):
    from diffusers.modular_pipelines.minimax_h3 import (
        MiniMaxH3AudioReference, MiniMaxH3ImageReference, MiniMaxH3VideoReference,
    )

    classes = {"image": MiniMaxH3ImageReference, "video": MiniMaxH3VideoReference,
               "audio": MiniMaxH3AudioReference}
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("References JSON must be a nonempty ordered list")
    result = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"type", "path"} or entry["type"] not in classes:
            raise ValueError("Each reference must have type=image/video/audio and path")
        media = Path(entry["path"])
        if not media.is_absolute():
            media = path.parent / media
        if not media.is_file():
            raise FileNotFoundError(media)
        result.append(classes[entry["type"]].from_file(str(media)))
    return result


def main():
    args = parse_args()
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("MiniMax-H3 generation requires a CUDA GPU")
    from diffusers import ComponentsManager, ModularPipeline
    from diffusers.utils import load_image
    from diffusers.utils.export_utils import encode_video
    from race_pipeline import enable_race

    condition = {}
    if args.image:
        condition["image"] = load_image(str(args.image))
    if args.last_image:
        condition["last_image"] = load_image(str(args.last_image))
    if args.references:
        condition["references"] = load_references(args.references)

    manager = ComponentsManager()
    pipe = ModularPipeline.from_pretrained(
        args.model, workflow=args.workflow, components_manager=manager
    )
    pipe.load_components(dtype=torch.bfloat16)
    cache = enable_race(pipe, threshold=args.race_threshold)
    if args.cpu_offload:
        manager.enable_auto_cpu_offload(device="cuda:0", memory_reserve_margin="12GB")
    else:
        pipe.to("cuda")
    with torch.inference_mode():
        result = pipe(
            prompt=args.prompt, height=args.height, width=args.width, num_frames=args.num_frames,
            num_inference_steps=args.num_inference_steps,
            generator=torch.Generator(device="cpu").manual_seed(args.seed),
            output=["videos", "audio", "sampling_rate"], **condition,
        )
    if cache.step != len(pipe.scheduler.timesteps):
        raise RuntimeError("The sampler did not complete the expected number of steps")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    encode_video(result["videos"][0], fps=24, output_path=str(args.output),
                 audio=result["audio"][0], audio_sample_rate=result["sampling_rate"])
    stats = cache.summary()
    print(f"Saved {args.output}")
    print(f"Full: {stats['full_steps']}; reuse: {stats['reuse_steps']}")


if __name__ == "__main__":
    main()

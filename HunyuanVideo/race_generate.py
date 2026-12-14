"""Generate a video with RACE and the original HunyuanVideo model."""

import argparse
from datetime import datetime
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--model-base", type=Path, default=Path("ckpts"))
    parser.add_argument("--dit-weight", type=Path, help="Override the transformer checkpoint.")
    parser.add_argument(
        "--video-size", type=int, nargs=2, default=(480, 640),
        metavar=("HEIGHT", "WIDTH"),
    )
    parser.add_argument("--video-length", type=int, default=65)
    parser.add_argument("--infer-steps", type=int, default=50)
    parser.add_argument("--flow-shift", type=float, default=7.0)
    parser.add_argument("--embedded-cfg-scale", type=float, default=6.0)
    parser.add_argument(
        "--race-threshold", type=float, default=0.19,
        help="Larger values allow more reuse.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attention-backend", choices=("auto", "sdpa", "flash"), default="auto",
                        help="auto uses PyTorch SDPA on Blackwell and upstream FlashAttention elsewhere")
    parser.add_argument("--use-cpu-offload", action="store_true")
    parser.add_argument("--save-path", type=Path, default=Path("race_results"))
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.error("--prompt must not be empty")
    if args.video_length < 1 or (args.video_length - 1) % 4:
        parser.error("--video-length must be 4n+1")
    if args.infer_steps < 2 or min(args.video_size) <= 0:
        parser.error("Use at least two inference steps and positive video dimensions")
    if not math.isfinite(args.race_threshold) or args.race_threshold < 0:
        parser.error("--race-threshold must be finite and nonnegative")
    if not math.isfinite(args.flow_shift) or args.flow_shift <= 0:
        parser.error("--flow-shift must be finite and positive")
    return args


def upstream_args(args):
    """Keep the model's loading defaults while exposing a small inference CLI."""
    from hyvideo.config import parse_args as parse_hunyuan_args

    weight = args.dit_weight or (
        args.model_base / "hunyuan-video-t2v-720p/transformers/mp_rank_00_model_states.pt"
    )
    argv = [
        "hunyuan-video", "--model-base", str(args.model_base),
        "--dit-weight", str(weight), "--model-resolution", "720p",
        "--video-size", *map(str, args.video_size),
        "--video-length", str(args.video_length),
        "--infer-steps", str(args.infer_steps), "--flow-shift", str(args.flow_shift),
        "--flow-reverse", "--flow-solver", "euler",
        "--cfg-scale", "1", "--embedded-cfg-scale", str(args.embedded_cfg_scale),
        "--seed", str(args.seed), "--prompt", args.prompt,
        "--save-path", str(args.save_path),
    ]
    if args.use_cpu_offload:
        argv.append("--use-cpu-offload")
    old_argv = sys.argv
    try:
        sys.argv = argv
        return parse_hunyuan_args()
    finally:
        sys.argv = old_argv


def main():
    args = parse_args()
    if not args.model_base.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {args.model_base}")

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("HunyuanVideo generation requires a CUDA GPU")
    from hyvideo.constants import TEXT_ENCODER_PATH, TOKENIZER_PATH, VAE_PATH
    from hyvideo.inference import HunyuanVideoSampler
    from hyvideo.utils.file_utils import save_videos_grid
    from race_forward import enable_race
    from race.attention import attention_backend

    # The upstream auxiliary loaders use these dictionaries, not --model-base.
    VAE_PATH["884-16c-hy"] = str(args.model_base / "hunyuan-video-t2v-720p/vae")
    TEXT_ENCODER_PATH["llm"] = str(args.model_base / "text_encoder")
    TEXT_ENCODER_PATH["clipL"] = str(args.model_base / "text_encoder_2")
    TOKENIZER_PATH.update(TEXT_ENCODER_PATH)

    config = upstream_args(args)
    sampler = HunyuanVideoSampler.from_pretrained(args.model_base, args=config)
    cache = enable_race(sampler.pipeline, args.infer_steps, args.race_threshold)
    with torch.inference_mode(), attention_backend("hunyuan", args.attention_backend) as backend:
        print(f"Attention backend: {backend}")
        outputs = sampler.predict(
            prompt=args.prompt,
            height=args.video_size[0], width=args.video_size[1],
            video_length=args.video_length, seed=args.seed,
            negative_prompt=config.neg_prompt, infer_steps=args.infer_steps,
            guidance_scale=1.0, num_videos_per_prompt=1, batch_size=1,
            flow_shift=args.flow_shift, embedded_guidance_scale=args.embedded_cfg_scale,
        )
    if cache.step != args.infer_steps:
        raise RuntimeError("The sampler did not complete the expected number of steps.")
    args.save_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = args.save_path / f"race_{timestamp}_seed{outputs['seeds'][0]}.mp4"
    save_videos_grid(outputs["samples"][0].unsqueeze(0), str(output_path), fps=24)
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()

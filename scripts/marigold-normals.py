#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "diffusers",
#   "transformers",
#   "accelerate",
#   "torch",
#   "pillow",
#   "numpy",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu"
# url = "https://download.pytorch.org/whl/cu135"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu" }]
# ///

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from diffusers import MarigoldNormalsPipeline
from PIL import Image

MODEL_ID = "prs-eth/marigold-normals-v1-1"
BG_NORMAL_U8 = np.array([128, 128, 255], dtype=np.uint8)


def default_output_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}_normals.png")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="marigold-normals.py",
        description="Infer a VLM-friendly surface normal map with Marigold.",
    )
    p.add_argument("input", type=Path, help="Input image path")
    p.add_argument(
        "output",
        type=Path,
        nargs="?",
        help="Output PNG path (default: <input_stem>_normals.png)",
    )
    p.add_argument("--max-side", type=int, default=768, help="Max image dimension (default: 768)")
    p.add_argument(
        "--processing-resolution",
        type=int,
        default=None,
        help="Marigold internal resolution (default: same as --max-side)",
    )
    p.add_argument("--steps", type=int, default=4, help="Inference steps (default: 4)")
    p.add_argument("--ensemble", type=int, default=1, help="Ensemble size (default: 1)")
    p.add_argument(
        "--bg-threshold",
        type=int,
        default=12,
        help="Max RGB threshold for near-black cutout masking (default: 12)",
    )
    p.add_argument(
        "--no-cpu-offload",
        action="store_true",
        help="Keep pipeline on GPU instead of sequential CPU offload",
    )
    p.add_argument(
        "--flip-x",
        action="store_true",
        help="Flip X normal component (left/right)",
    )
    p.add_argument(
        "--flip-y",
        action="store_true",
        help="Flip Y normal component (DirectX/OpenGL Y convention)",
    )
    p.add_argument(
        "--model",
        default=MODEL_ID,
        help=f"Hugging Face model ID (default: {MODEL_ID})",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise SystemExit(f"Input file not found: {args.input}")

    output_path = args.output or default_output_path(args.input)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    img = Image.open(args.input).convert("RGB")
    w, h = img.size
    scale = min(1.0, args.max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)

    rgb = np.asarray(img, dtype=np.uint8)
    fg_mask = rgb.max(axis=2) > args.bg_threshold

    has_cuda = torch.cuda.is_available()
    dtype = torch.float16 if has_cuda else torch.float32
    proc_res = args.processing_resolution or args.max_side

    pipe = MarigoldNormalsPipeline.from_pretrained(args.model, dtype=dtype)
    if has_cuda:
        if args.no_cpu_offload:
            pipe.to("cuda")
        else:
            pipe.enable_sequential_cpu_offload()
    else:
        pipe.to("cpu")

    with torch.inference_mode():
        out = pipe(
            img,
            num_inference_steps=args.steps,
            ensemble_size=args.ensemble,
            processing_resolution=proc_res,
        )

    pred = np.asarray(out.prediction, dtype=np.float32)
    if pred.ndim == 4:
        pred = pred[0]
    if pred.shape[0] == 3 and pred.shape[-1] != 3:
        pred = np.transpose(pred, (1, 2, 0))

    # Normalize to unit vectors in [-1, 1] if output looks like [0, 1].
    if pred.min() >= 0.0 and pred.max() <= 1.0:
        normals = pred * 2.0 - 1.0
    else:
        normals = pred

    if args.flip_x:
        normals[..., 0] *= -1.0
    if args.flip_y:
        normals[..., 1] *= -1.0

    norms = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals = normals / np.maximum(norms, 1e-6)

    normals_u8 = np.clip((normals * 0.5 + 0.5) * 255.0, 0.0, 255.0)
    normals_u8 = np.round(normals_u8).astype(np.uint8)

    if fg_mask.shape != normals_u8.shape[:2]:
        fg_mask = (
            np.asarray(
                Image.fromarray(fg_mask.astype(np.uint8) * 255, mode="L").resize(
                    (normals_u8.shape[1], normals_u8.shape[0]), Image.Resampling.NEAREST
                )
            )
            > 127
        )

    normals_u8[~fg_mask] = BG_NORMAL_U8
    Image.fromarray(normals_u8, mode="RGB").save(output_path)


if __name__ == "__main__":
    main()
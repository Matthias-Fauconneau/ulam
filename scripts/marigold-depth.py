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
# url = "https://download.pytorch.org/whl/cu132"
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
from diffusers import MarigoldDepthPipeline
from PIL import Image, ImageFilter

MODEL_ID = "prs-eth/marigold-depth-v1-1"


def default_output_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}_depth.png")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="marigold-depth.py",
        description="Infer a VLM-friendly foreground-normalized depth map with Marigold (white = near).",
    )
    p.add_argument("input", type=Path, help="Input image path")
    p.add_argument(
        "output",
        type=Path,
        nargs="?",
        help="Output PNG path (default: <input_stem>_depth.png)",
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
        help="Max RGB threshold for near-black cutout masking when no alpha (default: 12)",
    )
    p.add_argument(
        "--alpha-threshold",
        type=int,
        default=128,
        help="Alpha threshold for foreground normalization mask (default: 128)",
    )
    p.add_argument(
        "--no-cpu-offload",
        action="store_true",
        help="Keep pipeline on GPU instead of sequential CPU offload",
    )
    p.add_argument(
        "--invert",
        action="store_true",
        help="Flip near/far polarity to black = near, white = far",
    )
    p.add_argument(
        "--model",
        default=MODEL_ID,
        help=f"Hugging Face model ID (default: {MODEL_ID})",
    )
    return p.parse_args()


def composite_for_model(rgba: Image.Image) -> Image.Image:
    """Composite straight (unpremultiplied) RGBA onto neutral gray for inference."""
    arr = np.asarray(rgba, dtype=np.float32)
    rgb = arr[..., :3]
    a = arr[..., 3:4] / 255.0
    composited = rgb * a + 128.0 * (1.0 - a)
    return Image.fromarray(np.round(composited).clip(0, 255).astype(np.uint8), mode="RGB")


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise SystemExit(f"Input file not found: {args.input}")

    output_path = args.output or default_output_path(args.input)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    src = Image.open(args.input)
    has_alpha = "A" in src.getbands()
    if has_alpha:
        rgba = src.convert("RGBA")
        alpha_img = rgba.getchannel("A")
        img = composite_for_model(rgba)
    else:
        alpha_img = None
        img = src.convert("RGB")

    w, h = img.size
    scale = min(1.0, args.max_side / max(w, h))
    if scale < 1.0:
        target_size = (round(w * scale), round(h * scale))
        img = img.resize(target_size, Image.Resampling.LANCZOS)
        if alpha_img is not None:
            alpha_img = alpha_img.resize(target_size, Image.Resampling.BILINEAR)

    if alpha_img is not None:
        alpha_u8 = np.asarray(alpha_img, dtype=np.uint8)
        fg_mask = alpha_u8 >= 250
        alpha_weight = alpha_u8.astype(np.float32) / 255.0
    else:
        rgb = np.asarray(img, dtype=np.uint8)
        fg_mask = rgb.max(axis=2) > args.bg_threshold
        alpha_weight = fg_mask.astype(np.float32)

    has_cuda = torch.cuda.is_available()
    dtype = torch.float16 if has_cuda else torch.float32
    proc_res = args.processing_resolution or args.max_side

    pipe = MarigoldDepthPipeline.from_pretrained(args.model, dtype=dtype)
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

    raw = np.asarray(out.prediction, dtype=np.float32)
    pred = np.squeeze(raw)
    if pred.ndim != 2 or min(pred.shape) <= 1:
        raise RuntimeError(f"Degenerate depth output: raw={raw.shape}, squeezed={pred.shape}")

    if fg_mask.shape != pred.shape:
        alpha_resized = np.asarray(
            Image.fromarray(np.round(alpha_weight * 255.0).astype(np.uint8), mode="L").resize(
                (pred.shape[1], pred.shape[0]), Image.Resampling.NEAREST
            ),
            dtype=np.float32,
        )
        alpha_weight = alpha_resized / 255.0
        fg_mask = alpha_resized >= 250

    solid_mask = (alpha_weight > 0.9) if has_alpha else fg_mask
    norm_mask = solid_mask if solid_mask.any() else fg_mask
    vals = pred[norm_mask] if norm_mask.any() else pred.reshape(-1)

    lo, hi = np.percentile(vals, 0.5), np.percentile(vals, 99.5)
    norm = np.clip((pred - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    if not args.invert:
        norm = 1.0 - norm

    eroded_mask = (
        np.asarray(
            Image.fromarray(fg_mask.astype(np.uint8) * 255, mode="L").filter(
                ImageFilter.MinFilter(3)
            ),
            dtype=np.uint8,
        )
        > 0
    )
    mask_out = eroded_mask if eroded_mask.any() else fg_mask

    depth_u8 = np.zeros(pred.shape, dtype=np.uint8)
    if mask_out.any():
        depth_u8[mask_out] = np.round(norm[mask_out] * 254.0).astype(np.uint8) + 1

    Image.fromarray(depth_u8, mode="L").save(output_path)


if __name__ == "__main__":
    main()

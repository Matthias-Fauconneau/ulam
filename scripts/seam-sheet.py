#!/usr/bin/env python3
"""Render a clean 3-column qualitative seam comparison sheet per view.

Columns:
  1. Reference Marigold normals (with detected cyan plate seams)
  2. Rendered view-normals (aligned to reference canvas)
  3. Seam overlay (ref=cyan, render=red, match=white)

Usage:
  python3 scripts/seam-sheet.py examples/armor_front.png examples/armor_back.png examples/armor_right.png
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image


def dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Fast binary square dilation without scipy."""
    if radius <= 0:
        return mask
    h, w = mask.shape
    out = np.zeros_like(mask, dtype=bool)
    for dy in range(-radius, radius + 1):
        y0 = max(0, dy)
        y1 = min(h, h + dy)
        sy0 = max(0, -dy)
        sy1 = sy0 + (y1 - y0)
        for dx in range(-radius, radius + 1):
            x0 = max(0, dx)
            x1 = min(w, w + dx)
            sx0 = max(0, -dx)
            sx1 = sx0 + (x1 - x0)
            out[y0:y1, x0:x1] |= mask[sy0:sy1, sx0:sx1]
    return out


def seam_metrics(ref_seams: np.ndarray, ren_seams: np.ndarray, tol_px: int) -> dict[str, float]:
    """Compute tolerance-aware precision, recall, and F1 between boolean seam masks."""
    ref_count = int(ref_seams.sum())
    ren_count = int(ren_seams.sum())
    ref_dil = dilate_mask(ref_seams, tol_px)
    ren_dil = dilate_mask(ren_seams, tol_px)
    precision = float((ren_seams & ref_dil).sum()) / ren_count if ren_count > 0 else 0.0
    recall = float((ref_seams & ren_dil).sum()) / ref_count if ref_count > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ref_pixels": ref_count,
        "render_pixels": ren_count,
    }


def load_module(name: str, filename: str):
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("renders", nargs="+", help="Primary render PNGs (auto-paired with <stem>_ref.png).")
    parser.add_argument("-o", "--output-dir", default=None, help="Output directory (default: next to each render).")
    parser.add_argument("--seam-deg", type=float, default=14.0, help="Normal angular jump threshold in degrees.")
    parser.add_argument("--tol-px", type=int, default=3, help="Pixel tolerance radius for seam precision/recall/F1.")
    parser.add_argument("--json", action="store_true", help="Emit JSON metrics summary to stdout.")
    parser.add_argument("--alpha-threshold", type=int, default=16)
    parser.add_argument("--work-size", type=int, default=384)
    parser.add_argument("--refine-size", type=int, default=768)
    args = parser.parse_args()

    align = load_module("align_renders", "align-renders.py")
    cmap = load_module("compare_maps", "compare-maps.py")

    image_pairs = []
    for raw in args.renders:
        ren_path = Path(raw)
        ref_path = ren_path.with_name(f"{ren_path.stem}_ref{ren_path.suffix}")
        if not ren_path.exists() or not ref_path.exists():
            print(f"error: missing render or ref pair for {raw}", file=sys.stderr)
            return 1
        ren_rgba = np.asarray(Image.open(ren_path).convert("RGBA"), dtype=np.uint8)
        ref_rgba = np.asarray(Image.open(ref_path).convert("RGBA"), dtype=np.uint8)
        image_pairs.append(
            align.ImagePair(
                name=ren_path.stem,
                render_path=ren_path,
                ref_path=ref_path,
                render_rgba=ren_rgba,
                ref_rgba=ref_rgba,
                render_mask=align.extract_foreground_mask(ren_rgba, args.alpha_threshold),
                ref_mask=align.extract_foreground_mask(ref_rgba, args.alpha_threshold),
            )
        )

    scale = align.solve_shared_scale(image_pairs, args.work_size, args.refine_size)
    if not args.json:
        print(f"Shared scale: {scale:.6f}")
    metrics_rows = []

    for pair in image_pairs:
        h_ren, w_ren = pair.render_mask.shape
        scaled_w = max(1, int(round(w_ren * scale)))
        scaled_h = max(1, int(round(h_ren * scale)))
        scaled_mask = align.resize_mask(pair.render_mask, scaled_w, scaled_h)
        tx, ty, iou, _ = align.find_best_translation(pair.ref_mask, scaled_mask)

        h, w = pair.ref_mask.shape
        ref_n_path = pair.ref_path.with_name(f"{pair.ref_path.stem}_normals.png")
        ren_n_path = pair.render_path.with_name(f"{pair.render_path.stem}_normals.png")
        if not ref_n_path.exists() or not ren_n_path.exists():
            print(f"warning: skipping {pair.name} (missing normals PNG)", file=sys.stderr)
            continue

        ref_rgb, _ = cmap.load_rgb_and_mask(ref_n_path, args.alpha_threshold)
        ren_rgb, _ = cmap.load_rgb_and_mask(ren_n_path, args.alpha_threshold)
        if ref_rgb.shape[:2] != (h, w):
            ref_rgb = np.asarray(Image.fromarray(ref_rgb).resize((w, h), Image.Resampling.BILINEAR))

        placed_ren_rgb = cmap.place_array_on_canvas(ren_rgb, h, w, scale, tx, ty)
        placed_ren_mask = cmap.place_array_on_canvas(pair.render_mask, h, w, scale, tx, ty, is_mask=True)

        ref_n = cmap.decode_normals(ref_rgb)
        ren_n = cmap.decode_normals(placed_ren_rgb)
        ref_seams = cmap.normal_seam_magnitude(ref_n, pair.ref_mask) >= args.seam_deg
        ren_seams = cmap.normal_seam_magnitude(ren_n, placed_ren_mask) >= args.seam_deg
        sm = seam_metrics(ref_seams, ren_seams, args.tol_px)

        # Panel 1: reference normals with cyan seams.
        p1 = np.where(pair.ref_mask[:, :, None], (ref_rgb.astype(np.float32) * 0.72).astype(np.uint8), 24)
        p1[ref_seams] = (0, 240, 255)

        # Panel 2: aligned render normals.
        p2 = np.where(placed_ren_mask[:, :, None], placed_ren_rgb, 24)

        # Panel 3: seam overlay (ref=cyan, render=red, match=white).
        p3 = np.full((h, w, 3), 24, dtype=np.uint8)
        p3[ref_seams] = (0, 220, 255)
        p3[ren_seams] = (255, 70, 70)
        p3[ref_seams & ren_seams] = (255, 255, 255)

        pad = 8
        sheet = np.full((h, w * 3 + pad * 2, 3), 48, dtype=np.uint8)
        sheet[:, :w] = p1
        sheet[:, w + pad : w * 2 + pad] = p2
        sheet[:, w * 2 + pad * 2 :] = p3

        out_dir = Path(args.output_dir) if args.output_dir else pair.render_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{pair.name}_seam_sheet.png"
        Image.fromarray(sheet).save(out_path)
        row = {
            "view": pair.name,
            "iou": float(iou),
            "precision": sm["precision"],
            "recall": sm["recall"],
            "f1": sm["f1"],
            "tol_px": args.tol_px,
            "output": str(out_path),
        }
        metrics_rows.append(row)
        if not args.json:
            print(
                f"  {pair.name:16s} IoU={iou:.4f} seam_P={sm['precision']:.3f} "
                f"seam_R={sm['recall']:.3f} seam_F1={sm['f1']:.3f} (tol={args.tol_px}px) -> {out_path}"
            )

    if args.json:
        print(json.dumps({"scale": float(scale), "views": metrics_rows}, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

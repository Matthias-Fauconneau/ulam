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
from pathlib import Path
import sys
import numpy as np
from PIL import Image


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
    print(f"Shared scale: {scale:.6f}")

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
        print(f"  {pair.name:16s} IoU={iou:.4f} -> {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

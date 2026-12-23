#!/usr/bin/env python3
"""Compare reference vs. rendered view-normal and depth maps on shared aligned canvases.

Reuses `align-renders.py` to solve one shared uniform scale and per-view translation
from the primary RGB/alpha renders (e.g. `armor_front.png` vs `armor_front_ref.png`),
then warps each view's normal and depth maps onto the reference canvas and outputs:

  - Normal angular error heatmap (`<stem>_normal_err.png`, 0° -> 90°+)
  - Normal seam-edge overlay (`<stem>_normal_seams.png`, ref=cyan, render=red)
  - Affine-aligned depth residual heatmap (`<stem>_depth_err.png`, signed red/blue)
  - Per-view summary metrics: mean/median/p90° normal error, depth MAE/RMSE

Usage:
  python3 scripts/compare-maps.py examples/armor_front.png examples/armor_back.png examples/armor_right.png
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys
import numpy as np
from PIL import Image


def load_align_module():
    script_path = Path(__file__).with_name("align-renders.py")
    spec = importlib.util.spec_from_file_location("align_renders", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_rgb_and_mask(path: Path, alpha_threshold: int) -> tuple[np.ndarray, np.ndarray]:
    img = Image.open(path)
    if img.mode == "RGBA":
        rgba = np.asarray(img, dtype=np.uint8)
        return rgba[:, :, :3], rgba[:, :, 3] > alpha_threshold
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    # Fallback foreground mask if no alpha channel is present.
    return rgb, np.any(rgb > 8, axis=2)


def decode_normals(rgb: np.ndarray) -> np.ndarray:
    vec = rgb.astype(np.float32) / 127.5 - 1.0
    length = np.linalg.norm(vec, axis=2, keepdims=True)
    return np.divide(vec, np.maximum(length, 1e-6))


def place_array_on_canvas(
    arr: np.ndarray,
    canvas_height: int,
    canvas_width: int,
    scale: float,
    tx: int,
    ty: int,
    is_mask: bool = False,
) -> np.ndarray:
    h, w = arr.shape[:2]
    scaled_w = max(1, int(round(w * scale)))
    scaled_h = max(1, int(round(h * scale)))
    if arr.ndim == 2:
        mode = "L"
        src = (arr.astype(np.uint8) * 255) if is_mask else arr.astype(np.float32)
        resample = Image.Resampling.NEAREST if is_mask else Image.Resampling.BILINEAR
        resized = np.asarray(Image.fromarray(src).resize((scaled_w, scaled_h), resample))
        if is_mask:
            resized = resized > 127
        out = np.zeros((canvas_height, canvas_width), dtype=bool if is_mask else np.float32)
    else:
        resample = Image.Resampling.BILINEAR
        resized = np.asarray(Image.fromarray(arr).resize((scaled_w, scaled_h), resample))
        out = np.zeros((canvas_height, canvas_width, arr.shape[2]), dtype=arr.dtype)

    x0 = max(0, tx)
    y0 = max(0, ty)
    x1 = min(canvas_width, tx + scaled_w)
    y1 = min(canvas_height, ty + scaled_h)
    if x1 <= x0 or y1 <= y0:
        return out
    sx0 = x0 - tx
    sy0 = y0 - ty
    sx1 = sx0 + (x1 - x0)
    sy1 = sy0 + (y1 - y0)
    out[y0:y1, x0:x1] = resized[sy0:sy1, sx0:sx1]
    return out


def normal_seam_magnitude(normals: np.ndarray, mask: np.ndarray) -> np.ndarray:
    mag = np.zeros(mask.shape, dtype=np.float32)
    # Angular jump in degrees to right and bottom neighbors inside the foreground mask.
    dx_mask = mask[:, :-1] & mask[:, 1:]
    dot_x = np.clip(np.sum(normals[:, :-1] * normals[:, 1:], axis=2), -1.0, 1.0)
    ang_x = np.degrees(np.arccos(dot_x)) * dx_mask

    dy_mask = mask[:-1, :] & mask[1:, :]
    dot_y = np.clip(np.sum(normals[:-1, :] * normals[1:, :], axis=2), -1.0, 1.0)
    ang_y = np.degrees(np.arccos(dot_y)) * dy_mask

    mag[:, :-1] = np.maximum(mag[:, :-1], ang_x)
    mag[:-1, :] = np.maximum(mag[:-1, :], ang_y)
    return mag


def error_colormap(norm_val: np.ndarray) -> np.ndarray:
    """Maps [0, 1] error to dark-blue -> cyan -> yellow -> red."""
    t = np.clip(norm_val, 0.0, 1.0)
    r = np.clip(np.where(t < 0.5, t * 2.0, 1.0), 0.0, 1.0)
    g = np.clip(np.where(t < 0.5, 0.2 + t * 1.6, 1.0 - (t - 0.5) * 2.0), 0.0, 1.0)
    b = np.clip(np.where(t < 0.5, 0.65 - t * 1.1, 0.05), 0.0, 1.0)
    return (np.stack([r, g, b], axis=2) * 255.0).astype(np.uint8)


def signed_colormap(val: np.ndarray) -> np.ndarray:
    """Maps [-1, +1] residual to blue (neg) -> white (0) -> red (pos)."""
    t = np.clip(val, -1.0, 1.0)
    r = np.where(t >= 0.0, 1.0, 1.0 + t)
    g = 1.0 - np.abs(t)
    b = np.where(t <= 0.0, 1.0, 1.0 - t)
    return (np.clip(np.stack([r, g, b], axis=2), 0.0, 1.0) * 255.0).astype(np.uint8)


def load_depth_float(path: Path) -> np.ndarray:
    img = Image.open(path)
    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    arr = arr.astype(np.float32)
    vmax = float(arr.max())
    if vmax > 255.0:
        return arr / 65535.0
    if vmax > 1.0:
        return arr / 255.0
    return arr


def align_affine_depth(ref_d: np.ndarray, ren_d: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Least-squares affine fit: a * ren_d + b ~= ref_d on mask (handles flipped sign too)."""
    x = ren_d[mask]
    y = ref_d[mask]
    if x.size < 16 or float(np.std(x)) < 1e-6:
        return ren_d, 1.0, 0.0
    A = np.stack([x, np.ones_like(x)], axis=1)
    coeffs, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    a, b = float(coeffs[0]), float(coeffs[1])
    return a * ren_d + b, a, b


def compare_normals(
    ref_norm_path: Path,
    ren_norm_path: Path,
    ref_mask: np.ndarray,
    ren_mask: np.ndarray,
    scale: float,
    tx: int,
    ty: int,
    out_dir: Path,
    stem: str,
    seam_deg: float,
    max_err_deg: float,
) -> dict[str, float] | None:
    if not ref_norm_path.exists() or not ren_norm_path.exists():
        return None
    h, w = ref_mask.shape
    ref_rgb, _ = load_rgb_and_mask(ref_norm_path, 16)
    ren_rgb, _ = load_rgb_and_mask(ren_norm_path, 16)
    if ref_rgb.shape[:2] != (h, w):
        ref_rgb = np.asarray(Image.fromarray(ref_rgb).resize((w, h), Image.Resampling.BILINEAR))

    placed_ren_rgb = place_array_on_canvas(ren_rgb, h, w, scale, tx, ty)
    placed_ren_mask = place_array_on_canvas(ren_mask, h, w, scale, tx, ty, is_mask=True)
    overlap = ref_mask & placed_ren_mask
    if int(overlap.sum()) < 32:
        return None

    ref_n = decode_normals(ref_rgb)
    ren_n = decode_normals(placed_ren_rgb)
    dots = np.clip(np.sum(ref_n * ren_n, axis=2), -1.0, 1.0)
    err_deg = np.degrees(np.arccos(dots))
    vals = err_deg[overlap]

    # Angular error heatmap on dark background.
    heat = error_colormap(err_deg / max_err_deg)
    bg = np.full_like(heat, 24)
    out_err = np.where(overlap[:, :, None], heat, bg)
    Image.fromarray(out_err).save(out_dir / f"{stem}_normal_err.png")

    # Seam-edge overlay (ref seams = cyan, render seams = red, overlap = white).
    ref_seams = normal_seam_magnitude(ref_n, ref_mask) >= seam_deg
    ren_seams = normal_seam_magnitude(ren_n, placed_ren_mask) >= seam_deg
    overlay = np.full((h, w, 3), 24, dtype=np.uint8)
    overlay[ref_seams] = (0, 220, 255)
    overlay[ren_seams] = (255, 70, 70)
    overlay[ref_seams & ren_seams] = (255, 255, 255)
    Image.fromarray(overlay).save(out_dir / f"{stem}_normal_seams.png")

    return {
        "mean_deg": float(np.mean(vals)),
        "median_deg": float(np.median(vals)),
        "p90_deg": float(np.percentile(vals, 90)),
    }


def compare_depth(
    ref_depth_path: Path,
    ren_depth_path: Path,
    ref_mask: np.ndarray,
    ren_mask: np.ndarray,
    scale: float,
    tx: int,
    ty: int,
    out_dir: Path,
    stem: str,
) -> dict[str, float] | None:
    if not ref_depth_path.exists() or not ren_depth_path.exists():
        return None
    h, w = ref_mask.shape
    ref_d = load_depth_float(ref_depth_path)
    ren_d = load_depth_float(ren_depth_path)
    if ref_d.shape != (h, w):
        ref_d = np.asarray(Image.fromarray(ref_d).resize((w, h), Image.Resampling.BILINEAR))

    placed_ren_d = place_array_on_canvas(ren_d, h, w, scale, tx, ty)
    placed_ren_mask = place_array_on_canvas(ren_mask, h, w, scale, tx, ty, is_mask=True)
    overlap = ref_mask & placed_ren_mask
    if int(overlap.sum()) < 32:
        return None

    fitted, a, b = align_affine_depth(ref_d, placed_ren_d, overlap)
    residual = fitted - ref_d
    vals = residual[overlap]
    scale_range = max(float(np.percentile(np.abs(vals), 95)), 1e-4)

    heat = signed_colormap(residual / scale_range)
    bg = np.full_like(heat, 24)
    out_depth = np.where(overlap[:, :, None], heat, bg)
    Image.fromarray(out_depth).save(out_dir / f"{stem}_depth_err.png")

    return {
        "mae": float(np.mean(np.abs(vals))),
        "rmse": float(np.sqrt(np.mean(vals * vals))),
        "fit_scale": a,
        "fit_shift": b,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("renders", nargs="+", help="Primary render PNGs (auto-paired with <stem>_ref.png).")
    parser.add_argument("-o", "--output-dir", default=None, help="Output directory (default: next to each render).")
    parser.add_argument("--alpha-threshold", type=int, default=16)
    parser.add_argument("--work-size", type=int, default=384)
    parser.add_argument("--refine-size", type=int, default=768)
    parser.add_argument("--seam-deg", type=float, default=14.0, help="Normal angular jump threshold (degrees) for seam overlay.")
    parser.add_argument("--max-err-deg", type=float, default=60.0, help="Normal error mapped to full red in heatmap.")
    args = parser.parse_args()

    align = load_align_module()
    image_pairs = []
    for raw in args.renders:
        ren_path = Path(raw)
        ref_path = ren_path.with_name(f"{ren_path.stem}_ref{ren_path.suffix}")
        if not ren_path.exists() or not ref_path.exists():
            print(f"error: missing render or ref pair for {raw}", file=sys.stderr)
            return 1
        ren_rgba = np.asarray(Image.open(ren_path).convert("RGBA"), dtype=np.uint8)
        ref_rgba = np.asarray(Image.open(ref_path).convert("RGBA"), dtype=np.uint8)
        ren_mask = align.extract_foreground_mask(ren_rgba, args.alpha_threshold)
        ref_mask = align.extract_foreground_mask(ref_rgba, args.alpha_threshold)
        image_pairs.append(
            align.ImagePair(
                name=ren_path.stem,
                render_path=ren_path,
                ref_path=ref_path,
                render_rgba=ren_rgba,
                ref_rgba=ref_rgba,
                render_mask=ren_mask,
                ref_mask=ref_mask,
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
        stem = pair.name
        out_dir = Path(args.output_dir) if args.output_dir else pair.render_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        ref_n_path = pair.ref_path.with_name(f"{pair.ref_path.stem}_normals.png")
        ren_n_path = pair.render_path.with_name(f"{pair.render_path.stem}_normals.png")
        n_stats = compare_normals(
            ref_n_path,
            ren_n_path,
            pair.ref_mask,
            pair.render_mask,
            scale,
            tx,
            ty,
            out_dir,
            stem,
            args.seam_deg,
            args.max_err_deg,
        )

        ref_d_path = pair.ref_path.with_name(f"{pair.ref_path.stem}_depth.png")
        ren_d_path = pair.render_path.with_name(f"{pair.render_path.stem}_depth.png")
        d_stats = compare_depth(
            ref_d_path,
            ren_d_path,
            pair.ref_mask,
            pair.render_mask,
            scale,
            tx,
            ty,
            out_dir,
            stem,
        )

        parts = [f"  {stem:16s} IoU={iou:.4f}"]
        if n_stats:
            parts.append(
                f"norm_err mean={n_stats['mean_deg']:5.1f}° med={n_stats['median_deg']:5.1f}° p90={n_stats['p90_deg']:5.1f}°"
            )
        if d_stats:
            parts.append(f"depth MAE={d_stats['mae']:.4f} RMSE={d_stats['rmse']:.4f} (a={d_stats['fit_scale']:+.3f})")
        print(" | ".join(parts))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

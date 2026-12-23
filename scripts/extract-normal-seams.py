#!/usr/bin/env python3
"""Extract crisp plate-seam edges from a Marigold normal map for deterministic sculpting.

Computes pixel-to-pixel angular discontinuities (degrees) inside the foreground mask,
thresholds them into clean binary seam edges, saves a visual overlay PNG showing the
detected seams over the reference image (or normal map), and optionally writes
normalized `(x, y)` foreground-box coordinates of the strongest seam components as JSON.

Usage:
  python3 scripts/extract-normal-seams.py examples/armor_front_ref_normals.png \
    --mask examples/armor_front_ref.png \
    -o examples/armor_front_seams.png \
    --json examples/armor_front_seams.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def load_normals(path: Path) -> np.ndarray:
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    vec = rgb / 127.5 - 1.0
    length = np.linalg.norm(vec, axis=2, keepdims=True)
    return np.divide(vec, np.maximum(length, 1e-6))


def load_mask(path: Path | None, shape: tuple[int, int], alpha_threshold: int) -> np.ndarray:
    h, w = shape
    if path is None:
        return np.ones((h, w), dtype=bool)
    img = Image.open(path)
    if img.size != (w, h):
        img = img.resize((w, h), Image.Resampling.NEAREST)
    if img.mode == "RGBA":
        return np.asarray(img, dtype=np.uint8)[:, :, 3] > alpha_threshold
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return np.any(rgb > 8, axis=2)


def angular_seam_map(normals: np.ndarray, mask: np.ndarray) -> np.ndarray:
    mag = np.zeros(mask.shape, dtype=np.float32)
    dx_mask = mask[:, :-1] & mask[:, 1:]
    dot_x = np.clip(np.sum(normals[:, :-1] * normals[:, 1:], axis=2), -1.0, 1.0)
    ang_x = np.degrees(np.arccos(dot_x)) * dx_mask

    dy_mask = mask[:-1, :] & mask[1:, :]
    dot_y = np.clip(np.sum(normals[:-1, :] * normals[1:, :], axis=2), -1.0, 1.0)
    ang_y = np.degrees(np.arccos(dot_y)) * dy_mask

    mag[:, :-1] = np.maximum(mag[:, :-1], ang_x)
    mag[:-1, :] = np.maximum(mag[:-1, :], ang_y)
    return mag


def extract_components(edges: np.ndarray, min_pixels: int) -> list[list[tuple[int, int]]]:
    """Simple 8-connected component extractor (pure numpy/python, zero scipy dependency)."""
    h, w = edges.shape
    visited = np.zeros_like(edges, dtype=bool)
    ys, xs = np.nonzero(edges)
    components: list[list[tuple[int, int]]] = []
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        stack = [(sy, sx)]
        visited[sy, sx] = True
        comp: list[tuple[int, int]] = []
        while stack:
            cy, cx = stack.pop()
            comp.append((cx, cy))
            for ny in range(max(0, cy - 1), min(h, cy + 2)):
                for nx in range(max(0, cx - 1), min(w, cx + 2)):
                    if not visited[ny, nx] and edges[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
        if len(comp) >= min_pixels:
            components.append(comp)
    components.sort(key=len, reverse=True)
    return components


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("normals", help="Path to reference normal map PNG.")
    parser.add_argument("--mask", default=None, help="Optional RGBA reference image for foreground mask.")
    parser.add_argument("-o", "--output", required=True, help="Output seam overlay PNG path.")
    parser.add_argument("--json", default=None, help="Optional JSON output of detected seam components.")
    parser.add_argument("--seam-deg", type=float, default=16.0, help="Angular jump threshold in degrees.")
    parser.add_argument("--min-pixels", type=int, default=25, help="Minimum connected component size.")
    parser.add_argument("--alpha-threshold", type=int, default=16)
    parser.add_argument("--max-components", type=int, default=60, help="Limit JSON components exported.")
    args = parser.parse_args()

    norm_path = Path(args.normals)
    normals = load_normals(norm_path)
    mask_path = Path(args.mask) if args.mask else None
    mask = load_mask(mask_path, normals.shape[:2], args.alpha_threshold)

    seams_deg = angular_seam_map(normals, mask)
    edge_mask = seams_deg >= args.seam_deg
    components = extract_components(edge_mask, args.min_pixels)

    # Render seam overlay over dimmed reference normals.
    base = (np.asarray(Image.open(norm_path).convert("RGB"), dtype=np.float32) * 0.45).astype(np.uint8)
    for comp in components:
        for x, y in comp:
            base[y, x] = (0, 255, 220)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(base).save(out_path)

    print(
        f"extract-normal-seams: {norm_path.name} -> {len(components)} seam component(s) "
        f"(>= {args.seam_deg:.1f}°, min {args.min_pixels} px) -> {out_path}"
    )

    if args.json:
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            bbox = (0, 0, normals.shape[1] - 1, normals.shape[0] - 1)
        else:
            bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        bw = max(1, bbox[2] - bbox[0])
        bh = max(1, bbox[3] - bbox[1])
        exported = []
        for idx, comp in enumerate(components[: args.max_components]):
            arr = np.asarray(comp, dtype=np.float32)
            x_min, y_min = arr.min(axis=0)
            x_max, y_max = arr.max(axis=0)
            # Sample up to 24 representative points sorted along the dominant axis.
            span_x = float(x_max - x_min)
            span_y = float(y_max - y_min)
            order = np.argsort(arr[:, 0] if span_x >= span_y else arr[:, 1])
            ordered = arr[order]
            step = max(1, len(ordered) // 24)
            samples = ordered[::step]
            exported.append(
                {
                    "id": idx,
                    "pixels": len(comp),
                    "bbox_norm": [
                        round(float((x_min - bbox[0]) / bw), 4),
                        round(float((bbox[3] - y_max) / bh), 4),
                        round(float((x_max - bbox[0]) / bw), 4),
                        round(float((bbox[3] - y_min) / bh), 4),
                    ],
                    "points_norm": [
                        [
                            round(float((px - bbox[0]) / bw), 4),
                            round(float((bbox[3] - py) / bh), 4),
                        ]
                        for px, py in samples
                    ],
                }
            )
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(
                {
                    "source": str(norm_path),
                    "bbox_px": list(bbox),
                    "seam_deg": args.seam_deg,
                    "components": exported,
                },
                indent=2,
            )
        )
        print(f"  wrote {len(exported)} component(s) to {json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

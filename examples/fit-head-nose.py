#!/usr/bin/env python3
"""Optimize nose quad-patch parameters in `examples/head_cage.ulam` using multi-view
(`front`, `28,6`, `right`) wider softly-faded nose ROIs with Sobel normal-gradient
weighting against cached Marigold `ref-normals`, plus an A-frame ordering guard.

Usage:
    python3 examples/fit-head-nose.py [--apply] [--rounds 3]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import re
import subprocess
import tempfile

import numpy as np
from PIL import Image

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
HEAD_CAGE_PATH = REPO_ROOT / "examples" / "head_cage.ulam"
ULAM_BIN = REPO_ROOT / "target" / "release" / "ulam"

PARAMS = [
    ("nose_bridge_hw",        0.0038,  0.0095, 0.0012),
    ("nose_nasion_hw",        0.0028,  0.0070, 0.0010),
    ("nose_tip_hw",           0.0062,  0.0120, 0.0014),
    ("nose_tip_z_offset",    -0.0065,  0.0065, 0.0020),
    ("nose_bridge_z_offset", -0.0030,  0.0090, 0.0018),
    ("nose_nasion_z_offset", -0.0045,  0.0045, 0.0012),
    ("nose_sidewall_roll",    0.6000,  0.9200, 0.0600),
    ("nose_sidewall_slope",   0.1800,  0.5600, 0.0600),
    ("nose_skirt_ratio",      0.6200,  0.8600, 0.0400),
    ("nose_alar_hw",          0.0150,  0.0225, 0.0014),
    ("nose_alar_flare",       0.0002,  0.0065, 0.0012),
    ("nose_nostril_depth",    0.0030,  0.0095, 0.0014),
]

# Wider ROIs that capture the full cheek/glabella/philtrum blend zone, paired with a
# smooth 2D Gaussian fade window so the nose core dominates while stamped edges are penalized.
VIEWS = [
    (
        "front",
        REPO_ROOT / "examples" / "bust_front_ref.png",
        "0,1.658,0.095",
        "3.6",
        (0.39, 0.63, 0.34, 0.66),
        1.0,
    ),
    (
        "28,6",
        REPO_ROOT / "examples" / "bust_three_quarter_ref.png",
        "0,1.658,0.095",
        "3.6",
        (0.37, 0.62, 0.14, 0.48),
        0.9,
    ),
    (
        "right",
        REPO_ROOT / "examples" / "bust_right_ref.png",
        "0,1.658,0.095",
        "3.6",
        (0.36, 0.62, 0.04, 0.34),
        0.65,
    ),
]


def ref_normals_cache_path(ref_path: pathlib.Path) -> pathlib.Path:
    xdg = os.environ.get("XDG_CACHE_HOME", "")
    cache_dir = (
        pathlib.Path(xdg) / "ulam" / "crop-cache"
        if xdg
        else pathlib.Path.home() / ".cache" / "ulam" / "crop-cache"
    )
    resolved = ref_path.resolve()
    stat = resolved.stat()
    hasher = hashlib.sha256()
    hasher.update(str(resolved).encode())
    hasher.update(stat.st_size.to_bytes(8, "little"))
    hasher.update(stat.st_mtime_ns.to_bytes(16, "little"))
    return cache_dir / f"ref-normals-{hasher.hexdigest()[:24]}.png"


def read_current_params(src: str) -> list[float]:
    values: list[float] = []
    for name, lo, hi, _ in PARAMS:
        match = re.search(rf"{name}:\s*(-?\d+\.\d+)", src)
        if not match:
            raise ValueError(f"Parameter '{name}' not found in {HEAD_CAGE_PATH}")
        values.append(float(np.clip(float(match.group(1)), lo, hi)))
    return values


def patch_src(src: str, values: list[float]) -> str:
    for (name, _, _, _), value in zip(PARAMS, values):
        src = re.sub(rf"({name}:\s*)-?\d+\.\d+", rf"\g<1>{value:.5f}", src, count=1)
    return src


def build_spatial_fade(height: int, width: int) -> np.ndarray:
    """Smooth 2D Gaussian window keeping full weight on the nose and fading gently across cheeks."""
    yy = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    r2 = (xx / 0.72) ** 2 + (yy / 0.78) ** 2
    return np.exp(-0.5 * r2)


def normal_gradient_weights(tn: np.ndarray) -> np.ndarray:
    """Emphasize curved nose ridges, sidewalls, tip, and alar grooves over flat background."""
    gx = np.linalg.norm(np.diff(tn, axis=1, prepend=tn[:, :1, :]), axis=2)
    gy = np.linalg.norm(np.diff(tn, axis=0, prepend=tn[:1, :, :]), axis=2)
    grad = np.sqrt(gx * gx + gy * gy)
    return 0.25 + 4.0 * np.clip(grad, 0.0, 0.35)


def evaluate(
    orig_src: str,
    values: list[float],
    ref_rois: list[np.ndarray],
    spatial_window: np.ndarray,
    tmpdir: pathlib.Path,
) -> float:
    glb = tmpdir / "nose_opt.glb"
    if glb.exists():
        glb.unlink()
    tmp_cage = REPO_ROOT / "examples" / "_head_cage_nose_opt_tmp.ulam"
    tmp_cage.write_text(patch_src(orig_src, values))
    try:
        compile_res = subprocess.run(
            [
                str(ULAM_BIN),
                str(REPO_ROOT / "examples" / "common.ulam"),
                str(REPO_ROOT / "examples" / "cage.ulam"),
                str(REPO_ROOT / "examples" / "loft.ulam"),
                str(REPO_ROOT / "examples" / "human.ulam"),
                str(tmp_cage),
                str(REPO_ROOT / "examples" / "head.ulam"),
                "--include_features", "true",
                "--subdivide", "2",
                "-o", str(glb),
            ],
            capture_output=True,
            text=True,
        )
        if compile_res.returncode != 0:
            raise RuntimeError(f"ulam compile failed:\n{compile_res.stderr}")

        total_loss = 0.0
        total_w = 0.0
        for idx, (view_arg, _, target_xyz, zoom, _, weight) in enumerate(VIEWS):
            png = tmpdir / f"nose_opt_{idx}.png"
            if png.exists():
                png.unlink()
            render_res = subprocess.run(
                [
                    "glbviewer", str(glb),
                    "--ortho", "--mode", "view-normals",
                    "--target", target_xyz,
                    "--zoom", zoom,
                    "--view", view_arg,
                    "--size", "256x256",
                    "--output", str(png),
                ],
                capture_output=True,
                text=True,
            )
            if render_res.returncode != 0:
                raise RuntimeError(f"glbviewer failed ({view_arg}):\n{render_res.stderr}")
            rendered = np.array(Image.open(png).convert("RGBA"))
            ren_roi = rendered[24:232, 24:232, :3].astype(np.float32) / 255.0
            ren_alpha = rendered[24:232, 24:232, 3] > 128
            ref_roi = ref_rois[idx]
            ref_resized = (
                np.array(
                    Image.fromarray((ref_roi * 255).astype(np.uint8)).resize(
                        (ren_roi.shape[1], ren_roi.shape[0]), Image.BILINEAR
                    )
                ).astype(np.float32)
                / 255.0
            )
            rn = ren_roi * 2.0 - 1.0
            rn /= np.maximum(1e-5, np.linalg.norm(rn, axis=2, keepdims=True))
            tn = ref_resized * 2.0 - 1.0
            tn /= np.maximum(1e-5, np.linalg.norm(tn, axis=2, keepdims=True))
            w_map = normal_gradient_weights(tn) * build_spatial_fade(ren_roi.shape[0], ren_roi.shape[1]) * ren_alpha
            denom = float(w_map.sum())
            cos_err = float(((1.0 - np.sum(rn * tn, axis=2)) * w_map).sum() / denom) if denom > 1e-4 else 2.0
            total_loss += weight * cos_err
            total_w += weight

        # Anatomical A-frame ordering guard: nasion < bridge < tip.
        bridge_hw, nasion_hw, tip_hw = values[0], values[1], values[2]
        order_penalty = (
            6.0 * max(0.0, nasion_hw - bridge_hw * 0.88)
            + 6.0 * max(0.0, bridge_hw - tip_hw * 0.94)
        )
        return (total_loss / max(1e-6, total_w)) + order_penalty
    finally:
        if tmp_cage.exists():
            tmp_cage.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Write winning values back to examples/head_cage.ulam")
    parser.add_argument("--rounds", type=int, default=3, help="Coordinate-search rounds (default: 3)")
    args = parser.parse_args()

    ref_rois: list[np.ndarray] = []
    for _, ref_path, _, _, (y0, y1, x0, x1), _ in VIEWS:
        cache_path = ref_normals_cache_path(ref_path)
        if not cache_path.is_file():
            raise FileNotFoundError(
                f"Cached ref-normals not found at {cache_path}. "
                "Run scripts/render-compare.rs with --columns ref,lit,ref-normals,view-normals first."
            )
        img = np.array(Image.open(cache_path).convert("RGB")).astype(np.float32) / 255.0
        h, w, _ = img.shape
        ref_rois.append(img[int(h * y0) : int(h * y1), int(w * x0) : int(w * x1)])

    spatial_window = build_spatial_fade(208, 208)
    orig_src = HEAD_CAGE_PATH.read_text()
    init_vals = read_current_params(orig_src)
    cur_vals = list(init_vals)

    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        best_loss = evaluate(orig_src, cur_vals, ref_rois, spatial_window, tmp)
        print(f"[init] loss={best_loss:.5f} values={[round(v, 5) for v in cur_vals]}")
        for round_idx in range(args.rounds):
            scale = 0.5 ** round_idx
            for idx, (name, lo, hi, step) in enumerate(PARAMS):
                delta = step * scale
                for sign in (+1.0, -1.0):
                    candidate = list(cur_vals)
                    candidate[idx] = float(np.clip(cur_vals[idx] + sign * delta, lo, hi))
                    if abs(candidate[idx] - cur_vals[idx]) < 1e-6:
                        continue
                    loss = evaluate(orig_src, candidate, ref_rois, spatial_window, tmp)
                    if loss < best_loss - 1e-5:
                        print(
                            f"  [r{round_idx} {name} {cur_vals[idx]:.5f}->{candidate[idx]:.5f}] "
                            f"loss={best_loss:.5f}->{loss:.5f}"
                        )
                        cur_vals = candidate
                        best_loss = loss
                        break

    print(f"[done] loss={best_loss:.5f}")
    for (name, _, _, _), old_v, new_v in zip(PARAMS, init_vals, cur_vals):
        print(f"  {name:22s}: {old_v:.5f} -> {new_v:.5f}")
    if args.apply:
        HEAD_CAGE_PATH.write_text(patch_src(orig_src, cur_vals))
        print(f"Applied winning values to {HEAD_CAGE_PATH}")


if __name__ == "__main__":
    main()

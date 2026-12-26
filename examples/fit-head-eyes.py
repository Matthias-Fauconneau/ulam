#!/usr/bin/env python3
"""Optimize `head_eyelid_params` in `examples/head.ulam` using an eye-ROI
`view-normals` vs cached Marigold `ref-normals` cosine error, a zero-leak
socket check, and a `lit` eyeball-aperture visibility term so the optimizer
never cheats by closing the lids over the iris/sclera.

Usage:
    python3 examples/fit-head-eyes.py [--apply] [--rounds 2]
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
HEAD_PATH = REPO_ROOT / "examples" / "head.ulam"
FRONT_REF = REPO_ROOT / "examples" / "bust_front_ref.png"
ULAM_BIN = REPO_ROOT / "target" / "release" / "ulam"

PARAMS = [
    ("lid_upper_open",   0.16,    0.42,   0.045),
    ("lid_lower_open",   0.10,    0.32,   0.035),
    ("lid_half_width",   0.0110,  0.0175, 0.0012),
    ("lid_canthus_tilt", -0.02,   0.12,   0.025),
    ("lid_depth_offset", -0.0020, 0.0040, 0.0012),
]

# Target visible cool-toned eyeball (sclera + iris) fraction inside the 144x160 eye ROI,
# matching the ~0.25 aperture height/ROI height ratio of `examples/bust_front_ref.png`.
TARGET_OPEN_FRAC = 0.095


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
    for name, _, _, _ in PARAMS:
        match = re.search(rf"{name}:\s*(-?\d+\.\d+)", src)
        if not match:
            raise ValueError(f"Parameter '{name}' not found in {HEAD_PATH}")
        values.append(float(match.group(1)))
    return values


def patch_src(src: str, values: list[float]) -> str:
    for (name, _, _, _), value in zip(PARAMS, values):
        src = re.sub(rf"({name}:\s*)-?\d+\.\d+", rf"\g<1>{value:.5f}", src, count=1)
    return src


def evaluate(
    orig_src: str, values: list[float], ref_roi: np.ndarray, tmpdir: pathlib.Path
) -> tuple[float, float, float]:
    glb = tmpdir / "eye_opt.glb"
    png_norm = tmpdir / "eye_opt_norm.png"
    png_lit = tmpdir / "eye_opt_lit.png"
    for f in (glb, png_norm, png_lit):
        if f.exists():
            f.unlink()
    tmp_ulam = REPO_ROOT / "examples" / "_head_eye_opt_tmp.ulam"
    tmp_ulam.write_text(patch_src(orig_src, values))
    try:
        compile_res = subprocess.run(
            [
                str(ULAM_BIN),
                str(REPO_ROOT / "examples" / "common.ulam"),
                str(REPO_ROOT / "examples" / "cage.ulam"),
                str(REPO_ROOT / "examples" / "loft.ulam"),
                str(REPO_ROOT / "examples" / "human.ulam"),
                str(REPO_ROOT / "examples" / "head_cage.ulam"),
                str(tmp_ulam),
                "--include_features", "true",
                "--subdivide", "2",
                "-o", str(glb),
            ],
            capture_output=True,
            text=True,
        )
        if compile_res.returncode != 0:
            raise RuntimeError(f"ulam compile failed:\n{compile_res.stderr}")

        for mode, out_png in (("view-normals", png_norm), ("lit", png_lit)):
            render_res = subprocess.run(
                [
                    "glbviewer", str(glb),
                    "--ortho", "--mode", mode,
                    "--target", "0.032,1.678,0.068",
                    "--zoom", "4.2",
                    "--view", "front",
                    "--size", "256x256",
                    "--output", str(out_png),
                ],
                capture_output=True,
                text=True,
            )
            if render_res.returncode != 0:
                raise RuntimeError(f"glbviewer failed ({mode}):\n{render_res.stderr}")

        rendered = np.array(Image.open(png_norm).convert("RGBA"))
        roi_alpha = rendered[56:200, 48:208, 3]
        leak_fraction = float((roi_alpha < 128).mean())
        ren_roi = rendered[56:200, 48:208, :3].astype(np.float32) / 255.0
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
        cosine_error = float((1.0 - np.sum(rn * tn, axis=2)).mean())

        lit_img = np.array(Image.open(png_lit).convert("RGB")).astype(np.float32) / 255.0
        lit_roi = lit_img[56:200, 48:208]
        # Cool-toned sclera/iris pixels stand out cleanly from warm clay skin (r > g > b).
        eyeball_mask = (lit_roi[:, :, 2] - lit_roi[:, :, 0]) > -0.02
        open_fraction = float(eyeball_mask.mean())
        aperture_error = abs(open_fraction - TARGET_OPEN_FRAC)

        total_loss = cosine_error + 10.0 * leak_fraction + 2.5 * aperture_error
        return total_loss, leak_fraction, open_fraction
    finally:
        if tmp_ulam.exists():
            tmp_ulam.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Write winning values back to examples/head.ulam")
    parser.add_argument("--rounds", type=int, default=2, help="Coordinate-search rounds (default: 2)")
    args = parser.parse_args()

    cache_path = ref_normals_cache_path(FRONT_REF)
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"Cached ref-normals not found at {cache_path}. "
            "Run scripts/render-compare.rs with --columns ref,lit,ref-normals,view-normals first."
        )
    ref_img = np.array(Image.open(cache_path).convert("RGB")).astype(np.float32) / 255.0
    rh, rw, _ = ref_img.shape
    ref_roi = ref_img[int(rh * 0.36) : int(rh * 0.48), int(rw * 0.50) : int(rw * 0.72)]

    orig_src = HEAD_PATH.read_text()
    init_vals = read_current_params(orig_src)
    cur_vals = list(init_vals)

    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        best_loss, best_leak, best_open = evaluate(orig_src, cur_vals, ref_roi, tmp)
        print(
            f"[init] loss={best_loss:.5f} leak={best_leak * 100:.2f}% "
            f"open={best_open * 100:.2f}% values={[round(v, 5) for v in cur_vals]}"
        )
        for round_idx in range(args.rounds):
            scale = 0.5 ** round_idx
            for idx, (name, lo, hi, step) in enumerate(PARAMS):
                delta = step * scale
                for sign in (+1.0, -1.0):
                    candidate = list(cur_vals)
                    candidate[idx] = float(np.clip(cur_vals[idx] + sign * delta, lo, hi))
                    if abs(candidate[idx] - cur_vals[idx]) < 1e-6:
                        continue
                    loss, leak, open_frac = evaluate(orig_src, candidate, ref_roi, tmp)
                    if loss < best_loss - 1e-5:
                        print(
                            f"  [r{round_idx} {name} {cur_vals[idx]:.5f}->{candidate[idx]:.5f}] "
                            f"loss={best_loss:.5f}->{loss:.5f} leak={leak * 100:.2f}% open={open_frac * 100:.2f}%"
                        )
                        cur_vals = candidate
                        best_loss, best_leak, best_open = loss, leak, open_frac
                        break

    print(f"[done] loss={best_loss:.5f} leak={best_leak * 100:.2f}% open={best_open * 100:.2f}%")
    for (name, _, _, _), old_v, new_v in zip(PARAMS, init_vals, cur_vals):
        print(f"  {name:18s}: {old_v:.5f} -> {new_v:.5f}")
    if args.apply:
        HEAD_PATH.write_text(patch_src(orig_src, cur_vals))
        print(f"Applied winning values to {HEAD_PATH}")


if __name__ == "__main__":
    main()

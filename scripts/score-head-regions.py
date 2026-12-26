#!/usr/bin/env python3
"""Reusable --ignore-box-aware per-region angular normal-error scorecard for head models.

Uses persistent `glbviewer --worker` for ~30ms warm renders, aligns each view using the
upper head mask (ignoring the lower bust skirt to prevent scale skew), computes per-region
mean/p90 angular normal error (degrees) against precomputed Marigold normal maps, and writes
both a JSON scorecard and an aligned side-by-side heatmap PNG.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


def _load_align_renders() -> Any:
    script_path = Path(__file__).resolve().parent / "align-renders.py"
    spec = importlib.util.spec_from_file_location("align_renders", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _colormap_heat(err_deg: np.ndarray, mask: np.ndarray, max_deg: float = 45.0) -> Image.Image:
    t = np.clip(err_deg / max_deg, 0.0, 1.0)
    r = np.clip(2.0 * t - 0.5, 0.0, 1.0)
    g = np.clip(1.5 - 2.0 * np.abs(t - 0.5), 0.0, 1.0)
    b = np.clip(1.0 - 2.0 * t, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1) * 255.0
    rgb[~mask] = [245, 245, 245]
    return Image.fromarray(rgb.astype(np.uint8))


def _label(im: Image.Image, text: str) -> Image.Image:
    draw = ImageDraw.Draw(im)
    draw.rectangle([6, 6, 14 + len(text) * 7, 26], fill=(20, 20, 20))
    draw.text((10, 10), text, fill=(245, 245, 245))
    return im


def _fit_panel(im: Image.Image, size: int, bg: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    scale = min(size / max(1, im.width), size / max(1, im.height))
    nw, nh = max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale)))
    out = Image.new("RGB", (size, size), bg)
    out.paste(im.resize((nw, nh), Image.LANCZOS), ((size - nw) // 2, (size - nh) // 2))
    return out


# Normalized (x0, y0, x1, y1) regions within the aligned reference foreground bbox.
VIEW_REGIONS: dict[str, dict[str, tuple[float, float, float, float]]] = {
    "front": {
        "cranium": (0.12, 0.00, 0.88, 0.34),
        "brow_eyes": (0.18, 0.34, 0.82, 0.50),
        "nose": (0.36, 0.42, 0.64, 0.61),
        "mouth_philtrum": (0.28, 0.59, 0.72, 0.74),
        "chin_jaw": (0.20, 0.70, 0.80, 0.84),
        "ears": (0.00, 0.40, 1.00, 0.66),
        "neck_bust": (0.10, 0.80, 0.90, 1.00),
    },
    "right": {
        "cranium": (0.15, 0.00, 0.98, 0.36),
        "brow_eyes": (0.08, 0.34, 0.42, 0.50),
        "nose": (0.00, 0.40, 0.25, 0.62),
        "mouth_philtrum": (0.02, 0.58, 0.30, 0.74),
        "chin_jaw": (0.05, 0.68, 0.58, 0.84),
        "ears": (0.50, 0.38, 0.88, 0.66),
        "neck_bust": (0.25, 0.78, 0.98, 1.00),
    },
    "28,6": {
        "cranium": (0.15, 0.00, 0.92, 0.35),
        "brow_eyes": (0.12, 0.34, 0.68, 0.50),
        "nose": (0.14, 0.42, 0.44, 0.61),
        "mouth_philtrum": (0.14, 0.58, 0.56, 0.74),
        "chin_jaw": (0.12, 0.68, 0.68, 0.84),
        "ears": (0.62, 0.38, 0.96, 0.66),
        "neck_bust": (0.15, 0.78, 0.95, 1.00),
    },
}


def _find_glbviewer() -> str:
    local = Path(__file__).resolve().parent.parent / "glbviewer" / "target" / "release" / "glbviewer"
    return str(local) if local.is_file() else "glbviewer"


# Reference proportion baselines measured directly from /tmp/ref_eye_ruler.png & bust_front_ref_cut.png
REF_PROPORTIONS: dict[str, dict[str, float]] = {
    "ipd_over_brow_w": {"target": 0.420, "tol": 0.045},
    "eye_w_over_brow_w": {"target": 0.190, "tol": 0.032},
    "eye_h_over_eye_w": {"target": 0.360, "tol": 0.090},
    "eye_y_over_hh": {"target": 0.499, "tol": 0.040},
}


def _render_modes(model: Path, views: list[str], out_dir: Path, size: int = 512) -> tuple[dict[str, Path], dict[str, Path]]:
    vn_paths: dict[str, Path] = {}
    alb_paths: dict[str, Path] = {}
    vn_batch = ["--ortho", "--mode", "view-normals", "--size", f"{size}x{size}", "-f"]
    alb_batch = ["--ortho", "--mode", "albedo", "--size", f"{size}x{size}", "-f"]
    for v in views:
        vp = out_dir / f"vn_{v.replace(',', '_')}.png"
        vn_paths[v] = vp
        vn_batch.extend(["--view", v, "--output", str(vp)])
    vn_batch.append(str(model))
    ap = out_dir / "albedo_front.png"
    alb_paths["front"] = ap
    alb_batch.extend(["--view", "front", "--output", str(ap), str(model)])

    bin_path = _find_glbviewer()
    proc = subprocess.Popen(
        [bin_path, "--worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps({"batches": [vn_batch, alb_batch]}) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    proc.stdin.write(json.dumps({"quit": True}) + "\n")
    proc.stdin.flush()
    proc.wait()
    resp = json.loads(line) if line else {"ok": False}
    if not resp.get("ok"):
        raise RuntimeError(f"glbviewer --worker failed: {resp}")
    return vn_paths, alb_paths


def _measure_front_eye_gate(albedo_path: Path, ar: Any) -> dict[str, Any]:
    """Detects sclera (bright neutral) + iris (dark cool) pixels in front albedo render
    and checks IPD, eye opening width, aspect ratio, and eye height against REF_PROPORTIONS."""
    rgba = np.asarray(Image.open(albedo_path).convert("RGBA"), dtype=np.uint8)
    fg = ar.extract_foreground_mask(rgba, 128)
    rgb = rgba[:, :, :3].astype(np.float32) / 255.0
    ys = np.where(fg.any(axis=1))[0]
    y0, y1 = int(ys[0]), int(ys[-1])
    # Head height (crown -> chin) is ~71.3% of the integrated bust height (0.224m / 0.314m)
    hh = max(1.0, (y1 - y0) * 0.713)
    brow_row = min(fg.shape[0] - 1, int(round(y0 + 0.42 * hh)))
    # Exclude ears by clipping to central 82% of total row span if ears jut out, or use brow row directly
    brow_xs = np.where(fg[brow_row])[0]
    brow_w = float(brow_xs[-1] - brow_xs[0]) if len(brow_xs) else 1.0
    mid_x = int(round(0.5 * (brow_xs[0] + brow_xs[-1]))) if len(brow_xs) else fg.shape[1] // 2

    # Sclera is much brighter than clay albedo (0.92 vs 0.35 linear), iris is dark & neutral-cool
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    eye_band = np.zeros_like(fg, dtype=bool)
    ey0 = max(0, int(round(y0 + 0.36 * hh)))
    ey1 = min(fg.shape[0], int(round(y0 + 0.62 * hh)))
    eye_band[ey0:ey1, :] = True
    # Bright sclera or dark iris pixels inside face band
    sclera = fg & eye_band & (luma > 0.68) & (sat < 0.18)
    iris = fg & eye_band & (luma < 0.48) & (sat < 0.18) & (rgb[:, :, 2] >= rgb[:, :, 0] - 0.02)
    eye_mask = sclera | iris

    left_mask = eye_mask.copy()
    left_mask[:, mid_x:] = False
    right_mask = eye_mask.copy()
    right_mask[:, :mid_x] = False

    def _box(m: np.ndarray) -> tuple[float, float, float, float] | None:
        py, px = np.where(m)
        if len(px) < 10:
            return None
        return float(px.min()), float(py.min()), float(px.max()), float(py.max())

    lb = _box(left_mask)
    rb = _box(right_mask)
    out: dict[str, Any] = {"detected": lb is not None and rb is not None, "metrics": {}, "gate": "FAIL"}
    if lb is None or rb is None:
        return out

    lcx = 0.5 * (lb[0] + lb[2])
    rcx = 0.5 * (rb[0] + rb[2])
    lcy = 0.5 * (lb[1] + lb[3])
    rcy = 0.5 * (rb[1] + rb[3])
    ipd = rcx - lcx
    eye_w = 0.5 * ((lb[2] - lb[0]) + (rb[2] - rb[0]))
    eye_h = 0.5 * ((lb[3] - lb[1]) + (rb[3] - rb[1]))
    eye_y = 0.5 * (lcy + rcy)

    measured = {
        "ipd_over_brow_w": ipd / brow_w,
        "eye_w_over_brow_w": eye_w / brow_w,
        "eye_h_over_eye_w": eye_h / max(1.0, eye_w),
        "eye_y_over_hh": (eye_y - y0) / hh,
    }
    all_pass = True
    print("\n=== Proportion & Eye-Size Gate (front albedo) ===")
    for key, spec in REF_PROPORTIONS.items():
        val = measured[key]
        target = spec["target"]
        tol = spec["tol"]
        diff = val - target
        status = "PASS" if abs(diff) <= tol else "FAIL"
        if status == "FAIL":
            all_pass = False
        out["metrics"][key] = {
            "value": round(float(val), 4),
            "target": target,
            "tol": tol,
            "delta": round(float(diff), 4),
            "status": status,
        }
        print(f"  {key:20s}: {val:.3f} (target {target:.3f} ±{tol:.3f}, delta {diff:+.3f}) [{status}]")
    out["gate"] = "PASS" if all_pass else "FAIL"
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out-json", type=Path, default=Path("/tmp/head_region_scorecard.json"))
    parser.add_argument("--out-png", type=Path, default=Path("/tmp/head_region_heatmap.png"))
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/head_score_work"))
    parser.add_argument("--ignore-y", type=float, default=0.80, help="Ignore rows below this fraction when solving scale")
    parser.add_argument("--compare", type=Path, default=None, help="Optional previous scorecard JSON for deltas")
    parser.add_argument("--gate-json", action="store_true", help="Fast mode: render front albedo only and print {\"penalty\": float} JSON for fit-views.py --gate-cmd")
    args = parser.parse_args()

    ar = _load_align_renders()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.gate_json:
        _, alb_paths = _render_modes(args.model, ["front"], args.work_dir)
        gate_res = _measure_front_eye_gate(alb_paths["front"], ar)
        penalty = 0.0
        if not gate_res.get("detected"):
            penalty = 2.0
        else:
            for m in gate_res.get("metrics", {}).values():
                excess = max(0.0, abs(float(m["delta"])) - float(m["tol"]))
                if excess > 0.0:
                    penalty += (excess / max(0.01, float(m["tol"]))) ** 2
        print(json.dumps({"penalty": round(float(penalty), 5), "gate": gate_res["gate"], "metrics": gate_res["metrics"]}))
        return 0
    specs = [
        ("front", Path("/tmp/bust_front_ref_cut.png"), Path("/tmp/bust_front_ref_normals.png")),
        ("right", Path("/tmp/bust_right_ref_cut.png"), Path("/tmp/bust_right_ref_normals.png")),
        ("28,6", Path("/tmp/bust_three_quarter_ref_cut.png"), Path("/tmp/bust_three_quarter_ref_normals.png")),
    ]
    views = [s[0] for s in specs]
    ren_paths, alb_paths = _render_modes(args.model, views, args.work_dir)
    eye_gate = _measure_front_eye_gate(alb_paths["front"], ar)

    panel_size = 380
    canvas = Image.new("RGB", (3 * panel_size + 16, len(specs) * panel_size + 16), (210, 210, 210))
    results: dict[str, Any] = {
        "model": str(args.model),
        "ignore_y": args.ignore_y,
        "proportion_gate": eye_gate,
        "views": {},
    }

    prev = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare and args.compare.exists() else None

    for row, (vname, ref_cut, ref_n_path) in enumerate(specs):
        ref_rgba = np.asarray(Image.open(ref_cut).convert("RGBA"), dtype=np.uint8)
        ren_rgba = np.asarray(Image.open(ren_paths[vname]).convert("RGBA"), dtype=np.uint8)
        ref_mask = ar.extract_foreground_mask(ref_rgba, 128)
        ren_mask = ar.extract_foreground_mask(ren_rgba, 128)

        # Mask out the lower bust skirt when solving scale so head scale matches fit-views.py
        ref_ys = np.where(ref_mask.any(axis=1))[0]
        cut_y = int(round(ref_ys[0] + args.ignore_y * (ref_ys[-1] - ref_ys[0])))
        ignore_mask = np.zeros_like(ref_mask, dtype=bool)
        ignore_mask[cut_y:, :] = True
        ref_mask_upper = ref_mask & (~ignore_mask)

        ren_ys = np.where(ren_mask.any(axis=1))[0]
        ren_cut_y = int(round(ren_ys[0] + args.ignore_y * (ren_ys[-1] - ren_ys[0])))
        ren_mask_upper = ren_mask.copy()
        ren_mask_upper[ren_cut_y:, :] = False

        pair = ar.ImagePair(
            name=vname,
            render_path=ren_paths[vname],
            ref_path=ref_cut,
            render_rgba=ren_rgba,
            ref_rgba=ref_rgba,
            render_mask=ren_mask_upper,
            ref_mask=ref_mask_upper,
            ignore_mask=ignore_mask,
        )
        scale = ar.solve_shared_scale([pair], 256, 512)

        ref_n_img = np.asarray(Image.open(ref_n_path).convert("RGB"), dtype=np.uint8)
        if ref_n_img.shape[:2] != ref_mask.shape:
            ref_n_img = np.asarray(
                Image.fromarray(ref_n_img).resize((ref_mask.shape[1], ref_mask.shape[0]), Image.BILINEAR),
                dtype=np.uint8,
            )

        small_ref, rf = ar.downsample_mask(ref_mask, 320)
        small_ref_u, _ = ar.downsample_mask(ref_mask_upper, 320)
        rh, rw = small_ref.shape
        sw = max(1, int(round(ren_mask.shape[1] * scale * rf)))
        sh = max(1, int(round(ren_mask.shape[0] * scale * rf)))
        ren_sm_u = ar.resize_mask(ren_mask_upper, sw, sh)
        ren_sm = ar.resize_mask(ren_mask, sw, sh)
        tx, ty, iou_upper, _ = ar.find_best_translation(small_ref_u, ren_sm_u)

        ref_n_sm = np.asarray(Image.fromarray(ref_n_img).resize((rw, rh), Image.BILINEAR), dtype=np.float32) / 127.5 - 1.0
        ren_n_sm = np.asarray(Image.fromarray(ren_rgba[:, :, :3]).resize((sw, sh), Image.BILINEAR), dtype=np.float32) / 127.5 - 1.0
        ren_n_canvas = np.zeros((rh, rw, 3), dtype=np.float32)
        ren_m_canvas = np.zeros((rh, rw), dtype=bool)
        sx0, sy0 = max(0, -tx), max(0, -ty)
        dx0, dy0 = max(0, tx), max(0, ty)
        cw, ch = min(sw - sx0, rw - dx0), min(sh - sy0, rh - dy0)
        if cw > 0 and ch > 0:
            ren_n_canvas[dy0 : dy0 + ch, dx0 : dx0 + cw] = ren_n_sm[sy0 : sy0 + ch, sx0 : sx0 + cw]
            ren_m_canvas[dy0 : dy0 + ch, dx0 : dx0 + cw] = ren_sm[sy0 : sy0 + ch, sx0 : sx0 + cw] > 0.5

        valid = (small_ref > 0.5) & ren_m_canvas
        rn1 = ref_n_sm / np.maximum(1e-6, np.linalg.norm(ref_n_sm, axis=-1, keepdims=True))
        rn2 = ren_n_canvas / np.maximum(1e-6, np.linalg.norm(ren_n_canvas, axis=-1, keepdims=True))
        err_deg = np.degrees(np.arccos(np.clip((rn1 * rn2).sum(axis=-1), -1.0, 1.0)))

        # Compute per-region stats inside ref foreground bbox on small_ref grid
        s_ys = np.where(small_ref > 0.5)[0]
        s_xs = np.where(small_ref > 0.5)[1]
        bx0, bx1 = int(s_xs.min()), int(s_xs.max())
        by0, by1 = int(s_ys.min()), int(s_ys.max())
        bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)

        regions_out: dict[str, dict[str, float]] = {}
        print(f"\n=== {vname} (scale={scale:.3f}, upper_IoU={iou_upper:.3f}, overall_mean={err_deg[valid].mean():.1f} deg) ===")
        for rname, (rx0, ry0, rx1, ry1) in VIEW_REGIONS[vname].items():
            rmask = np.zeros_like(valid, dtype=bool)
            px0 = bx0 + int(round(rx0 * bw))
            px1 = bx0 + int(round(rx1 * bw))
            py0 = by0 + int(round(ry0 * bh))
            py1 = by0 + int(round(ry1 * bh))
            rmask[py0:py1, px0:px1] = True
            rm = valid & rmask
            if rm.sum() == 0:
                continue
            mean_e = float(err_deg[rm].mean())
            p90_e = float(np.percentile(err_deg[rm], 90))
            regions_out[rname] = {"mean_deg": round(mean_e, 2), "p90_deg": round(p90_e, 2)}
            delta_str = ""
            if prev and vname in prev.get("views", {}) and rname in prev["views"][vname].get("regions", {}):
                d = mean_e - prev["views"][vname]["regions"][rname]["mean_deg"]
                delta_str = f" (delta {d:+.2f} deg)"
            print(f"  {rname:15s}: mean={mean_e:5.1f} deg  p90={p90_e:5.1f} deg{delta_str}")

        results["views"][vname] = {
            "scale": round(float(scale), 4),
            "upper_iou": round(float(iou_upper), 4),
            "mean_deg": round(float(err_deg[valid].mean()), 2),
            "p90_deg": round(float(np.percentile(err_deg[valid], 90)), 2),
            "regions": regions_out,
        }

        vn_vis = ((ren_n_canvas + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        vn_vis[~ren_m_canvas] = [255, 255, 255]
        p1 = _label(_fit_panel(Image.fromarray(ref_n_img), panel_size), f"{vname} ref normals")
        p2 = _label(_fit_panel(Image.fromarray(vn_vis), panel_size), f"{vname} vn (uIoU {iou_upper:.2f})")
        p3 = _label(_fit_panel(_colormap_heat(err_deg, valid), panel_size), f"{vname} err {err_deg[valid].mean():.1f}d")
        for col, panel in enumerate([p1, p2, p3]):
            canvas.paste(panel, (4 + col * (panel_size + 4), 4 + row * (panel_size + 4)))

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    canvas.save(args.out_png)
    print(f"\nSaved scorecard: {args.out_json}")
    print(f"Saved heatmap:   {args.out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

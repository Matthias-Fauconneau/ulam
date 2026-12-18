#!/usr/bin/env python3
"""Render multi-angle lit + normals + clay inspection sheets and optional reference comparisons for .glb models."""

import argparse
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent


def find_glbviewer() -> str:
    """Prefer the workspace release binary if built, otherwise fall back to PATH."""
    local_bin = REPO_ROOT / "glbviewer" / "target" / "release" / "glbviewer"
    if local_bin.is_file() and os.access(local_bin, os.X_OK):
        return str(local_bin)
    return "glbviewer"


def parse_box(spec: str, width: int, height: int) -> tuple[int, int, int, int]:
    """Parse normalized (0..1) or pixel crop box 'x0,y0,x1,y1'."""
    parts = [float(p.strip()) for p in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected 4 comma-separated values for crop box, got: {spec}")
    if all(0.0 <= p <= 1.0 for p in parts):
        x0, y0, x1, y1 = parts
        return (int(x0 * width), int(y0 * height), int(x1 * width), int(y1 * height))
    return tuple(int(p) for p in parts)  # type: ignore[return-value]


def sobel_edges(img: Image.Image, blur_radius: float = 0.0) -> Image.Image:
    """Compute a crisp grayscale Sobel edge map; optional Gaussian blur suppresses fur/texture noise."""
    gray_img = img.convert("L")
    if blur_radius > 0.0:
        gray_img = gray_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    gray = np.asarray(gray_img, dtype=np.float32) / 255.0
    padded = np.pad(gray, 1, mode="edge")
    gx = (
        -padded[:-2, :-2] + padded[:-2, 2:]
        - 2.0 * padded[1:-1, :-2] + 2.0 * padded[1:-1, 2:]
        - padded[2:, :-2] + padded[2:, 2:]
    )
    gy = (
        -padded[:-2, :-2] - 2.0 * padded[:-2, 1:-1] - padded[:-2, 2:]
        + padded[2:, :-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:]
    )
    mag = np.hypot(gx, gy)
    mag = np.clip(mag * (2.6 if blur_radius > 0.0 else 1.8), 0.0, 1.0)
    out = ((1.0 - mag) * 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="L").convert("RGB")


def scaled_render_size(size: str, render_crop: str | None) -> str:
    """Scale glbviewer --size up when --render-crop is normalized so cropped renders stay native-res."""
    if not render_crop:
        return size
    parts = [float(p.strip()) for p in render_crop.split(",")]
    if len(parts) != 4 or not all(0.0 <= p <= 1.0 for p in parts):
        return size
    frac = max(min(parts[2] - parts[0], parts[3] - parts[1]), 0.1)
    scale = min(1.0 / frac, 4.0)
    if "x" in size.lower():
        w_str, h_str = size.lower().split("x", 1)
        if w_str.isdigit() and h_str.isdigit():
            return f"{min(2048, round(int(w_str) * scale))}x{min(2048, round(int(h_str) * scale))}"
    elif size.isdigit():
        return str(min(2048, round(int(size) * scale)))
    return size


def normalize_depth_png(path: Path, crop_box: str | None) -> Image.Image:
    """Load a 16-bit grayscale depth PNG, crop, and stretch foreground [25%, 99%] to match vision-map."""
    raw = Image.open(path)
    if crop_box:
        raw = raw.crop(parse_box(crop_box, raw.width, raw.height))
    arr = np.asarray(raw, dtype=np.float32)
    fg = arr[arr > 0]
    if fg.size > 0:
        lo = float(np.quantile(fg, 0.25))
        hi = float(np.quantile(fg, 0.99))
        norm = np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        norm[arr <= 0] = 0.0
    else:
        norm = np.zeros_like(arr)
    return Image.fromarray((norm * 255.0).astype(np.uint8), mode="L").convert("RGB")


def composite_on_neutral(img: Image.Image, bg: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """Alpha-blend images with transparency onto a solid contrasting background."""
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        base = Image.new("RGBA", rgba.size, (*bg, 255))
        return Image.alpha_composite(base, rgba).convert("RGB")
    return img.convert("RGB")


def add_label(img: Image.Image, text: str) -> Image.Image:
    """Add a small top-left label banner to a panel."""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    draw.rectangle([0, 0, min(out.width, 14 + len(text) * 7), 20], fill=(24, 24, 24))
    draw.text((6, 4), text, fill=(245, 245, 245))
    return out


def load_image_any(path: Path) -> Image.Image:
    """Load standard images via Pillow, or .exr via /opt/ml-venv/bin/python + OpenEXR."""
    if path.suffix.lower() != ".exr":
        return composite_on_neutral(ImageOps.exif_transpose(Image.open(path)))
    ml_py = "/opt/ml-venv/bin/python"
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_png = Path(tmp.name)
    try:
        code = (
            "import OpenEXR, numpy as np; from PIL import Image; "
            f"f = OpenEXR.File({str(path)!r}); "
            "rgb = f.channels()['RGB'].pixels; "
            f"Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)).save({str(tmp_png)!r})"
        )
        res = subprocess.run([ml_py, "-c", code], check=False, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Failed to decode EXR {path} via {ml_py}: {res.stderr}")
        return Image.open(tmp_png).convert("RGB")
    finally:
        tmp_png.unlink(missing_ok=True)


def run_vision_map(
    ref_img: Path,
    out_dir: Path,
    detect: str | None,
) -> tuple[Path, Path]:
    """Run scripts/vision-map.py on an image to produce depth.exr and normals.exr."""
    vision_script = REPO_ROOT / "scripts" / "vision-map.py"
    cmd = [str(vision_script), str(ref_img), "--out-dir", str(out_dir), "--prefix", "ref_vision"]
    if detect:
        cmd.extend(["--detect", detect])
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"vision-map.py failed ({res.returncode}): {res.stderr}")
    return out_dir / "ref_vision_depth.exr", out_dir / "ref_vision_normals.exr"


def run_glbviewer(args_list: list[str]) -> None:
    """Run glbviewer and raise a clear error on failure."""
    cmd = [find_glbviewer(), *args_list]
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"glbviewer failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr}")


def foreground_bbox_mask(arr: np.ndarray, threshold: float, size: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """Extract tight foreground mask and normalized values resized to (size, size)."""
    fg = arr > threshold
    ys, xs = np.where(fg)
    if ys.size == 0:
        empty = np.zeros((size, size), dtype=np.float32)
        return empty > 0.5, empty
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_m = Image.fromarray((fg[y0:y1, x0:x1].astype(np.uint8)) * 255, mode="L").resize(
        (size, size), Image.Resampling.NEAREST
    )
    crop_v = Image.fromarray(
        (np.clip(arr[y0:y1, x0:x1], 0.0, 1.0) * 255.0).astype(np.uint8), mode="L"
    ).resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(crop_m) > 127, np.asarray(crop_v, dtype=np.float32) / 255.0


def score_depth_alignment(ref_mask: np.ndarray, ref_vals: np.ndarray, ren_arr: np.ndarray) -> float:
    """Score foreground IoU + depth correlation between reference and rendered depth."""
    ren_mask, ren_vals = foreground_bbox_mask(ren_arr, threshold=0.0)
    inter = float(np.logical_and(ref_mask, ren_mask).sum())
    union = float(np.logical_or(ref_mask, ren_mask).sum())
    iou = inter / max(union, 1.0)
    both = np.logical_and(ref_mask, ren_mask)
    if int(both.sum()) < 16:
        return iou
    rv = ref_vals[both]
    mv = ren_vals[both]
    if rv.std() < 1e-4 or mv.std() < 1e-4:
        return iou
    corr = float(np.corrcoef(rv, mv)[0, 1])
    if np.isnan(corr):
        corr = 0.0
    return iou * 0.65 + max(0.0, corr) * 0.35


def auto_align_view_or_pose(
    model: Path,
    ref_depth_path: Path | None,
    ref_img: Image.Image,
    init_view: str,
    zoom: str | None,
    target: str | None,
    part: str | None,
    frame_part: str | None,
    hide_part: str | None,
    poses: list[str],
    pose_joint: str | None,
    ortho: bool,
    tmp_dir: Path,
) -> tuple[str, list[str]]:
    """Coarse-to-fine search over (yaw, pitch) using fast depth renders vs. reference mask."""
    if ref_depth_path is not None:
        ref_arr = np.asarray(load_image_any(ref_depth_path).convert("L"), dtype=np.float32) / 255.0
        ref_mask, ref_vals = foreground_bbox_mask(ref_arr, threshold=0.06)
    else:
        gray = np.asarray(ref_img.convert("L"), dtype=np.float32) / 255.0
        ref_mask, ref_vals = foreground_bbox_mask(1.0 - np.abs(gray - gray.mean()), threshold=0.05)

    def parse_yp(spec: str) -> tuple[float, float]:
        if spec == "front":
            return 0.0, 0.0
        if spec == "right":
            return 90.0, 0.0
        if spec == "left":
            return -90.0, 0.0
        if spec == "back":
            return 180.0, 0.0
        parts = [float(x.strip()) for x in spec.split(",")]
        return parts[0], (parts[1] if len(parts) > 1 else 0.0)

    base_yaw, base_pitch = parse_yp(init_view) if pose_joint is None else (0.0, 0.0)
    probe_path = tmp_dir / "align_probe.png"

    def eval_yp(yaw: float, pitch: float) -> float:
        cur_view = init_view if pose_joint else f"{yaw:.1f},{pitch:.1f}"
        cur_poses = [*poses, f"{pose_joint}={yaw:.1f},{pitch:.1f}"] if pose_joint else poses
        cmd = ["--view", cur_view, "--size", "160x160", "--mode", "depth", "-f", "--output", str(probe_path)]
        if zoom:
            cmd.extend(["--zoom", zoom])
        if target:
            cmd.extend(["--target", target])
        if part:
            cmd.extend(["--part", part])
        if frame_part:
            cmd.extend(["--frame-part", frame_part])
        if hide_part:
            cmd.extend(["--hide-part", hide_part])
        for p in cur_poses:
            cmd.extend(["--pose", p])
        if ortho:
            cmd.append("--ortho")
        cmd.append(str(model))
        run_glbviewer(cmd)
        ren_arr = np.asarray(Image.open(probe_path), dtype=np.float32)
        return score_depth_alignment(ref_mask, ref_vals, ren_arr)

    best_yaw, best_pitch = base_yaw, base_pitch
    best_score = -1.0
    for dy in (-32.0, -16.0, 0.0, 16.0, 32.0):
        for dp in (-12.0, 0.0, 12.0):
            s = eval_yp(base_yaw + dy, base_pitch + dp)
            if s > best_score:
                best_score, best_yaw, best_pitch = s, base_yaw + dy, base_pitch + dp
    for step in (8.0, 4.0):
        cy, cp = best_yaw, best_pitch
        for dy in (-step, 0.0, step):
            for dp in (-step, 0.0, step):
                if dy == 0.0 and dp == 0.0:
                    continue
                s = eval_yp(cy + dy, cp + dp)
                if s > best_score:
                    best_score, best_yaw, best_pitch = s, cy + dy, cp + dp

    if pose_joint:
        aligned_poses = [*poses, f"{pose_joint}={best_yaw:.1f},{best_pitch:.1f}"]
        print(f"Auto-aligned pose {pose_joint}={best_yaw:.1f},{best_pitch:.1f} (score={best_score:.3f})")
        return init_view, aligned_poses
    print(f"Auto-aligned view {best_yaw:.1f},{best_pitch:.1f} (score={best_score:.3f})")
    return f"{best_yaw:.1f},{best_pitch:.1f}", poses


def load_pose_file(path: Path) -> tuple[str | None, str | None, list[str]]:
    """Parse --view, --fov, and --pose flags from a cached .pose file."""
    tokens = shlex.split(path.read_text())
    view: str | None = None
    fov: str | None = None
    poses: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--view" and i + 1 < len(tokens):
            view = tokens[i + 1]
            i += 2
        elif tok == "--fov" and i + 1 < len(tokens):
            fov = tokens[i + 1]
            i += 2
        elif tok == "--pose" and i + 1 < len(tokens):
            poses.append(tokens[i + 1])
            i += 2
        else:
            i += 1
    return view, fov, poses


def build_reference_comparison(
    model: Path,
    ref_path: Path,
    out_path: Path,
    view: str,
    fov: str | None,
    zoom: str | None,
    target: str | None,
    part: str | None,
    frame_part: str | None,
    hide_part: str | None,
    poses: list[str],
    ref_crop: str | None,
    render_crop: str | None,
    ref_edge_blur: float,
    ref_normals: Path | None,
    ref_depth: Path | None,
    vision_map: bool,
    vision_detect: str | None,
    auto_align: bool,
    auto_pose_joint: str | None,
    size: str,
    ortho: bool,
) -> None:
    """Create a comparison strip: reference, lit, clay, normals, and macro-edge contours."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        lit_path = tmp_dir / "lit.png"
        clay_path = tmp_dir / "clay.png"
        norm_path = tmp_dir / "normals.png"
        depth_path = tmp_dir / "depth.png"

        common = ["--view", view, "--size", scaled_render_size(size, render_crop), "-f"]
        if fov:
            common.extend(["--fov", fov])
        if zoom:
            common.extend(["--zoom", zoom])
        if target:
            common.extend(["--target", target])
        if part:
            common.extend(["--part", part])
        if frame_part:
            common.extend(["--frame-part", frame_part])
        if hide_part:
            common.extend(["--hide-part", hide_part])
        for p in poses:
            common.extend(["--pose", p])
        if ortho:
            common.append("--ortho")

        run_glbviewer([*common, "--mode", "lit", "--output", str(lit_path), str(model)])
        run_glbviewer([*common, "--mode", "clay", "--output", str(clay_path), str(model)])
        run_glbviewer([*common, "--mode", "view-normals", "--output", str(norm_path), str(model)])
        run_glbviewer([*common, "--mode", "depth", "--output", str(depth_path), str(model)])

        ref_img = composite_on_neutral(ImageOps.exif_transpose(Image.open(ref_path)))
        if ref_crop:
            ref_img = ref_img.crop(parse_box(ref_crop, ref_img.width, ref_img.height))

        if vision_map and (ref_normals is None or ref_depth is None):
            cropped_ref_path = tmp_dir / "ref_cropped.png"
            ref_img.save(cropped_ref_path)
            gen_depth, gen_normals = run_vision_map(cropped_ref_path, tmp_dir, vision_detect)
            ref_depth = ref_depth or gen_depth
            ref_normals = ref_normals or gen_normals

        if auto_align:
            view, poses = auto_align_view_or_pose(
                model=model,
                ref_depth_path=ref_depth,
                ref_img=ref_img,
                init_view=view,
                zoom=zoom,
                target=target,
                part=part,
                frame_part=frame_part,
                hide_part=hide_part,
                poses=poses,
                pose_joint=auto_pose_joint,
                ortho=ortho,
                tmp_dir=tmp_dir,
            )

        common = ["--view", view, "--size", scaled_render_size(size, render_crop), "-f"]

        def load_render(path: Path) -> Image.Image:
            im = composite_on_neutral(Image.open(path))
            if render_crop:
                im = im.crop(parse_box(render_crop, im.width, im.height))
            return im

        lit_img = load_render(lit_path)
        clay_img = load_render(clay_path)
        norm_img = load_render(norm_path)
        depth_img = normalize_depth_png(depth_path, render_crop)
        edge_ref = sobel_edges(ref_img, blur_radius=ref_edge_blur)
        edge_clay = sobel_edges(clay_img, blur_radius=0.0)

        rows: list[list[tuple[str, Image.Image]]] = [
            [("reference", ref_img), ("lit", lit_img), ("clay", clay_img)],
        ]
        if ref_depth:
            rd_img = load_image_any(ref_depth)
            if ref_crop and not vision_map:
                rd_img = rd_img.crop(parse_box(ref_crop, rd_img.width, rd_img.height))
            rows.append([("ref depth", rd_img), ("depth", depth_img)])
        else:
            rows.append([("depth", depth_img)])

        if ref_normals:
            rn_img = load_image_any(ref_normals)
            if ref_crop and not vision_map:
                rn_img = rn_img.crop(parse_box(ref_crop, rn_img.width, rn_img.height))
            rows.append([("ref normals", rn_img), ("normals", norm_img)])
        else:
            rows.append([("normals", norm_img)])

        rows.append([("ref edges", edge_ref), ("clay edges", edge_clay)])

        target_h = lit_img.height
        pad = 8
        rendered_rows: list[list[Image.Image]] = []
        for row in rows:
            rendered_row: list[Image.Image] = []
            for label, im in row:
                scaled_w = max(1, round(im.width * (target_h / im.height)))
                resized = im.resize((scaled_w, target_h), Image.Resampling.LANCZOS)
                rendered_row.append(add_label(resized, label))
            rendered_rows.append(rendered_row)

        total_w = max(sum(p.width for p in r) + pad * (len(r) + 1) for r in rendered_rows)
        total_h = len(rendered_rows) * target_h + pad * (len(rendered_rows) + 1)
        canvas = Image.new("RGB", (total_w, total_h), (210, 210, 210))
        y = pad
        for r in rendered_rows:
            x = pad
            for panel in r:
                canvas.paste(panel, (x, y))
                x += panel.width + pad
            y += target_h + pad
        canvas.save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Path to .glb or .gltf model")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output PNG path")
    parser.add_argument(
        "--views",
        default="front;25,10;right",
        help="Semicolon-separated views for contact sheet (default: 'front;25,10;right')",
    )
    parser.add_argument(
        "--modes",
        default="lit,normals,clay",
        help="Comma-separated glbviewer modes for contact sheet (default: lit,normals,clay)",
    )
    parser.add_argument("--size", default="512x384", help="Per-tile size passed to glbviewer")
    parser.add_argument("--fov", help="Optional vertical FOV in degrees passed to glbviewer")
    parser.add_argument("--zoom", help="Optional zoom factor passed to glbviewer")
    parser.add_argument("--target", help="Optional X,Y,Z focus point passed to glbviewer")
    parser.add_argument("--part", help="Optional part name(s) passed to glbviewer --part")
    parser.add_argument("--frame-part", help="Optional part name(s) to frame without highlighting via --frame-part")
    parser.add_argument("--hide-part", help="Optional part name(s) to hide via glbviewer --hide-part")
    parser.add_argument("--pose", action="append", default=[], help="Rigging pose JOINT=YAW,PITCH[,ROLL] (repeatable)")
    parser.add_argument("--pose-file", type=Path, help="Optional .pose file from align-glb (--view, --fov, --pose)")
    parser.add_argument("--ortho", action="store_true", help="Use orthographic projection")
    parser.add_argument("--wireframe", action="store_true", help="Enable wireframe overlay")
    parser.add_argument("--ref", type=Path, help="Reference image for side-by-side comparison")
    parser.add_argument("--ref-view", help="Camera view matching --ref (default: from --pose-file or 25,10)")
    parser.add_argument(
        "--ref-crop",
        help="Optional crop box 'x0,y0,x1,y1' (0..1 normalized or pixels) for --ref",
    )
    parser.add_argument(
        "--render-crop",
        help="Optional crop box 'x0,y0,x1,y1' (0..1 normalized or pixels) for comparison renders",
    )
    parser.add_argument(
        "--ref-edge-blur",
        type=float,
        default=2.0,
        help="Gaussian blur radius before reference Sobel edges (default: 2.0)",
    )
    parser.add_argument(
        "--ref-normals",
        type=Path,
        help="Optional precomputed reference normal image (.png or .exr) to include in comparison",
    )
    parser.add_argument(
        "--ref-depth",
        type=Path,
        help="Optional precomputed reference depth image (.png or .exr) to include in comparison",
    )
    parser.add_argument(
        "--vision-map",
        action="store_true",
        help="Run scripts/vision-map.py on the (cropped) --ref to generate ref depth + normals",
    )
    parser.add_argument(
        "--vision-detect",
        help="Optional zero-shot detection prompt passed to vision-map.py --detect",
    )
    parser.add_argument(
        "--auto-align",
        action="store_true",
        help="Coarse-to-fine search over view (or --auto-pose-joint) to match reference silhouette/depth",
    )
    parser.add_argument(
        "--auto-pose-joint",
        help="Joint name to optimize during --auto-align (e.g. 'head') instead of camera view",
    )
    args = parser.parse_args()

    pf_view, pf_fov, pf_poses = load_pose_file(args.pose_file) if args.pose_file else (None, None, [])
    fov = args.fov or pf_fov
    ref_view = args.ref_view or pf_view or "25,10"
    poses = [*pf_poses, *args.pose]

    views = [v.strip() for v in args.views.split(";") if v.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    cmd = ["--sheet", "--size", args.size, "-f", "--output", str(args.output)]
    for m in modes:
        cmd.extend(["--mode", m])
    for v in views:
        cmd.extend(["--view", v])
    if fov:
        cmd.extend(["--fov", fov])
    if args.zoom:
        cmd.extend(["--zoom", args.zoom])
    if args.target:
        cmd.extend(["--target", args.target])
    if args.part:
        cmd.extend(["--part", args.part])
    if args.frame_part:
        cmd.extend(["--frame-part", args.frame_part])
    if args.hide_part:
        cmd.extend(["--hide-part", args.hide_part])
    for p in poses:
        cmd.extend(["--pose", p])
    if args.ortho:
        cmd.append("--ortho")
    if args.wireframe:
        cmd.append("--wireframe")
    cmd.append(str(args.model))

    run_glbviewer(cmd)
    print(f"Wrote sheet: {args.output}")

    if args.ref:
        cmp_out = args.output.with_name(f"{args.output.stem}_compare{args.output.suffix}")
        build_reference_comparison(
            model=args.model,
            ref_path=args.ref,
            out_path=cmp_out,
            view=ref_view,
            fov=fov,
            zoom=args.zoom,
            target=args.target,
            part=args.part,
            frame_part=args.frame_part,
            hide_part=args.hide_part,
            poses=poses,
            ref_crop=args.ref_crop,
            render_crop=args.render_crop,
            ref_edge_blur=args.ref_edge_blur,
            ref_normals=args.ref_normals,
            ref_depth=args.ref_depth,
            vision_map=args.vision_map,
            vision_detect=args.vision_detect,
            auto_align=args.auto_align,
            auto_pose_joint=args.auto_pose_joint,
            size=args.size,
            ortho=args.ortho,
        )
        print(f"Wrote comparison: {cmp_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

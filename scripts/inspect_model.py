#!/usr/bin/env python3
"""Render multi-angle lit + normals + clay inspection sheets and optional reference comparisons for .glb models."""

import argparse
import os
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


def composite_on_neutral(img: Image.Image, bg: tuple[int, int, int] = (235, 235, 235)) -> Image.Image:
    """Composite RGBA render onto a neutral background so silhouettes stay clear."""
    if img.mode != "RGBA":
        return img.convert("RGB")
    base = Image.new("RGB", img.size, bg)
    base.paste(img, mask=img.split()[3])
    return base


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
        return ImageOps.exif_transpose(Image.open(path)).convert("RGB")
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


def build_reference_comparison(
    model: Path,
    ref_path: Path,
    out_path: Path,
    view: str,
    zoom: str | None,
    target: str | None,
    part: str | None,
    hide_part: str | None,
    ref_crop: str | None,
    render_crop: str | None,
    ref_edge_blur: float,
    ref_normals: Path | None,
    ref_depth: Path | None,
    vision_map: bool,
    vision_detect: str | None,
    size: str,
    ortho: bool,
) -> None:
    """Create a comparison strip: reference, lit, clay, normals, and macro-edge contours."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        lit_path = tmp_dir / "lit.png"
        clay_path = tmp_dir / "clay.png"
        norm_path = tmp_dir / "normals.png"

        common = ["--view", view, "--size", size, "-f"]
        if zoom:
            common.extend(["--zoom", zoom])
        if target:
            common.extend(["--target", target])
        if part:
            common.extend(["--part", part])
        if hide_part:
            common.extend(["--hide-part", hide_part])
        if ortho:
            common.append("--ortho")

        run_glbviewer([*common, "--mode", "lit", "--output", str(lit_path), str(model)])
        run_glbviewer([*common, "--mode", "clay", "--output", str(clay_path), str(model)])
        run_glbviewer([*common, "--mode", "normals", "--output", str(norm_path), str(model)])

        ref_img = ImageOps.exif_transpose(Image.open(ref_path)).convert("RGB")
        if ref_crop:
            ref_img = ref_img.crop(parse_box(ref_crop, ref_img.width, ref_img.height))

        if vision_map and (ref_normals is None or ref_depth is None):
            cropped_ref_path = tmp_dir / "ref_cropped.png"
            ref_img.save(cropped_ref_path)
            gen_depth, gen_normals = run_vision_map(cropped_ref_path, tmp_dir, vision_detect)
            ref_depth = ref_depth or gen_depth
            ref_normals = ref_normals or gen_normals

        def load_render(path: Path) -> Image.Image:
            im = composite_on_neutral(Image.open(path))
            if render_crop:
                im = im.crop(parse_box(render_crop, im.width, im.height))
            return im

        lit_img = load_render(lit_path)
        clay_img = load_render(clay_path)
        norm_img = load_render(norm_path)
        edge_ref = sobel_edges(ref_img, blur_radius=ref_edge_blur)
        edge_clay = sobel_edges(clay_img, blur_radius=0.0)

        panel_specs: list[tuple[str, Image.Image]] = [("reference", ref_img)]
        for label, map_path in [("ref depth", ref_depth), ("ref normals", ref_normals)]:
            if map_path:
                map_img = load_image_any(map_path)
                if ref_crop and not vision_map:
                    map_img = map_img.crop(parse_box(ref_crop, map_img.width, map_img.height))
                panel_specs.append((label, map_img))
        panel_specs.extend(
            [
                ("lit", lit_img),
                ("clay", clay_img),
                ("normals", norm_img),
                ("ref edges", edge_ref),
                ("clay edges", edge_clay),
            ]
        )

        target_h = max(360, lit_img.height)
        panels = []
        for label, im in panel_specs:
            scaled_w = max(1, round(im.width * (target_h / im.height)))
            resized = im.resize((scaled_w, target_h), Image.Resampling.LANCZOS)
            panels.append(add_label(resized, label))

        pad = 8
        total_w = sum(p.width for p in panels) + pad * (len(panels) + 1)
        canvas = Image.new("RGB", (total_w, target_h + 2 * pad), (210, 210, 210))
        x = pad
        for panel in panels:
            canvas.paste(panel, (x, pad))
            x += panel.width + pad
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
    parser.add_argument("--zoom", help="Optional zoom factor passed to glbviewer")
    parser.add_argument("--target", help="Optional X,Y,Z focus point passed to glbviewer")
    parser.add_argument("--part", help="Optional part name(s) passed to glbviewer --part")
    parser.add_argument("--hide-part", help="Optional part name(s) to hide via glbviewer --hide-part")
    parser.add_argument("--ortho", action="store_true", help="Use orthographic projection")
    parser.add_argument("--wireframe", action="store_true", help="Enable wireframe overlay")
    parser.add_argument("--ref", type=Path, help="Reference image for side-by-side comparison")
    parser.add_argument("--ref-view", default="25,10", help="Camera view matching --ref (default: 25,10)")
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
    args = parser.parse_args()

    views = [v.strip() for v in args.views.split(";") if v.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    cmd = ["--sheet", "--size", args.size, "-f", "--output", str(args.output)]
    for m in modes:
        cmd.extend(["--mode", m])
    for v in views:
        cmd.extend(["--view", v])
    if args.zoom:
        cmd.extend(["--zoom", args.zoom])
    if args.target:
        cmd.extend(["--target", args.target])
    if args.part:
        cmd.extend(["--part", args.part])
    if args.hide_part:
        cmd.extend(["--hide-part", args.hide_part])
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
            view=args.ref_view,
            zoom=args.zoom,
            target=args.target,
            part=args.part,
            hide_part=args.hide_part,
            ref_crop=args.ref_crop,
            render_crop=args.render_crop,
            ref_edge_blur=args.ref_edge_blur,
            ref_normals=args.ref_normals,
            ref_depth=args.ref_depth,
            vision_map=args.vision_map,
            vision_detect=args.vision_detect,
            size=args.size,
            ortho=args.ortho,
        )
        print(f"Wrote comparison: {cmp_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

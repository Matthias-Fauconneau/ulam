#!/usr/bin/env python3
"""Render multi-angle lit + normals + clay inspection sheets and optional reference comparisons for .glb models."""

import argparse
import hashlib
import json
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


def edge_overlay(ref_img: Image.Image, clay_img: Image.Image, blur_radius: float = 2.0) -> Image.Image:
    """Overlay reference macro edges (cyan) and rendered clay edges (red) on dimmed reference."""
    w, h = clay_img.size
    ref_resized = ref_img.resize((w, h), Image.Resampling.LANCZOS)
    ref_edge = 1.0 - (np.asarray(sobel_edges(ref_resized, blur_radius=blur_radius).convert("L"), dtype=np.float32) / 255.0)
    clay_edge = 1.0 - (np.asarray(sobel_edges(clay_img, blur_radius=0.0).convert("L"), dtype=np.float32) / 255.0)

    base = np.asarray(ref_resized, dtype=np.float32) * 0.42 + 255.0 * 0.58
    # Tint reference contour cyan (0, 210, 235) and clay contour red (235, 45, 45)
    out = base.copy()
    ref_w = np.clip(ref_edge * 1.4, 0.0, 1.0)[..., None]
    clay_w = np.clip(clay_edge * 1.4, 0.0, 1.0)[..., None]
    out = out * (1.0 - ref_w) + np.array([0.0, 210.0, 235.0], dtype=np.float32) * ref_w
    out = out * (1.0 - clay_w) + np.array([235.0, 45.0, 45.0], dtype=np.float32) * clay_w
    return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8), mode="RGB")


def foreground_palette_bar(img: Image.Image, width: int, height: int, bins: int = 5) -> Image.Image:
    """Render a horizontal swatch strip of foreground luminance-quantile RGB colors."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    # Exclude near-white background pixels introduced by compositing transparency
    fg_mask = np.any(arr < 248.0, axis=-1)
    pixels = arr[fg_mask]
    bar = Image.new("RGB", (width, height), (210, 210, 210))
    draw = ImageDraw.Draw(bar)
    if pixels.shape[0] < bins:
        return bar
    lum = 0.2126 * pixels[:, 0] + 0.7152 * pixels[:, 1] + 0.0722 * pixels[:, 2]
    edges = np.quantile(lum, np.linspace(0.0, 1.0, bins + 1))
    slot_w = width / bins
    for i in range(bins):
        lo = edges[i]
        hi = edges[i + 1]
        if i == bins - 1:
            sel = (lum >= lo) & (lum <= hi)
        else:
            sel = (lum >= lo) & (lum < hi)
        rgb = pixels[sel].mean(axis=0) if np.any(sel) else pixels.mean(axis=0)
        color = tuple(int(np.clip(round(c), 0, 255)) for c in rgb)
        x0 = round(i * slot_w)
        x1 = round((i + 1) * slot_w)
        draw.rectangle([x0, 0, x1, height], fill=color)
    return bar


def palette_comparison_panel(ref_img: Image.Image, lit_img: Image.Image, width: int, height: int) -> Image.Image:
    """Stack reference (top) and rendered lit (bottom) foreground color swatch bars."""
    panel = Image.new("RGB", (width, height), (24, 24, 24))
    label_h = 20
    half_h = max(1, (height - label_h * 2) // 2)
    ref_bar = foreground_palette_bar(ref_img, width, half_h)
    lit_bar = foreground_palette_bar(lit_img, width, height - label_h * 2 - half_h)
    draw = ImageDraw.Draw(panel)
    panel.paste(ref_bar, (0, label_h))
    draw.text((6, 4), "ref palette (dark -> light)", fill=(245, 245, 245))
    y_lit = label_h + half_h
    panel.paste(lit_bar, (0, y_lit + label_h))
    draw.text((6, y_lit + 4), "lit palette (dark -> light)", fill=(245, 245, 245))
    return panel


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


def crop_cache_path(
    image_path: Path,
    prompt: str,
    keep: list[str],
    pad: float,
    threshold: float,
) -> Path:
    """Compute a content-addressed JSON cache path for a crop.rs invocation."""
    hasher = hashlib.sha256()
    hasher.update(image_path.read_bytes())
    key_meta = json.dumps(
        {
            "prompt": prompt,
            "keep": sorted(k.lower() for k in keep),
            "pad": round(pad, 6),
            "threshold": round(threshold, 6),
        },
        sort_keys=True,
    )
    hasher.update(key_meta.encode("utf-8"))
    digest = hasher.hexdigest()[:24]
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "ulam" / "crop-cache" / f"{digest}.json"


def render_bbox_cache_path(
    model_path: Path,
    ref_view: str | None,
    fov: float | None,
    poses: list[str],
    size: str,
    ortho: bool,
    prompt: str,
    keep: list[str],
    pad: float,
    threshold: float,
) -> Path:
    """Compute a stable JSON cache path for reusing a render bbox across model iterations."""
    key_meta = json.dumps(
        {
            "model": str(model_path.resolve()),
            "ref_view": ref_view,
            "fov": fov,
            "poses": poses,
            "size": size,
            "ortho": ortho,
            "prompt": prompt,
            "keep": sorted(k.lower() for k in keep),
            "pad": round(pad, 6),
            "threshold": round(threshold, 6),
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(key_meta.encode("utf-8")).hexdigest()[:24]
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "ulam" / "crop-cache" / f"render-bbox-{digest}.json"


def run_crop_rs(
    image_path: Path,
    prompt: str,
    keep: list[str],
    pad: float,
    threshold: float,
    tmp_dir: Path,
) -> tuple[str | None, list[tuple[float, float, float, float, float, str]]]:
    """Run scripts/crop.rs --union (with content-addressed caching) and return (union_box, detections)."""
    cache_file = crop_cache_path(image_path, prompt, keep, pad, threshold)
    if cache_file.is_file():
        try:
            data = json.loads(cache_file.read_text())
            dets = [tuple(d) for d in data.get("detections", [])]
            return data.get("union_box"), dets  # type: ignore[return-value]
        except (OSError, ValueError, TypeError):
            pass

    crop_script = REPO_ROOT / "scripts" / "crop.rs"
    out_png = tmp_dir / f"{image_path.stem}_union.png"
    cmd = [
        "cargo",
        "-Zscript",
        "--offline",
        str(crop_script),
        "--union",
        "--pad",
        str(pad),
        "--threshold",
        str(threshold),
    ]
    for label in keep:
        cmd.extend(["--keep", label])
    cmd.extend([prompt, str(image_path), str(out_png)])
    env = os.environ.copy()
    env.setdefault("CARGO_TARGET_DIR", str(REPO_ROOT / "target" / "crop"))
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        print(
            f"WARNING: crop.rs failed on {image_path} (exit {result.returncode}): {result.stderr.strip()}",
            file=sys.stderr,
        )
        return None, []
    detections: list[tuple[float, float, float, float, float, str]] = []
    union_box: str | None = None
    for line in result.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 6:
            try:
                detections.append(
                    (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]), parts[5])
                )
            except ValueError:
                pass
        elif len(parts) == 7 and parts[6] == "union":
            union_box = f"{parts[1]},{parts[2]},{parts[3]},{parts[4]}"

    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps({"union_box": union_box, "detections": detections})
        )
    except OSError:
        pass
    return union_box, detections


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
    crop_prompt: str | None,
    crop_keep: list[str],
    crop_pad: float,
    crop_threshold: float,
    ref_edge_blur: float,
    ref_normals: Path | None,
    ref_depth: Path | None,
    vision_map: bool,
    vision_detect: str | None,
    size: str,
    ortho: bool,
    ref_lit_only: bool = False,
    skip_render_bbox: bool = False,
) -> None:
    """Create a comparison strip: reference, lit (and optionally clay, normals, depth, overlay, palette)."""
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
        if not ref_lit_only:
            run_glbviewer([*common, "--mode", "clay", "--output", str(clay_path), str(model)])
            run_glbviewer([*common, "--mode", "view-normals", "--output", str(norm_path), str(model)])
            run_glbviewer([*common, "--mode", "depth", "--output", str(depth_path), str(model)])

        if crop_prompt:
            if not ref_crop:
                found_ref, ref_dets = run_crop_rs(
                    ref_path, crop_prompt, crop_keep, crop_pad, crop_threshold, tmp_dir
                )
                if found_ref:
                    ref_crop = found_ref
                    print(f"Auto ref-crop ({len(ref_dets)} dets): {ref_crop}")
                else:
                    print(f"WARNING: --crop-prompt found no reference detections on {ref_path}", file=sys.stderr)
            if not render_crop:
                bbox_cache = render_bbox_cache_path(
                    model, view, fov, poses, size, ortho, crop_prompt, crop_keep, crop_pad, crop_threshold
                )
                if skip_render_bbox:
                    if bbox_cache.is_file():
                        try:
                            cached = json.loads(bbox_cache.read_text())
                            found_cached = cached.get("render_crop")
                            if found_cached:
                                render_crop = found_cached
                                print(f"Cached render-crop (skipped recompute): {render_crop}")
                        except (OSError, ValueError, TypeError):
                            pass
                    if not render_crop:
                        print(
                            "WARNING: --skip-render-bbox requested, but no cached render bbox exists for this view/prompt",
                            file=sys.stderr,
                        )
                else:
                    found_render, render_dets = run_crop_rs(
                        lit_path, crop_prompt, crop_keep, crop_pad, crop_threshold, tmp_dir
                    )
                    if found_render:
                        render_crop = found_render
                        print(f"Auto render-crop ({len(render_dets)} dets): {render_crop}")
                        try:
                            bbox_cache.parent.mkdir(parents=True, exist_ok=True)
                            bbox_cache.write_text(json.dumps({"render_crop": render_crop}))
                        except OSError:
                            pass
                    else:
                        print(f"WARNING: --crop-prompt found no render detections on {lit_path}", file=sys.stderr)

        ref_img = composite_on_neutral(ImageOps.exif_transpose(Image.open(ref_path)))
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
        if ref_lit_only:
            rows: list[list[tuple[str, Image.Image]]] = [
                [("reference", ref_img), ("lit", lit_img)],
            ]
        else:
            clay_img = load_render(clay_path)
            norm_img = load_render(norm_path)
            depth_img = normalize_depth_png(depth_path, render_crop)
            edge_ref = sobel_edges(ref_img, blur_radius=ref_edge_blur)
            edge_clay = sobel_edges(clay_img, blur_radius=0.0)
            overlay_img = edge_overlay(ref_img, clay_img, blur_radius=ref_edge_blur)
            palette_img = palette_comparison_panel(ref_img, lit_img, lit_img.width, lit_img.height)

            rows = [
                [("reference", ref_img), ("lit", lit_img), ("clay", clay_img)],
            ]
            if ref_depth or ref_normals:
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
                rows.append([("ref edges", edge_ref), ("clay edges", edge_clay), ("overlay (ref=cyan, clay=red)", overlay_img)])
                rows.append([("", palette_img)])
            else:
                rows.append([("depth", depth_img), ("normals", norm_img), ("", palette_img)])
                rows.append([("ref edges", edge_ref), ("clay edges", edge_clay), ("overlay (ref=cyan, clay=red)", overlay_img)])

        target_h = min(ref_img.height, lit_img.height) if ref_lit_only else lit_img.height
        pad = 8
        rendered_rows: list[list[Image.Image]] = []
        for row in rows:
            rendered_row: list[Image.Image] = []
            for label, im in row:
                if im.height == target_h:
                    resized = im
                else:
                    scaled_w = max(1, round(im.width * (target_h / im.height)))
                    resized = im.resize((scaled_w, target_h), Image.Resampling.LANCZOS)
                rendered_row.append(add_label(resized, label) if label else resized)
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


def compare_previous_image(prev_path: Path, curr_path: Path) -> None:
    """Compute pixel diff against a previous render and warn when the change is negligible."""
    if not prev_path.is_file():
        print(f"WARNING: --prev file not found: {prev_path}", file=sys.stderr)
        return
    prev_img = composite_on_neutral(Image.open(prev_path))
    curr_img = composite_on_neutral(Image.open(curr_path))
    if prev_img.size != curr_img.size:
        prev_img = prev_img.resize(curr_img.size, Image.Resampling.LANCZOS)
    pa = np.asarray(prev_img, dtype=np.float32)
    ca = np.asarray(curr_img, dtype=np.float32)
    diff = np.abs(ca - pa)
    mean_diff = float(diff.mean())
    changed_pct = float((diff.max(axis=-1) > 4.0).mean() * 100.0)
    print(f"Diff vs {prev_path}: mean_abs={mean_diff:.2f}/255, changed={changed_pct:.2f}%")
    if changed_pct < 1.0:
        print(
            f"WARNING: only {changed_pct:.2f}% of pixels changed vs {prev_path} — verify the edit actually took effect!",
            file=sys.stderr,
        )
    diff_vis = np.clip(diff * 4.0, 0.0, 255.0).astype(np.uint8)
    diff_out = curr_path.with_name(f"{curr_path.stem}_diff{curr_path.suffix}")
    Image.fromarray(diff_vis, mode="RGB").save(diff_out)
    print(f"Wrote diff: {diff_out}")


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
        "--crop-prompt",
        help="Run scripts/crop.rs --union on both --ref and lit render for symmetric landmark framing",
    )
    parser.add_argument(
        "--crop-keep",
        action="append",
        default=[],
        help="Repeatable label filter passed as --keep to scripts/crop.rs (with --crop-prompt)",
    )
    parser.add_argument(
        "--crop-pad",
        type=float,
        default=0.35,
        help="Padding fraction passed as --pad to scripts/crop.rs (default: 0.35)",
    )
    parser.add_argument(
        "--crop-threshold",
        type=float,
        default=0.15,
        help="Confidence threshold passed as --threshold to scripts/crop.rs (default: 0.15)",
    )
    parser.add_argument(
        "--skip-render-bbox",
        action="store_true",
        help="Skip running crop.rs on the render; reuse the last cached render bbox for this model/view/prompt (or --render-crop if given)",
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
        "--ref-lit-only",
        action="store_true",
        help="Output only the side-by-side reference vs lit panel (skips clay, normals, depth, edges, palette)",
    )
    parser.add_argument(
        "--no-sheet",
        action="store_true",
        help="Skip rendering the multi-view contact sheet (useful when only generating --ref comparison)",
    )
    parser.add_argument(
        "--prev",
        type=Path,
        help="Previous render image for before/after pixel diff and near-zero-change warning",
    )
    args = parser.parse_args()

    pf_view, pf_fov, pf_poses = load_pose_file(args.pose_file) if args.pose_file else (None, None, [])
    fov = args.fov or pf_fov
    ref_view = args.ref_view or pf_view or "25,10"
    poses = [*pf_poses, *args.pose]

    if not args.no_sheet:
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
        cmp_out = args.output if args.no_sheet else args.output.with_name(f"{args.output.stem}_compare{args.output.suffix}")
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
            crop_prompt=args.crop_prompt,
            crop_keep=args.crop_keep,
            crop_pad=args.crop_pad,
            crop_threshold=args.crop_threshold,
            ref_edge_blur=args.ref_edge_blur,
            ref_normals=args.ref_normals,
            ref_depth=args.ref_depth,
            vision_map=args.vision_map,
            vision_detect=args.vision_detect,
            size=args.size,
            ortho=args.ortho,
            ref_lit_only=args.ref_lit_only,
            skip_render_bbox=args.skip_render_bbox,
        )
        print(f"Wrote comparison: {cmp_out}")
    elif args.no_sheet:
        print("Error: --no-sheet requires --ref", file=sys.stderr)
        return 2

    if args.prev:
        compare_previous_image(args.prev, args.output)

    return 0


if __name__ == "__main__":
    sys.exit(main())

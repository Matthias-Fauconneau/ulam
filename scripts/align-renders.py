#!/usr/bin/env python3
"""Rescale and translate render PNGs to match reference PNGs using a single
shared uniform scale across all pairs, and output a visual diff for each pair.

Usage examples:
  scripts/align-renders.py examples/armor_{back,front,right}.png
  scripts/align-renders.py --pair examples/armor_front.png examples/armor_front_ref.png
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, binary_fill_holes
from scipy.signal import fftconvolve


@dataclass
class ImagePair:
    name: str
    render_path: Path
    ref_path: Path
    render_rgba: np.ndarray
    ref_rgba: np.ndarray
    render_mask: np.ndarray
    ref_mask: np.ndarray
    ignore_mask: np.ndarray | None = None


@dataclass
class AlignmentResult:
    pair: ImagePair
    scale: float
    translate_x: int
    translate_y: int
    iou: float
    ref_only_fraction: float
    render_only_fraction: float


def extract_foreground_mask(rgba: np.ndarray, alpha_threshold: int) -> np.ndarray:
    """Extract a boolean foreground mask from an RGBA image.

    Uses the alpha channel when present and non-opaque; otherwise falls back to
    color distance from the median border pixel color.
    """
    alpha = rgba[..., 3]
    if int(alpha.min()) < 250:
        return alpha > alpha_threshold

    rgb = rgba[..., :3].astype(np.float32)
    border = np.concatenate(
        [rgb[0, :, :], rgb[-1, :, :], rgb[:, 0, :], rgb[:, -1, :]], axis=0
    )
    background = np.median(border, axis=0)
    distance = np.linalg.norm(rgb - background, axis=-1)
    return distance > 18.0


def downsample_mask(mask: np.ndarray, max_dimension: int) -> tuple[np.ndarray, float]:
    """Downsample a boolean mask so its largest side is at most max_dimension."""
    height, width = mask.shape
    largest = max(height, width)
    if largest <= max_dimension:
        return mask.astype(np.float32), 1.0
    factor = max_dimension / float(largest)
    new_width = max(1, int(round(width * factor)))
    new_height = max(1, int(round(height * factor)))
    resized = Image.fromarray((mask.astype(np.uint8) * 255), mode="L").resize(
        (new_width, new_height), Image.Resampling.BILINEAR
    )
    return (np.asarray(resized, dtype=np.float32) >= 127.5).astype(np.float32), factor


def resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize a float/bool mask to exact (width, height) as binary float32."""
    width = max(1, int(round(width)))
    height = max(1, int(round(height)))
    source = (mask > 0.5).astype(np.uint8) * 255
    resized = Image.fromarray(source, mode="L").resize(
        (width, height), Image.Resampling.BILINEAR
    )
    return (np.asarray(resized, dtype=np.float32) >= 127.5).astype(np.float32)


def find_best_translation(
    ref_mask: np.ndarray, render_mask: np.ndarray
) -> tuple[int, int, float, float]:
    """Find the exact global-optimum integer translation maximizing silhouette IoU.

    Returns (translate_x, translate_y, iou, intersection_area) where
    (translate_x, translate_y) is the top-left position of render_mask placed
    on ref_mask's coordinate grid.
    """
    ref_h, ref_w = ref_mask.shape
    ren_h, ren_w = render_mask.shape

    ref_area = float(ref_mask.sum())
    ren_area = float(render_mask.sum())
    if ref_area == 0.0 or ren_area == 0.0:
        return 0, 0, 0.0, 0.0

    correlation = fftconvolve(ref_mask, render_mask[::-1, ::-1], mode="full")
    peak_y, peak_x = np.unravel_index(np.argmax(correlation), correlation.shape)
    intersection = float(correlation[peak_y, peak_x])

    # In mode="full", index (ren_h - 1 + ty, ren_w - 1 + tx) corresponds to
    # shifting render_mask by (tx, ty) relative to ref_mask origin.
    translate_x = int(peak_x) - (ren_w - 1)
    translate_y = int(peak_y) - (ren_h - 1)

    union = ref_area + ren_area - intersection
    iou = intersection / union if union > 0.0 else 0.0
    return translate_x, translate_y, iou, intersection


def score_scale(
    prepared_pairs: list[tuple[np.ndarray, np.ndarray]], scale: float
) -> tuple[float, list[tuple[int, int, float]]]:
    """Evaluate mean IoU across all pairs for a given shared uniform scale."""
    per_pair: list[tuple[int, int, float]] = []
    total_iou = 0.0
    for ref_mask, render_mask in prepared_pairs:
        target_w = max(1, int(round(render_mask.shape[1] * scale)))
        target_h = max(1, int(round(render_mask.shape[0] * scale)))
        scaled_render = resize_mask(render_mask, target_w, target_h)
        tx, ty, iou, _ = find_best_translation(ref_mask, scaled_render)
        per_pair.append((tx, ty, iou))
        total_iou += iou
    mean_iou = total_iou / len(prepared_pairs) if prepared_pairs else 0.0
    return mean_iou, per_pair


def bounding_box_height(mask: np.ndarray) -> int:
    ys = np.where(mask)[0]
    if ys.size == 0:
        return 0
    return int(ys.max() - ys.min() + 1)


def solve_shared_scale(
    pairs: list[ImagePair], work_size: int, refine_size: int
) -> float:
    """Solve for the single uniform scale maximizing mean silhouette IoU."""
    height_ratios = []
    for pair in pairs:
        ref_height = bounding_box_height(pair.ref_mask)
        ren_height = bounding_box_height(pair.render_mask)
        if ref_height > 0 and ren_height > 0:
            height_ratios.append(ref_height / float(ren_height))

    if not height_ratios:
        return 1.0

    min_scale = max(0.05, min(height_ratios) * 0.65)
    max_scale = max(height_ratios) * 1.25

    coarse_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for pair in pairs:
        ref_small, ref_factor = downsample_mask(pair.ref_mask, work_size)
        # Scale render by the same factor as its reference so the scale ratio stays exact.
        ren_target_w = max(1, int(round(pair.render_mask.shape[1] * ref_factor)))
        ren_target_h = max(1, int(round(pair.render_mask.shape[0] * ref_factor)))
        ren_small = resize_mask(pair.render_mask, ren_target_w, ren_target_h)
        coarse_pairs.append((ref_small, ren_small))

    best_scale = 0.5 * (min_scale + max_scale)
    best_iou = -1.0
    for candidate in np.linspace(min_scale, max_scale, 31):
        iou, _ = score_scale(coarse_pairs, float(candidate))
        if iou > best_iou:
            best_iou = iou
            best_scale = float(candidate)

    # Fine pass at higher resolution around the coarse winner.
    fine_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for pair in pairs:
        ref_med, ref_factor = downsample_mask(pair.ref_mask, refine_size)
        ren_target_w = max(1, int(round(pair.render_mask.shape[1] * ref_factor)))
        ren_target_h = max(1, int(round(pair.render_mask.shape[0] * ref_factor)))
        ren_med = resize_mask(pair.render_mask, ren_target_w, ren_target_h)
        fine_pairs.append((ref_med, ren_med))

    step = (max_scale - min_scale) / 30.0
    low = max(min_scale, best_scale - 1.5 * step)
    high = min(max_scale, best_scale + 1.5 * step)

    for candidate in np.linspace(low, high, 25):
        iou, _ = score_scale(fine_pairs, float(candidate))
        if iou > best_iou:
            best_iou = iou
            best_scale = float(candidate)

    # Final narrow polish around the fine winner.
    narrow_step = (high - low) / 24.0
    narrow_low = max(0.05, best_scale - 1.5 * narrow_step)
    narrow_high = best_scale + 1.5 * narrow_step
    for candidate in np.linspace(narrow_low, narrow_high, 17):
        iou, _ = score_scale(fine_pairs, float(candidate))
        if iou > best_iou:
            best_iou = iou
            best_scale = float(candidate)

    return best_scale


def place_rgba_on_canvas(
    source_rgba: np.ndarray,
    canvas_width: int,
    canvas_height: int,
    scale: float,
    translate_x: int,
    translate_y: int,
) -> np.ndarray:
    """Resize source_rgba by uniform scale and paste onto a transparent canvas."""
    scaled_w = max(1, int(round(source_rgba.shape[1] * scale)))
    scaled_h = max(1, int(round(source_rgba.shape[0] * scale)))
    scaled_image = Image.fromarray(source_rgba, mode="RGBA").resize(
        (scaled_w, scaled_h), Image.Resampling.LANCZOS
    )
    canvas = Image.new("RGBA", (canvas_width, canvas_height), (0, 0, 0, 0))
    canvas.paste(scaled_image, (translate_x, translate_y))
    return np.asarray(canvas, dtype=np.uint8)


def contour_mask(mask: np.ndarray) -> np.ndarray:
    """Return a 2-pixel interior+boundary outline of a boolean mask."""
    eroded = binary_erosion(mask, iterations=2, border_value=0)
    return mask & ~eroded


def make_overlay_diff(
    ref_rgba: np.ndarray,
    aligned_rgba: np.ndarray,
    ref_mask: np.ndarray,
    aligned_mask: np.ndarray,
) -> np.ndarray:
    """Create an informative visual diff overlay on a white background.

    - Cyan tint & contour: reference only
    - Red tint & contour: render only
    - Overlap: reference softly dimmed + aligned render blended
    """
    canvas = np.full((ref_rgba.shape[0], ref_rgba.shape[1], 3), 255.0, dtype=np.float32)
    ref_rgb = ref_rgba[..., :3].astype(np.float32)
    ren_rgb = aligned_rgba[..., :3].astype(np.float32)

    both = ref_mask & aligned_mask
    ref_only = ref_mask & ~aligned_mask
    ren_only = aligned_mask & ~ref_mask

    cyan = np.array([0.0, 195.0, 255.0], dtype=np.float32)
    red = np.array([255.0, 55.0, 55.0], dtype=np.float32)

    # Ref-only region: dimmed reference tinted cyan.
    canvas[ref_only] = ref_rgb[ref_only] * 0.45 + cyan * 0.55

    # Render-only region: render tinted red.
    canvas[ren_only] = ren_rgb[ren_only] * 0.45 + red * 0.55

    # Overlap region: blend ref and render so internal color bands remain legible.
    canvas[both] = ref_rgb[both] * 0.50 + ren_rgb[both] * 0.50

    # Crisp silhouette outlines on top.
    ref_edge = contour_mask(ref_mask)
    ren_edge = contour_mask(aligned_mask)
    canvas[ref_edge] = cyan
    canvas[ren_edge] = red

    return np.clip(canvas, 0, 255).astype(np.uint8)


def make_silhouette_diff(
    ref_mask: np.ndarray, aligned_mask: np.ndarray
) -> np.ndarray:
    """Create a pure color-coded silhouette diff (cyan=ref only, red=render only, slate=both)."""
    canvas = np.full((ref_mask.shape[0], ref_mask.shape[1], 3), 248, dtype=np.uint8)
    both = ref_mask & aligned_mask
    ref_only = ref_mask & ~aligned_mask
    ren_only = aligned_mask & ~ref_mask

    canvas[both] = (72, 82, 96)
    canvas[ref_only] = (0, 195, 255)
    canvas[ren_only] = (255, 60, 60)
    return canvas


def build_diff_image(result: AlignmentResult, aligned_rgba: np.ndarray, mode: str) -> Image.Image:
    aligned_mask = aligned_rgba[..., 3] > 16
    ref_mask = result.pair.ref_mask
    if result.pair.ignore_mask is not None:
        aligned_mask = aligned_mask & ~result.pair.ignore_mask

    if mode == "overlay":
        diff_rgb = make_overlay_diff(
            result.pair.ref_rgba, aligned_rgba, ref_mask, aligned_mask
        )
        if result.pair.ignore_mask is not None:
            ignored = result.pair.ignore_mask
            diff_rgb[ignored] = (diff_rgb[ignored].astype(np.float32) * 0.35 + 230.0 * 0.65).astype(np.uint8)
    elif mode == "silhouette":
        diff_rgb = make_silhouette_diff(ref_mask, aligned_mask)
        if result.pair.ignore_mask is not None:
            diff_rgb[result.pair.ignore_mask] = (220, 224, 230)
    else:
        left = make_overlay_diff(
            result.pair.ref_rgba, aligned_rgba, ref_mask, aligned_mask
        )
        right = make_silhouette_diff(ref_mask, aligned_mask)
        if result.pair.ignore_mask is not None:
            ignored = result.pair.ignore_mask
            left[ignored] = (left[ignored].astype(np.float32) * 0.35 + 230.0 * 0.65).astype(np.uint8)
            right[ignored] = (220, 224, 230)
        diff_rgb = np.concatenate([left, right], axis=1)

    return Image.fromarray(diff_rgb, mode="RGB")


REFERENCE_EXTENSIONS = (".png", ".jpeg", ".jpg")


def find_reference_path(render_path: Path) -> Path | None:
    """Find a matching `<stem>_ref<ext>` file for a render path."""
    suffixes = list(dict.fromkeys((render_path.suffix, *REFERENCE_EXTENSIONS)))
    for ext in suffixes:
        candidate = render_path.with_name(f"{render_path.stem}_ref{ext}")
        if candidate.exists():
            return candidate
    return None


def resolve_pairs(args: argparse.Namespace) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []

    if args.pair:
        for render_str, ref_str in args.pair:
            pairs.append((Path(render_str), Path(ref_str)))

    for render_str in args.renders:
        render_path = Path(render_str)
        if render_path.stem.endswith("_ref"):
            continue
        ref_path = find_reference_path(render_path)
        if ref_path is None:
            expected = ", ".join(
                f"{render_path.stem}_ref{ext}"
                for ext in dict.fromkeys((render_path.suffix, *REFERENCE_EXTENSIONS))
            )
            raise FileNotFoundError(
                f"Reference image not found for {render_path}: expected one of {expected}"
            )
        pairs.append((render_path, ref_path))

    if not pairs:
        raise ValueError(
            "Provide one or more render paths (auto-paired with *_ref.{png,jpeg,jpg}) "
            "or --pair RENDER REF."
        )

    for render_path, ref_path in pairs:
        if not render_path.exists():
            raise FileNotFoundError(f"Render image not found: {render_path}")
        if not ref_path.exists():
            raise FileNotFoundError(f"Reference image not found: {ref_path}")

    return pairs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rescale and translate render PNGs to match reference PNGs using a "
            "single shared scale across all pairs, outputting a visual diff per pair."
        )
    )
    parser.add_argument(
        "renders",
        nargs="*",
        help="Render PNG paths (auto-paired with <stem>_ref.{png,jpeg,jpg}, preferring the render's suffix).",
    )
    parser.add_argument(
        "--pair",
        nargs=2,
        metavar=("RENDER", "REF"),
        action="append",
        help="Explicit render and reference image pair (repeatable).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for output diff (and aligned) PNGs (default: next to each render).",
    )
    parser.add_argument(
        "--diff-suffix",
        default="_diff",
        help="Suffix appended to render stem for diff PNGs (default: _diff).",
    )
    parser.add_argument(
        "--write-aligned",
        action="store_true",
        help="Also save rescaled/translated render PNGs on the reference canvas.",
    )
    parser.add_argument(
        "--aligned-suffix",
        default="_aligned",
        help="Suffix appended to render stem for aligned PNGs (default: _aligned).",
    )
    parser.add_argument(
        "--mode",
        choices=("overlay", "silhouette", "both"),
        default="overlay",
        help="Visual diff rendering mode (default: overlay).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help="Override the shared uniform scale factor instead of optimizing it.",
    )
    parser.add_argument(
        "--alpha-threshold",
        type=int,
        default=16,
        help="Alpha cutoff for foreground extraction (default: 16).",
    )
    parser.add_argument(
        "--work-size",
        type=int,
        default=384,
        help="Max image dimension for coarse scale search (default: 384).",
    )
    parser.add_argument(
        "--refine-size",
        type=int,
        default=768,
        help="Max image dimension for fine scale search (default: 768).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to the .glb model when using --zones for per-zone overhang scoring.",
    )
    parser.add_argument(
        "--zones",
        type=str,
        default=None,
        help="Comma-separated zone names (or 'auto' to read from GLB extras.ulam) to score via glbviewer --only-part --keep-full-bounds --no-trim.",
    )
    parser.add_argument(
        "--glbviewer",
        type=str,
        default="glbviewer",
        help="Path or name of the glbviewer executable (default: glbviewer).",
    )
    parser.add_argument(
        "--zone-size",
        type=str,
        default="1200x1200",
        help="Render size used by glbviewer for --zones (default: 1200x1200).",
    )
    parser.add_argument(
        "--ignore-mask",
        action="append",
        metavar="NAME=PATH",
        help=(
            "Exclude masked reference pixels from IoU/scale scoring (repeatable). "
            "Matches render stem (or '*' for all pairs); white/bright pixels are ignored."
        ),
    )
    parser.add_argument(
        "--ignore-box",
        action="append",
        metavar="NAME=X0,Y0,X1,Y1",
        help=(
            "Exclude a normalized [0..1] reference box from IoU/scale scoring (repeatable). "
            "Matches render stem (or '*' for all pairs), useful for far-limb perspective artifacts."
        ),
    )
    return parser.parse_args()


def read_glb_zones(glb_path: Path) -> list[str]:
    """Read unique zone/submesh names from a GLB's embedded `extras.ulam` JSON chunk."""
    import json
    import struct

    data = glb_path.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError(f"{glb_path} is not a valid GLB file")
    chunk_len, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != 0x4E4F534A:  # JSON
        raise ValueError(f"{glb_path} missing leading JSON chunk")
    gltf = json.loads(data[20 : 20 + chunk_len].decode("utf-8"))
    ulam = gltf.get("extras", {}).get("ulam", {})
    if not ulam:
        for node in gltf.get("nodes", []):
            candidate = node.get("extras", {}).get("ulam")
            if candidate:
                ulam = candidate
                break
    names: list[str] = []
    seen: set[str] = set()
    for sm in ulam.get("submeshes", []):
        zones = sm.get("zones", [])
        if zones:
            for z in zones:
                zname = z.get("name")
                if zname and zname not in seen:
                    seen.add(zname)
                    names.append(zname)
        else:
            sname = sm.get("name")
            if sname and sname not in seen:
                seen.add(sname)
                names.append(sname)
    return names


def infer_view_from_name(name: str) -> str | None:
    lower = name.lower()
    for view in ("front", "back", "right", "left", "top", "bottom"):
        if f"_{view}" in lower or lower.endswith(view):
            return view
    return None


def score_zones_for_pair(
    args: argparse.Namespace,
    pair: ImagePair,
    view: str,
    zone_names: list[str],
    shared_scale: float,
    tx: int,
    ty: int,
) -> None:
    """Render each zone with glbviewer --ortho --only-part --keep-full-bounds --no-trim
    and report how much of each zone lies inside vs. overhanging the reference silhouette.
    """
    import subprocess
    import tempfile

    ref_h, ref_w = pair.ref_mask.shape
    with tempfile.TemporaryDirectory(prefix="align_zones_") as tmpdir:
        tmp = Path(tmpdir)
        full_png = tmp / "full.png"
        subprocess.run(
            [
                args.glbviewer,
                str(args.model),
                "--ortho",
                "--no-trim",
                "--size",
                args.zone_size,
                "--view",
                view,
                "-o",
                str(full_png),
                "-f",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        full_rgba = np.asarray(Image.open(full_png).convert("RGBA"), dtype=np.uint8)
        full_mask = full_rgba[..., 3] > args.alpha_threshold
        ys, xs = np.nonzero(full_mask)
        if len(xs) == 0:
            return
        trim_x0 = int(xs.min())
        trim_y0 = int(ys.min())
        trim_x1 = int(xs.max()) + 1
        trim_y1 = int(ys.max()) + 1

        print(f"    zones ({view}):")
        for zname in zone_names:
            zpng = tmp / f"{zname}.png"
            subprocess.run(
                [
                    args.glbviewer,
                    str(args.model),
                    "--ortho",
                    "--keep-full-bounds",
                    "--no-trim",
                    "--size",
                    args.zone_size,
                    "--view",
                    view,
                    "--only-part",
                    zname,
                    "-o",
                    str(zpng),
                    "-f",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            zrgba = np.asarray(Image.open(zpng).convert("RGBA"), dtype=np.uint8)
            zcrop = zrgba[trim_y0:trim_y1, trim_x0:trim_x1]
            zaligned = place_rgba_on_canvas(zcrop, ref_w, ref_h, shared_scale, tx, ty)
            zmask = zaligned[..., 3] > args.alpha_threshold
            total = int(zmask.sum())
            if total == 0:
                continue
            inside = int((zmask & pair.ref_mask).sum())
            overhang = total - inside
            pct_inside = 100.0 * inside / float(total)
            print(
                f"      {zname:<16} pixels={total:6d} inside_ref={pct_inside:5.1f}% overhang={overhang:5d}px"
            )


def build_ignore_mask(
    name: str,
    ref_shape: tuple[int, int],
    ignore_masks: list[str] | None,
    ignore_boxes: list[str] | None,
) -> np.ndarray | None:
    """Build a boolean mask of reference pixels to exclude from IoU/scale scoring."""
    height, width = ref_shape
    combined: np.ndarray | None = None

    for spec in ignore_masks or []:
        if "=" not in spec:
            raise ValueError(f"Invalid --ignore-mask '{spec}': expected NAME=PATH")
        target, mask_path_str = spec.split("=", 1)
        if target not in ("*", name):
            continue
        mask_path = Path(mask_path_str)
        if not mask_path.exists():
            raise FileNotFoundError(f"Ignore mask not found: {mask_path}")
        gray = Image.open(mask_path).convert("L").resize(
            (width, height), Image.Resampling.NEAREST
        )
        excluded = np.asarray(gray, dtype=np.uint8) >= 128
        combined = excluded if combined is None else (combined | excluded)

    for spec in ignore_boxes or []:
        if "=" not in spec:
            raise ValueError(
                f"Invalid --ignore-box '{spec}': expected NAME=X0,Y0,X1,Y1"
            )
        target, coords_str = spec.split("=", 1)
        if target not in ("*", name):
            continue
        parts = [float(p.strip()) for p in coords_str.split(",")]
        if len(parts) != 4:
            raise ValueError(
                f"Invalid --ignore-box '{spec}': expected 4 comma-separated floats"
            )
        x0 = max(0, min(width, int(round(parts[0] * width))))
        y0 = max(0, min(height, int(round(parts[1] * height))))
        x1 = max(0, min(width, int(round(parts[2] * width))))
        y1 = max(0, min(height, int(round(parts[3] * height))))
        excluded = np.zeros((height, width), dtype=bool)
        excluded[y0:y1, x0:x1] = True
        combined = excluded if combined is None else (combined | excluded)

    return combined


def main() -> int:
    args = parse_args()
    try:
        path_pairs = resolve_pairs(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    loaded_pairs: list[ImagePair] = []
    for render_path, ref_path in path_pairs:
        render_rgba = np.asarray(Image.open(render_path).convert("RGBA"), dtype=np.uint8)
        ref_rgba = np.asarray(Image.open(ref_path).convert("RGBA"), dtype=np.uint8)
        render_mask = extract_foreground_mask(render_rgba, args.alpha_threshold)
        ref_mask_raw = binary_fill_holes(
            extract_foreground_mask(ref_rgba, args.alpha_threshold)
        )
        try:
            ignore_mask = build_ignore_mask(
                render_path.stem,
                ref_mask_raw.shape,
                args.ignore_mask,
                args.ignore_box,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        ref_mask = ref_mask_raw & ~ignore_mask if ignore_mask is not None else ref_mask_raw
        loaded_pairs.append(
            ImagePair(
                name=render_path.stem,
                render_path=render_path,
                ref_path=ref_path,
                render_rgba=render_rgba,
                ref_rgba=ref_rgba,
                render_mask=render_mask,
                ref_mask=ref_mask,
                ignore_mask=ignore_mask,
            )
        )

    if args.scale is not None:
        shared_scale = args.scale
    else:
        shared_scale = solve_shared_scale(
            loaded_pairs, work_size=args.work_size, refine_size=args.refine_size
        )

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Shared scale: {shared_scale:.6f}")
    iou_values: list[float] = []

    for pair in loaded_pairs:
        ref_h, ref_w = pair.ref_mask.shape
        scaled_w = max(1, int(round(pair.render_mask.shape[1] * shared_scale)))
        scaled_h = max(1, int(round(pair.render_mask.shape[0] * shared_scale)))
        scaled_mask = resize_mask(pair.render_mask, scaled_w, scaled_h)
        tx, ty, _, _ = find_best_translation(pair.ref_mask.astype(np.float32), scaled_mask)

        aligned_rgba = place_rgba_on_canvas(
            pair.render_rgba, ref_w, ref_h, shared_scale, tx, ty
        )
        aligned_mask = aligned_rgba[..., 3] > args.alpha_threshold
        active_mask = ~pair.ignore_mask if pair.ignore_mask is not None else np.ones_like(pair.ref_mask, dtype=bool)
        both_count = int((pair.ref_mask & aligned_mask & active_mask).sum())
        ref_only_count = int((pair.ref_mask & ~aligned_mask & active_mask).sum())
        ren_only_count = int((aligned_mask & ~pair.ref_mask & active_mask).sum())
        union_count = both_count + ref_only_count + ren_only_count
        iou = both_count / float(union_count) if union_count > 0 else 0.0
        ref_only_frac = ref_only_count / float(union_count) if union_count > 0 else 0.0
        ren_only_frac = ren_only_count / float(union_count) if union_count > 0 else 0.0
        iou_values.append(iou)

        result = AlignmentResult(
            pair=pair,
            scale=shared_scale,
            translate_x=tx,
            translate_y=ty,
            iou=iou,
            ref_only_fraction=ref_only_frac,
            render_only_fraction=ren_only_frac,
        )

        out_dir = args.output_dir if args.output_dir is not None else pair.render_path.parent
        diff_path = out_dir / f"{pair.render_path.stem}{args.diff_suffix}.png"
        diff_image = build_diff_image(result, aligned_rgba, mode=args.mode)
        diff_image.save(diff_path)

        print(
            f"  {pair.name:16s} tx={tx:+5d} ty={ty:+5d} "
            f"IoU={iou:.4f} ref_only={ref_only_frac * 100:5.1f}% "
            f"render_only={ren_only_frac * 100:5.1f}% -> {diff_path}"
        )

        if args.write_aligned:
            aligned_path = out_dir / f"{pair.render_path.stem}{args.aligned_suffix}.png"
            Image.fromarray(aligned_rgba, mode="RGBA").save(aligned_path)
            print(f"    aligned -> {aligned_path}")

        if args.zones is not None and args.model is not None:
            view = infer_view_from_name(pair.name)
            if view is not None:
                znames = (
                    read_glb_zones(args.model)
                    if args.zones.strip().lower() == "auto"
                    else [z.strip() for z in args.zones.split(",") if z.strip()]
                )
                score_zones_for_pair(args, pair, view, znames, shared_scale, tx, ty)

    mean_iou = sum(iou_values) / len(iou_values) if iou_values else 0.0
    print(f"Mean IoU: {mean_iou:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

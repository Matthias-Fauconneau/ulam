#!/usr/bin/env python3
"""Deterministic orthographic silhouette-to-landmark extractor for `.ulam` models.

Given a side-profile reference image (for example `examples/head_right_ref.jpeg`):
  1. Detects thin horizontal construction/grid lines from the image margins
     (crown, hairline, brow, eye, nose base, mouth, chin) when present, and
     any vertical front construction line.
  2. Strips thin light-gray construction lines via morphological opening
     (`scipy.ndimage.binary_opening` + `scipy.ndimage.binary_fill_holes`) to
     recover the clean anatomical silhouette mask.
  3. Maps pixel coordinates into canonical `.ulam` object space (`+Y` up,
     `+Z` front) calibrated by `--y-crown` and `--y-chin`.
  4. Extracts `(y, z_back, z_front, depth)` profiles at both anatomical
     landmarks and uniform vertical stations, plus ear and periorbital color
     zone bounding boxes when present.
  5. Emits `--format table` (default), `--format json`, or `--format ulam`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage


STANDARD_SEVEN_LANDMARKS = [
    "crown",
    "hairline",
    "brow",
    "eye",
    "nose_base",
    "mouth",
    "chin",
]


def rgb_to_hsv_array(rgb_float: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert an RGB image array in [0, 1] to (hue_deg, saturation, value)."""
    red = rgb_float[..., 0]
    green = rgb_float[..., 1]
    blue = rgb_float[..., 2]

    channel_max = np.maximum(np.maximum(red, green), blue)
    channel_min = np.minimum(np.minimum(red, green), blue)
    delta = channel_max - channel_min

    hue = np.zeros_like(channel_max)
    nonzero = delta > 1e-6

    mask_red = nonzero & (channel_max == red)
    mask_green = nonzero & (channel_max == green)
    mask_blue = nonzero & (channel_max == blue)

    hue[mask_red] = ((green[mask_red] - blue[mask_red]) / delta[mask_red]) % 6.0
    hue[mask_green] = ((blue[mask_green] - red[mask_green]) / delta[mask_green]) + 2.0
    hue[mask_blue] = ((red[mask_blue] - green[mask_blue]) / delta[mask_blue]) + 4.0
    hue_degrees = hue * 60.0

    saturation = np.zeros_like(channel_max)
    positive_max = channel_max > 1e-6
    saturation[positive_max] = delta[positive_max] / channel_max[positive_max]
    value = channel_max
    return hue_degrees, saturation, value


def estimate_background_color(rgb_array: np.ndarray) -> np.ndarray:
    """Estimate background RGB from a thin border strip around the image."""
    height, width, _ = rgb_array.shape
    strip = max(4, min(24, min(height, width) // 40))
    samples = np.concatenate(
        [
            rgb_array[:strip, :, :].reshape(-1, 3),
            rgb_array[-strip:, :, :].reshape(-1, 3),
            rgb_array[:, :strip, :].reshape(-1, 3),
            rgb_array[:, -strip:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.median(samples, axis=0)


def build_disk_structure(diameter: int) -> np.ndarray:
    """Build a boolean disk structuring element with odd diameter."""
    size = max(3, int(diameter))
    if size % 2 == 0:
        size += 1
    radius = size // 2
    grid_y, grid_x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (grid_x * grid_x + grid_y * grid_y) <= (radius * radius + 0.5)


def extract_silhouette_mask(
    rgb_array: np.ndarray,
    background_color: np.ndarray,
    background_tolerance: float,
    opening_size: int,
) -> tuple[np.ndarray, int]:
    """Strip thin construction lines using morphological opening and hole filling."""
    height, _width, _ = rgb_array.shape
    color_distance = np.max(np.abs(rgb_array.astype(np.float32) - background_color), axis=2)
    foreground_raw = color_distance > background_tolerance

    resolved_opening_size = opening_size
    if resolved_opening_size <= 0:
        resolved_opening_size = max(7, round(height / 280))
    if resolved_opening_size % 2 == 0:
        resolved_opening_size += 1

    structure = build_disk_structure(resolved_opening_size)
    opened = ndimage.binary_opening(foreground_raw, structure=structure)

    # Keep the largest connected component to drop any stray tick marks or specks.
    labeled, component_count = ndimage.label(opened)
    if component_count == 0:
        raise ValueError(
            "No foreground silhouette remained after morphological opening. "
            "Try lowering --background-tolerance or --opening-size."
        )
    component_sizes = ndimage.sum(opened, labeled, index=np.arange(1, component_count + 1))
    largest_label = int(np.argmax(component_sizes)) + 1
    largest_component = labeled == largest_label

    filled = ndimage.binary_fill_holes(largest_component)
    return filled, resolved_opening_size


def group_contiguous_indices(indices: np.ndarray, max_gap: int = 3) -> list[np.ndarray]:
    """Group sorted 1D integer indices into contiguous runs."""
    if indices.size == 0:
        return []
    split_points = np.where(np.diff(indices) > max_gap)[0] + 1
    return list(np.split(indices, split_points))


def detect_horizontal_guide_lines(
    gray_array: np.ndarray,
    background_gray: float,
    silhouette_mask: np.ndarray,
) -> list[dict[str, Any]]:
    """Detect thin horizontal construction lines in the left and right margins."""
    height, width = gray_array.shape
    silhouette_columns = np.where(np.any(silhouette_mask, axis=0))[0]
    if silhouette_columns.size == 0:
        return []

    margin_pad = max(6, int(round(width * 0.008)))
    silhouette_left = int(silhouette_columns[0])
    silhouette_right = int(silhouette_columns[-1])

    left_limit = max(0, silhouette_left - margin_pad)
    right_start = min(width, silhouette_right + margin_pad)

    if left_limit < 12 or (width - right_start) < 12:
        return []

    # Thin gray lines are darker than the background by at least ~10 luminance levels.
    dark_threshold = background_gray - 10.0
    left_margin = gray_array[:, :left_limit]
    right_margin = gray_array[:, right_start:]

    # Require a crisp horizontal run in both left and right margins.
    left_dark_counts = np.sum(left_margin < dark_threshold, axis=1)
    right_dark_counts = np.sum(right_margin < dark_threshold, axis=1)

    min_run_left = max(10, int(round(left_limit * 0.12)))
    min_run_right = max(10, int(round((width - right_start) * 0.12)))
    candidate_rows = np.where(
        (left_dark_counts >= min_run_left) & (right_dark_counts >= min_run_right)
    )[0]

    max_line_thickness = max(10, height // 180)
    groups = group_contiguous_indices(candidate_rows, max_gap=3)

    detected_rows: list[tuple[float, int, float]] = []
    for group in groups:
        thickness = int(group[-1] - group[0] + 1)
        if thickness > max_line_thickness:
            continue
        # Weight the center row by darkness for subpixel stability.
        darkness = np.maximum(
            0.0,
            background_gray - np.concatenate([left_margin[group], right_margin[group]], axis=1).mean(axis=1),
        )
        total_darkness = float(np.sum(darkness))
        if total_darkness <= 0.0:
            continue
        row_center = float(np.sum(group * darkness) / total_darkness)
        mean_gray = float(
            np.concatenate([left_margin[group], right_margin[group]], axis=1).mean()
        )
        detected_rows.append((row_center, thickness, mean_gray))

    detected_rows.sort(key=lambda item: item[0])

    names: list[str]
    if len(detected_rows) == len(STANDARD_SEVEN_LANDMARKS):
        names = STANDARD_SEVEN_LANDMARKS
    else:
        names = [f"guide_{index + 1}" for index in range(len(detected_rows))]

    return [
        {
            "name": name,
            "row_pixel": round(row_center, 2),
            "thickness_pixels": thickness,
            "mean_gray": round(mean_gray, 1),
        }
        for name, (row_center, thickness, mean_gray) in zip(names, detected_rows)
    ]


def detect_vertical_front_line(
    gray_array: np.ndarray,
    background_gray: float,
    top_row_limit: int,
) -> float | None:
    """Detect a thin vertical construction line in the top margin above the crown."""
    height, width = gray_array.shape
    band_top = max(0, int(round(height * 0.02)))
    band_bottom = max(band_top + 10, top_row_limit - max(10, int(round(height * 0.01))))
    if band_bottom <= band_top:
        return None

    band = gray_array[band_top:band_bottom, :]
    dark_threshold = background_gray - 8.0
    column_dark_counts = np.sum(band < dark_threshold, axis=0)
    min_vertical_pixels = max(12, int(round((band_bottom - band_top) * 0.30)))
    candidate_columns = np.where(column_dark_counts >= min_vertical_pixels)[0]

    max_line_thickness = max(10, width // 160)
    groups = group_contiguous_indices(candidate_columns, max_gap=3)

    best_column: float | None = None
    best_strength = 0.0
    for group in groups:
        thickness = int(group[-1] - group[0] + 1)
        if thickness > max_line_thickness:
            continue
        darkness = np.maximum(0.0, background_gray - band[:, group].mean(axis=0))
        strength = float(np.sum(darkness))
        if strength > best_strength:
            best_strength = strength
            best_column = float(np.sum(group * darkness) / strength)

    return round(best_column, 2) if best_column is not None else None


def row_horizontal_span(silhouette_mask: np.ndarray, row_index: int) -> tuple[int, int] | None:
    """Return (col_left, col_right) of the silhouette at the given row."""
    height = silhouette_mask.shape[0]
    clamped_row = max(0, min(height - 1, int(round(row_index))))
    active_columns = np.where(silhouette_mask[clamped_row])[0]
    if active_columns.size == 0:
        return None
    return int(active_columns[0]), int(active_columns[-1])


def detect_facing_direction(
    silhouette_mask: np.ndarray,
    crown_row: float,
    chin_row: float,
    vertical_line_col: float | None,
) -> str:
    """Infer whether the profile faces 'left' or 'right'."""
    if vertical_line_col is not None:
        head_top = max(0, int(round(crown_row)))
        head_bottom = min(silhouette_mask.shape[0] - 1, int(round(chin_row)))
        head_cols = np.where(np.any(silhouette_mask[head_top : head_bottom + 1], axis=0))[0]
        if head_cols.size > 0:
            head_center = 0.5 * (float(head_cols[0]) + float(head_cols[-1]))
            return "left" if vertical_line_col < head_center else "right"

    # Fallback: in the lower-mid face (nose band ~60%-80% from crown to chin),
    # compare how far the nose protrudes relative to the forehead (~35%-45%).
    span = chin_row - crown_row
    forehead_lefts: list[int] = []
    forehead_rights: list[int] = []
    nose_lefts: list[int] = []
    nose_rights: list[int] = []

    for fraction in np.linspace(0.32, 0.45, 5):
        result = row_horizontal_span(silhouette_mask, int(round(crown_row + fraction * span)))
        if result is not None:
            forehead_lefts.append(result[0])
            forehead_rights.append(result[1])

    for fraction in np.linspace(0.62, 0.78, 7):
        result = row_horizontal_span(silhouette_mask, int(round(crown_row + fraction * span)))
        if result is not None:
            nose_lefts.append(result[0])
            nose_rights.append(result[1])

    if forehead_lefts and nose_lefts:
        left_protrusion = float(np.median(forehead_lefts)) - float(np.min(nose_lefts))
        right_protrusion = float(np.max(nose_rights)) - float(np.median(forehead_rights))
        return "left" if left_protrusion >= right_protrusion else "right"

    return "left"


def extract_largest_zone_box(
    zone_mask: np.ndarray,
    minimum_area: int,
) -> tuple[int, int, int, int, int] | None:
    """Return (row_min, row_max, col_min, col_max, pixel_area) for the largest blob."""
    cleaned = ndimage.binary_opening(zone_mask, structure=build_disk_structure(5))
    labeled, count = ndimage.label(cleaned)
    if count == 0:
        return None
    sizes = ndimage.sum(cleaned, labeled, index=np.arange(1, count + 1))
    largest_index = int(np.argmax(sizes))
    area = int(sizes[largest_index])
    if area < minimum_area:
        return None
    component = labeled == (largest_index + 1)
    rows, cols = np.where(component)
    return int(rows[0]), int(rows[-1]), int(cols.min()), int(cols.max()), area


def detect_color_zones(
    rgb_array: np.ndarray,
    silhouette_mask: np.ndarray,
    facing: str,
    crown_row: float,
    chin_row: float,
    row_to_y: Any,
    col_to_z: Any,
    meters_per_pixel: float,
) -> dict[str, dict[str, Any]]:
    """Detect ear (cyan/teal) and periorbital (yellow) bounding boxes when present."""
    hue_deg, saturation, value = rgb_to_hsv_array(rgb_array.astype(np.float32) / 255.0)
    height, width = silhouette_mask.shape
    head_height = max(1.0, chin_row - crown_row)
    minimum_area = max(100, int(round(height * width * 0.002)))

    row_indices = np.arange(height)[:, None]
    col_indices = np.arange(width)[None, :]

    head_band = (row_indices >= crown_row) & (row_indices <= chin_row)
    head_cols = np.where(np.any(silhouette_mask & head_band, axis=0))[0]
    if head_cols.size == 0:
        return {}

    head_left = int(head_cols[0])
    head_right = int(head_cols[-1])
    head_center = 0.5 * (head_left + head_right)

    if facing == "left":
        front_half = col_indices <= head_center
        back_half = col_indices >= head_center
    else:
        front_half = col_indices >= head_center
        back_half = col_indices <= head_center

    zones: dict[str, dict[str, Any]] = {}

    # Periorbital (yellow eye-socket zone) in the front upper-mid face.
    eye_vertical_band = (
        (row_indices >= crown_row + 0.30 * head_height)
        & (row_indices <= crown_row + 0.65 * head_height)
    )
    yellow_mask = (
        silhouette_mask
        & front_half
        & eye_vertical_band
        & (hue_deg >= 42.0)
        & (hue_deg <= 70.0)
        & (saturation >= 0.22)
        & (value >= 0.65)
    )
    eye_box = extract_largest_zone_box(yellow_mask, minimum_area=minimum_area)
    if eye_box is not None:
        row_min, row_max, col_min, col_max, area = eye_box
        zones["periorbital"] = format_zone_box(
            row_min, row_max, col_min, col_max, area, row_to_y, col_to_z, meters_per_pixel
        )

    # Ear (cyan/teal zone) in the back half between brow and jaw.
    ear_vertical_band = (
        (row_indices >= crown_row + 0.35 * head_height)
        & (row_indices <= crown_row + 0.85 * head_height)
    )
    cyan_mask = (
        silhouette_mask
        & back_half
        & ear_vertical_band
        & (hue_deg >= 172.0)
        & (hue_deg <= 215.0)
        & (saturation >= 0.16)
        & (value >= 0.55)
    )
    ear_box = extract_largest_zone_box(cyan_mask, minimum_area=minimum_area)
    if ear_box is not None:
        row_min, row_max, col_min, col_max, area = ear_box
        zones["ear"] = format_zone_box(
            row_min, row_max, col_min, col_max, area, row_to_y, col_to_z, meters_per_pixel
        )

    return zones


def format_zone_box(
    row_min: int,
    row_max: int,
    col_min: int,
    col_max: int,
    area: int,
    row_to_y: Any,
    col_to_z: Any,
    meters_per_pixel: float,
) -> dict[str, Any]:
    """Convert a pixel bounding box into canonical `.ulam` coordinates."""
    y_max = row_to_y(row_min)
    y_min = row_to_y(row_max)
    z_a = col_to_z(col_min)
    z_b = col_to_z(col_max)
    z_back = min(z_a, z_b)
    z_front = max(z_a, z_b)
    return {
        "y_min": round(y_min, 4),
        "y_max": round(y_max, 4),
        "y_center": round(0.5 * (y_min + y_max), 4),
        "height": round(y_max - y_min, 4),
        "z_back": round(z_back, 4),
        "z_front": round(z_front, 4),
        "z_center": round(0.5 * (z_back + z_front), 4),
        "depth": round(z_front - z_back, 4),
        "pixel_box": [row_min, row_max, col_min, col_max],
        "pixel_area": area,
        "pixel_height": row_max - row_min + 1,
        "pixel_width": col_max - col_min + 1,
        "meters_per_pixel": round(meters_per_pixel, 7),
    }


def save_debug_overlay(
    output_path: Path,
    rgb_array: np.ndarray,
    silhouette_mask: np.ndarray,
    guide_lines: list[dict[str, Any]],
    vertical_line_col: float | None,
    color_zones: dict[str, dict[str, Any]],
) -> None:
    """Write a debug PNG visualizing the cleaned silhouette, guides, and zones."""
    from PIL import ImageDraw

    blended = rgb_array.astype(np.float32) * 0.45
    blended[silhouette_mask, 1] = np.minimum(255.0, blended[silhouette_mask, 1] + 90.0)
    blended[~silhouette_mask] = blended[~silhouette_mask] * 0.5 + 120.0

    canvas = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(canvas)
    width = rgb_array.shape[1]

    for guide in guide_lines:
        row = int(round(guide["row_pixel"]))
        draw.line([(0, row), (width - 1, row)], fill=(255, 60, 60), width=2)
        draw.text((12, max(2, row - 16)), guide["name"], fill=(255, 40, 40))

    if vertical_line_col is not None:
        col = int(round(vertical_line_col))
        draw.line([(col, 0), (col, rgb_array.shape[0] - 1)], fill=(40, 140, 255), width=2)

    zone_colors = {
        "ear": (0, 220, 255),
        "periorbital": (255, 220, 0),
    }
    for zone_name, zone in color_zones.items():
        row_min, row_max, col_min, col_max = zone["pixel_box"]
        outline = zone_colors.get(zone_name, (255, 0, 255))
        draw.rectangle([(col_min, row_min), (col_max, row_max)], outline=outline, width=3)
        draw.text((col_min + 4, max(2, row_min - 16)), zone_name, fill=outline)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def format_table_output(result: dict[str, Any]) -> str:
    """Format extraction result as human-readable aligned tables."""
    meta = result["metadata"]
    lines: list[str] = [
        f"Image: {meta['image_path']} ({meta['width']}x{meta['height']} px)",
        f"Facing: {meta['facing']} | Z origin: {meta['z_origin']} (col {meta['z_origin_column']:.2f})",
        f"Scale: y_crown={meta['y_crown']:.4f} (row {meta['crown_row_pixel']:.2f}), "
        f"y_chin={meta['y_chin']:.4f} (row {meta['chin_row_pixel']:.2f}), "
        f"scale={meta['meters_per_pixel']:.6f} m/px",
        f"Opening kernel diameter: {meta['opening_size']} px | "
        f"Guide lines detected: {len(result['guide_lines'])}",
    ]
    if meta["vertical_front_line_col"] is not None:
        lines.append(f"Vertical front guide line: col {meta['vertical_front_line_col']:.2f}")

    lines.append("")
    lines.append("Landmarks (canonical .ulam space, +Y up, +Z front):")
    lines.append(f"{'name':<14} {'row_px':>8} {'y':>8} {'z_back':>9} {'z_front':>9} {'depth':>8}")
    lines.append("-" * 62)
    for item in result["landmarks"]:
        lines.append(
            f"{item['name']:<14} {item['row_pixel']:>8.2f} {item['y']:>8.4f} "
            f"{item['z_back']:>9.4f} {item['z_front']:>9.4f} {item['depth']:>8.4f}"
        )

    lines.append("")
    lines.append(f"Uniform vertical stations ({len(result['samples'])} samples):")
    lines.append(f"{'station':<14} {'row_px':>8} {'y':>8} {'z_back':>9} {'z_front':>9} {'depth':>8}")
    lines.append("-" * 62)
    for item in result["samples"]:
        lines.append(
            f"{item['name']:<14} {item['row_pixel']:>8.2f} {item['y']:>8.4f} "
            f"{item['z_back']:>9.4f} {item['z_front']:>9.4f} {item['depth']:>8.4f}"
        )

    if result["color_zones"]:
        lines.append("")
        lines.append("Detected color zones:")
        lines.append(
            f"{'zone':<14} {'y_min':>8} {'y_max':>8} {'y_ctr':>8} "
            f"{'z_back':>9} {'z_front':>9} {'height':>8} {'depth':>8}"
        )
        lines.append("-" * 80)
        for name, zone in result["color_zones"].items():
            lines.append(
                f"{name:<14} {zone['y_min']:>8.4f} {zone['y_max']:>8.4f} {zone['y_center']:>8.4f} "
                f"{zone['z_back']:>9.4f} {zone['z_front']:>9.4f} {zone['height']:>8.4f} {zone['depth']:>8.4f}"
            )

    return "\n".join(lines)


def estimate_half_width(depth: float, name: str) -> float:
    """Provide a sensible initial lateral half-width estimate for `.ulam` output."""
    if name == "crown":
        return 0.004
    # Human head width-to-depth ratio is roughly 0.78 across the cranium.
    return round(max(0.004, depth * 0.39), 4)


def format_ulam_output(result: dict[str, Any]) -> str:
    """Emit a ready-to-paste `.ulam` landmark and `section_key(...)` snippet."""
    meta = result["metadata"]
    landmarks_ascending = sorted(result["landmarks"], key=lambda item: item["y"])

    lines: list[str] = [
        f"// Extracted from {meta['image_path']} (facing={meta['facing']}, z_origin={meta['z_origin']})",
        f"// Scale: y_chin={meta['y_chin']:.4f} .. y_crown={meta['y_crown']:.4f} "
        f"({meta['meters_per_pixel']:.6f} m/px)",
        "",
        "// Anatomical profile landmarks:",
    ]
    for item in landmarks_ascending:
        name = item["name"]
        lines.append(f"y_{name}: {item['y']:.4f},")
        lines.append(f"z_{name}_back: {item['z_back']:.4f},")
        lines.append(f"z_{name}_front: {item['z_front']:.4f},")

    if result["color_zones"]:
        lines.append("")
        lines.append("// Detected color zone bounding boxes:")
        for zone_name, zone in result["color_zones"].items():
            lines.append(
                f"// {zone_name}: y=[{zone['y_min']:.4f}, {zone['y_max']:.4f}] "
                f"(center {zone['y_center']:.4f}), "
                f"z=[{zone['z_back']:.4f}, {zone['z_front']:.4f}] "
                f"(center {zone['z_center']:.4f})"
            )

    lines.append("")
    lines.append("// Profile section_key(...) entries (bottom to top; half_width is an initial estimate):")
    lines.append("keys = [")
    for item in landmarks_ascending:
        name = item["name"]
        half_width = estimate_half_width(item["depth"], name)
        squareness = 1.0 if name == "crown" else 0.94
        lines.append(
            f"    section_key({item['y']:.4f}, 0.0, {half_width:.4f}, "
            f"{item['z_back']:.4f}, {item['z_front']:.4f}, {squareness:.2f}),  // {name}"
        )
    lines.append("];")

    return "\n".join(lines)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract canonical .ulam profile landmarks and color zones from an orthographic reference image."
    )
    parser.add_argument(
        "image_path",
        type=Path,
        help="Path to the orthographic side-profile reference image.",
    )
    parser.add_argument(
        "--y-crown",
        type=float,
        default=1.800,
        help="Canonical .ulam Y coordinate of the crown (default: 1.800).",
    )
    parser.add_argument(
        "--y-chin",
        type=float,
        default=1.576,
        help="Canonical .ulam Y coordinate of the chin (default: 1.576).",
    )
    parser.add_argument(
        "--facing",
        choices=("auto", "left", "right"),
        default="auto",
        help="Direction the profile faces in the image (default: auto).",
    )
    parser.add_argument(
        "--z-origin",
        choices=("cranium", "bounding-box-center", "front-line", "back"),
        default="cranium",
        help="Placement of canonical Z = 0 along the depth axis (default: cranium).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=12,
        help="Number of uniform vertical stations between chin and crown (default: 12).",
    )
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=("table", "json", "ulam"),
        default="table",
        help="Output format (default: table).",
    )
    parser.add_argument(
        "--detect-zones",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Detect ear and periorbital bounding boxes when color zones are present (default: enabled).",
    )
    parser.add_argument(
        "--background-tolerance",
        type=float,
        default=12.0,
        help="Maximum RGB channel difference from background treated as foreground (default: 12.0).",
    )
    parser.add_argument(
        "--opening-size",
        type=int,
        default=0,
        help="Diameter in pixels of the binary_opening disk kernel (0 = auto).",
    )
    parser.add_argument(
        "--debug-mask",
        type=Path,
        default=None,
        help="Optional path to write a debug overlay PNG of the cleaned mask, guides, and zones.",
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    arguments = parser.parse_args()

    if not arguments.image_path.is_file():
        print(f"Error: image not found: {arguments.image_path}", file=sys.stderr)
        return 1
    if arguments.y_crown <= arguments.y_chin:
        print("Error: --y-crown must be greater than --y-chin.", file=sys.stderr)
        return 1
    if arguments.samples < 2:
        print("Error: --samples must be at least 2.", file=sys.stderr)
        return 1

    rgb_array = np.array(Image.open(arguments.image_path).convert("RGB"))
    height, width, _ = rgb_array.shape
    gray_array = rgb_array.astype(np.float32).mean(axis=2)

    background_color = estimate_background_color(rgb_array)
    background_gray = float(background_color.mean())

    silhouette_mask, resolved_opening_size = extract_silhouette_mask(
        rgb_array=rgb_array,
        background_color=background_color,
        background_tolerance=arguments.background_tolerance,
        opening_size=arguments.opening_size,
    )

    guide_lines = detect_horizontal_guide_lines(
        gray_array=gray_array,
        background_gray=background_gray,
        silhouette_mask=silhouette_mask,
    )
    guide_by_name = {guide["name"]: guide for guide in guide_lines}

    silhouette_rows = np.where(np.any(silhouette_mask, axis=1))[0]
    if "crown" in guide_by_name:
        crown_row = float(guide_by_name["crown"]["row_pixel"])
    elif guide_lines:
        crown_row = float(guide_lines[0]["row_pixel"])
    else:
        crown_row = float(silhouette_rows[0])

    if "chin" in guide_by_name:
        chin_row = float(guide_by_name["chin"]["row_pixel"])
    elif len(guide_lines) >= 2:
        chin_row = float(guide_lines[-1]["row_pixel"])
    else:
        chin_row = float(silhouette_rows[-1])

    if chin_row <= crown_row:
        print("Error: detected chin row is not below crown row.", file=sys.stderr)
        return 1

    vertical_front_line_col = detect_vertical_front_line(
        gray_array=gray_array,
        background_gray=background_gray,
        top_row_limit=int(round(crown_row)),
    )

    if arguments.facing == "auto":
        facing = detect_facing_direction(
            silhouette_mask=silhouette_mask,
            crown_row=crown_row,
            chin_row=chin_row,
            vertical_line_col=vertical_front_line_col,
        )
    else:
        facing = arguments.facing

    meters_per_pixel = (arguments.y_crown - arguments.y_chin) / (chin_row - crown_row)

    def row_to_y(row: float) -> float:
        return arguments.y_crown - (row - crown_row) * meters_per_pixel

    # Resolve canonical Z = 0 column.
    cranium_ref_row = (
        float(guide_by_name["brow"]["row_pixel"])
        if "brow" in guide_by_name
        else crown_row + 0.38 * (chin_row - crown_row)
    )
    cranium_span = row_horizontal_span(silhouette_mask, int(round(cranium_ref_row)))
    head_band_slice = silhouette_mask[
        max(0, int(round(crown_row))) : min(height, int(round(chin_row)) + 1)
    ]
    head_cols = np.where(np.any(head_band_slice, axis=0))[0]
    bbox_left = float(head_cols[0])
    bbox_right = float(head_cols[-1])

    resolved_z_origin = arguments.z_origin
    if resolved_z_origin == "front-line" and vertical_front_line_col is None:
        print(
            "Warning: no vertical front construction line detected; falling back to --z-origin cranium.",
            file=sys.stderr,
        )
        resolved_z_origin = "cranium"

    if resolved_z_origin == "cranium" and cranium_span is not None:
        z_origin_col = 0.5 * (float(cranium_span[0]) + float(cranium_span[1]))
    elif resolved_z_origin == "bounding-box-center":
        z_origin_col = 0.5 * (bbox_left + bbox_right)
    elif resolved_z_origin == "front-line" and vertical_front_line_col is not None:
        z_origin_col = vertical_front_line_col
    elif resolved_z_origin == "back":
        z_origin_col = bbox_right if facing == "left" else bbox_left
    else:
        z_origin_col = 0.5 * (bbox_left + bbox_right)

    def col_to_z(col: float) -> float:
        offset = (col - z_origin_col) * meters_per_pixel
        return -offset if facing == "left" else offset

    def measure_row(name: str, row_pixel: float) -> dict[str, Any] | None:
        span = row_horizontal_span(silhouette_mask, int(round(row_pixel)))
        if span is None:
            # For exact crown/chin tangent rows, nudge inward slightly if opening rounded off 1-2 px.
            if name == "crown":
                for offset in range(1, 16):
                    span = row_horizontal_span(silhouette_mask, int(round(row_pixel)) + offset)
                    if span is not None:
                        break
            elif name == "chin":
                for offset in range(1, 16):
                    span = row_horizontal_span(silhouette_mask, int(round(row_pixel)) - offset)
                    if span is not None:
                        break
        if span is None:
            return None
        col_left, col_right = span
        z_a = col_to_z(col_left)
        z_b = col_to_z(col_right)
        z_back = min(z_a, z_b)
        z_front = max(z_a, z_b)
        return {
            "name": name,
            "row_pixel": round(row_pixel, 2),
            "y": round(row_to_y(row_pixel), 4),
            "z_back": round(z_back, 4),
            "z_front": round(z_front, 4),
            "depth": round(z_front - z_back, 4),
        }

    # Build landmark list: detected guides if present, else fallback crown/chin.
    landmarks: list[dict[str, Any]] = []
    if guide_lines:
        for guide in guide_lines:
            measured = measure_row(guide["name"], float(guide["row_pixel"]))
            if measured is not None:
                landmarks.append(measured)
    else:
        for fallback_name, fallback_row in [("crown", crown_row), ("chin", chin_row)]:
            measured = measure_row(fallback_name, fallback_row)
            if measured is not None:
                landmarks.append(measured)

    # Uniform vertical stations from crown to chin.
    samples: list[dict[str, Any]] = []
    sample_rows = np.linspace(crown_row, chin_row, arguments.samples)
    for index, sample_row in enumerate(sample_rows):
        measured = measure_row(f"sample_{index:02d}", float(sample_row))
        if measured is not None:
            samples.append(measured)

    color_zones: dict[str, dict[str, Any]] = {}
    if arguments.detect_zones:
        color_zones = detect_color_zones(
            rgb_array=rgb_array,
            silhouette_mask=silhouette_mask,
            facing=facing,
            crown_row=crown_row,
            chin_row=chin_row,
            row_to_y=row_to_y,
            col_to_z=col_to_z,
            meters_per_pixel=meters_per_pixel,
        )

    if arguments.debug_mask is not None:
        save_debug_overlay(
            output_path=arguments.debug_mask,
            rgb_array=rgb_array,
            silhouette_mask=silhouette_mask,
            guide_lines=guide_lines,
            vertical_line_col=vertical_front_line_col,
            color_zones=color_zones,
        )

    result: dict[str, Any] = {
        "metadata": {
            "image_path": str(arguments.image_path),
            "width": width,
            "height": height,
            "facing": facing,
            "z_origin": resolved_z_origin,
            "z_origin_column": round(z_origin_col, 2),
            "y_crown": arguments.y_crown,
            "y_chin": arguments.y_chin,
            "crown_row_pixel": round(crown_row, 2),
            "chin_row_pixel": round(chin_row, 2),
            "meters_per_pixel": meters_per_pixel,
            "opening_size": resolved_opening_size,
            "vertical_front_line_col": vertical_front_line_col,
        },
        "guide_lines": guide_lines,
        "landmarks": landmarks,
        "samples": samples,
        "color_zones": color_zones,
    }

    if arguments.output_format == "json":
        print(json.dumps(result, indent=2))
    elif arguments.output_format == "ulam":
        print(format_ulam_output(result))
    else:
        print(format_table_output(result))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

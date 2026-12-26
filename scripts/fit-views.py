#!/usr/bin/env python3
"""Automated silhouette-fitting parameter optimizer for `.ulam` models.

Eliminates manual parameter-tweaking loops by compiling a `.ulam` model with
candidate numeric parameters, rendering one or more views via `glbviewer`,
aligning them against reference images (reusing `scripts/align-renders.py`
FFT cross-correlation + shared uniform scale), and optimizing a smooth
composite silhouette loss (IoU error + symmetric Chamfer distance + optional
L2 regularization toward initial values).

Supports two parameter modes without changing the `ulam` compiler:
  - CLI parameters (`--param name=min:max`): passed as `--name <value>` to
    `ulam` for scripts whose `main(...)` declares float parameters.
  - Source patch parameters (`--patch name=file:regex_with_value_group:min:max`
    or `--let-field name=file:field:min:max`): patches a numeric literal in a
    temporary copy of the `.ulam` file during optimization. Only writes back
    to the original source file when `--apply` is specified.

Example (CLI params):
  scripts/fit-views.py examples/model.ulam \\
      --view-ref right=examples/model_right_ref.png \\
      --param width=0.05:0.15 --param depth=0.04:0.12 \\
      --method powell --max-evals 60 --save-diffs /tmp/fit_diffs

Example (patching an existing .ulam file in-place via temp copies):
  scripts/fit-views.py examples/human.ulam \\
      --view-ref right=examples/head_right_ref.jpeg \\
      --glbviewer-args "--ortho --mode clay --only-part head" \\
      --let-field nose_front=examples/human.ulam:z_nose_front:0.09:0.14 \\
      --let-field chin_front=examples/human.ulam:z_chin_front:0.05:0.11 \\
      --method coord --max-evals 50 --report /tmp/fit_report.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage, optimize


SCRIPT_DIR = Path(__file__).resolve().parent


def load_align_renders_module() -> Any:
    """Import reusable mask/alignment helpers from scripts/align-renders.py."""
    module_path = SCRIPT_DIR / "align-renders.py"
    spec = importlib.util.spec_from_file_location("align_renders", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


align_renders = load_align_renders_module()


def load_extract_profile_module() -> Any:
    """Lazy-load silhouette cleaning helpers from scripts/extract-profile.py."""
    module_path = SCRIPT_DIR / "extract-profile.py"
    spec = importlib.util.spec_from_file_location("extract_profile", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@dataclass
class ParameterSpec:
    name: str
    kind: str  # "cli" or "patch"
    minimum: float
    maximum: float
    initial: float | None = None
    source_file: Path | None = None
    pattern: re.Pattern[str] | None = None
    occurrence: int = 0
    precision: int = 5

    def to_normalized(self, value: float) -> float:
        span = self.maximum - self.minimum
        if span <= 0.0:
            return 0.0
        return float(np.clip((value - self.minimum) / span, 0.0, 1.0))

    def from_normalized(self, normalized: float) -> float:
        clamped = float(np.clip(normalized, 0.0, 1.0))
        return self.minimum + clamped * (self.maximum - self.minimum)

    def format_value(self, value: float) -> str:
        formatted = f"{value:.{self.precision}f}"
        if "." in formatted:
            formatted = formatted.rstrip("0").rstrip(".")
            if "." not in formatted:
                formatted += ".0"
        return formatted


@dataclass
class ViewReference:
    view: str
    reference_path: Path
    reference_rgba: np.ndarray
    reference_mask: np.ndarray
    ignore_mask: np.ndarray | None = None
    view_name: str = ""
    weight: float = 1.0
    reference_edges: np.ndarray | None = None
    reference_distance: np.ndarray | None = None
    reference_indices: np.ndarray | None = None
    reference_normals: np.ndarray | None = None
    reference_height: float = 1.0
    work_scale_factor: float = 1.0
    normals_ref_path: Path | None = None
    depth_ref_path: Path | None = None
    reference_normal_map: np.ndarray | None = None
    reference_depth_map: np.ndarray | None = None
    roi_weight_map: np.ndarray | None = None


@dataclass
class ViewScore:
    view: str
    weight: float
    loss: float
    iou: float
    chamfer_normalized: float
    chamfer_pixels: float
    chamfer_p95_normalized: float
    chamfer_p95_pixels: float
    normal_error: float
    translate_x: int
    translate_y: int
    scale: float
    normal_map_error: float = 0.0
    depth_map_error: float = 0.0
    normal_seam_error: float = 0.0
    ref_only_pct: float = 0.0
    render_only_pct: float = 0.0


@dataclass
class EvaluationResult:
    loss: float
    mean_iou: float
    mean_chamfer: float
    mean_chamfer_p95: float
    mean_normal_error: float
    worst_view_loss: float
    worst_view: str
    regularization_penalty: float
    smoothness_penalty: float
    parameters: dict[str, float]
    views: list[ViewScore]
    glb_path: Path | None = None
    render_paths: list[Path] | None = None


def parse_bounds(bounds_text: str) -> tuple[float, float, float | None]:
    """Parse 'min:max' or 'init:min:max'."""
    parts = [part.strip() for part in bounds_text.split(":")]
    if len(parts) == 2:
        minimum, maximum = float(parts[0]), float(parts[1])
        initial = None
    elif len(parts) == 3:
        initial, minimum, maximum = float(parts[0]), float(parts[1]), float(parts[2])
    else:
        raise ValueError(
            f"Invalid bounds '{bounds_text}': expected 'min:max' or 'init:min:max'"
        )
    if maximum <= minimum:
        raise ValueError(f"Upper bound must exceed lower bound in '{bounds_text}'")
    return minimum, maximum, initial


def parse_cli_parameter(spec_text: str, precision: int) -> ParameterSpec:
    """Parse '--param name=min:max' or '--param name=init:min:max'."""
    if "=" not in spec_text:
        raise ValueError(f"Invalid --param '{spec_text}': expected name=min:max")
    name, bounds_text = spec_text.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Empty parameter name in --param '{spec_text}'")
    minimum, maximum, initial = parse_bounds(bounds_text)
    if initial is None:
        initial = 0.5 * (minimum + maximum)
    return ParameterSpec(
        name=name,
        kind="cli",
        minimum=minimum,
        maximum=maximum,
        initial=initial,
        precision=precision,
    )


def find_match_span(
    text: str, pattern: re.Pattern[str], occurrence: int, label: str
) -> tuple[int, int, str]:
    """Locate capture group 1 of the nth match in text."""
    matches = list(pattern.finditer(text))
    if occurrence < 0 or occurrence >= len(matches):
        raise ValueError(
            f"Parameter '{label}': pattern {pattern.pattern!r} matched {len(matches)} "
            f"times, cannot select occurrence {occurrence}"
        )
    match = matches[occurrence]
    if match.lastindex is None or match.lastindex < 1:
        raise ValueError(
            f"Parameter '{label}': regex must have a capture group (...) around the numeric value"
        )
    start, end = match.span(1)
    return start, end, match.group(1)


def parse_patch_parameter(spec_text: str, precision: int) -> ParameterSpec:
    """Parse '--patch name=file:regex:min:max[:occurrence]'."""
    if "=" not in spec_text:
        raise ValueError(
            f"Invalid --patch '{spec_text}': expected name=file:regex:min:max"
        )
    name, rest = spec_text.split("=", 1)
    name = name.strip()
    parts = rest.split(":")
    if len(parts) < 4:
        raise ValueError(
            f"Invalid --patch '{spec_text}': expected name=file:regex:min:max[:occurrence]"
        )
    source_path = Path(parts[0]).resolve()
    if not source_path.exists():
        raise FileNotFoundError(f"Patch source file not found: {source_path}")

    # Allow colons inside regex by consuming from the right.
    occurrence = 0
    if len(parts) >= 5 and re.fullmatch(r"\d+", parts[-1]):
        try:
            float(parts[-3])
            float(parts[-2])
            occurrence = int(parts[-1])
            bounds_text = f"{parts[-3]}:{parts[-2]}"
            regex_text = ":".join(parts[1:-3])
        except ValueError:
            bounds_text = f"{parts[-2]}:{parts[-1]}"
            regex_text = ":".join(parts[1:-2])
    else:
        bounds_text = f"{parts[-2]}:{parts[-1]}"
        regex_text = ":".join(parts[1:-2])

    minimum, maximum, _ = parse_bounds(bounds_text)
    pattern = re.compile(regex_text, re.MULTILINE)
    text = source_path.read_text(encoding="utf-8")
    _, _, raw_value = find_match_span(text, pattern, occurrence, name)
    initial = float(raw_value)
    return ParameterSpec(
        name=name,
        kind="patch",
        minimum=minimum,
        maximum=maximum,
        initial=initial,
        source_file=source_path,
        pattern=pattern,
        occurrence=occurrence,
        precision=precision,
    )


def parse_let_field_parameter(spec_text: str, precision: int) -> ParameterSpec:
    """Parse '--let-field name=file:field:min:max[:occurrence]'."""
    if "=" not in spec_text:
        raise ValueError(
            f"Invalid --let-field '{spec_text}': expected name=file:field:min:max"
        )
    name, rest = spec_text.split("=", 1)
    name = name.strip()
    parts = rest.split(":")
    if len(parts) not in (4, 5):
        raise ValueError(
            f"Invalid --let-field '{spec_text}': expected name=file:field:min:max[:occurrence]"
        )
    source_path = Path(parts[0]).resolve()
    if not source_path.exists():
        raise FileNotFoundError(f"Source file not found: {source_path}")
    field = parts[1].strip()
    minimum, maximum, _ = parse_bounds(f"{parts[2]}:{parts[3]}")
    occurrence = int(parts[4]) if len(parts) == 5 else 0
    number_pattern = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    # Matches either `field: 0.123` (record field) or `let field = 0.123` (top-level let).
    regex_text = rf"\b(?:let\s+)?{re.escape(field)}\s*[:=]\s*{number_pattern}"
    pattern = re.compile(regex_text, re.MULTILINE)
    text = source_path.read_text(encoding="utf-8")
    _, _, raw_value = find_match_span(text, pattern, occurrence, name)
    initial = float(raw_value)
    return ParameterSpec(
        name=name,
        kind="patch",
        minimum=minimum,
        maximum=maximum,
        initial=initial,
        source_file=source_path,
        pattern=pattern,
        occurrence=occurrence,
        precision=precision,
    )


def parse_coarse_override(spec_text: str) -> tuple[Path, re.Pattern[str], str]:
    """Parse '--coarse-override FILE:REGEX:VALUE' (applied only during optimization, never on --apply)."""
    parts = spec_text.split(":")
    if len(parts) < 3:
        raise ValueError(
            f"Invalid --coarse-override '{spec_text}': expected FILE:REGEX:VALUE"
        )
    source_path = Path(parts[0]).resolve()
    if not source_path.exists():
        raise FileNotFoundError(f"Coarse override file not found: {source_path}")
    override_value = parts[-1].strip()
    regex_text = ":".join(parts[1:-1])
    pattern = re.compile(regex_text, re.MULTILINE)
    text = source_path.read_text(encoding="utf-8")
    find_match_span(text, pattern, 0, f"coarse:{source_path.name}")
    return source_path, pattern, override_value


def apply_coarse_overrides_to_text(
    text: str, overrides: list[tuple[re.Pattern[str], str]]
) -> str:
    """Apply non-overlapping temporary literal overrides for coarse optimization evals."""
    replacements: list[tuple[int, int, str]] = []
    for pattern, value in overrides:
        start, end, _ = find_match_span(text, pattern, 0, pattern.pattern)
        replacements.append((start, end, value))
    replacements.sort(key=lambda item: item[0], reverse=True)
    patched = text
    for start, end, value in replacements:
        patched = patched[:start] + value + patched[end:]
    return patched


def apply_patches_to_text(
    text: str, specs_and_values: list[tuple[ParameterSpec, float]]
) -> str:
    """Apply non-overlapping numeric literal replacements to a file's text."""
    replacements: list[tuple[int, int, str, str]] = []
    for spec, value in specs_and_values:
        assert spec.pattern is not None
        start, end, _ = find_match_span(text, spec.pattern, spec.occurrence, spec.name)
        replacements.append((start, end, spec.format_value(value), spec.name))

    # Apply from end to start so earlier byte offsets remain valid.
    replacements.sort(key=lambda item: item[0], reverse=True)
    for index in range(len(replacements) - 1):
        current_start = replacements[index][0]
        previous_end = replacements[index + 1][1]
        if previous_end > current_start:
            raise ValueError(
                f"Overlapping patch spans for '{replacements[index][3]}' and "
                f"'{replacements[index + 1][3]}'"
            )

    patched = text
    for start, end, formatted, _ in replacements:
        patched = patched[:start] + formatted + patched[end:]
    return patched


def read_shebang_modules(entry_file: Path) -> list[Path]:
    """Read module paths declared on a `.ulam` shebang line if present."""
    lines = entry_file.read_text(encoding="utf-8").splitlines()
    if not lines or not lines[0].startswith("#!"):
        return [entry_file.resolve()]
    tokens = shlex.split(lines[0][2:].strip())
    if "ulam" not in tokens:
        return [entry_file.resolve()]
    ulam_index = tokens.index("ulam")
    module_tokens = [token for token in tokens[ulam_index + 1 :] if not token.startswith("-")]
    if not module_tokens:
        return [entry_file.resolve()]
    return [(entry_file.parent / token).resolve() for token in module_tokens]


def load_ignore_mask(
    width: int, height: int, boxes: list[tuple[float, float, float, float]]
) -> np.ndarray | None:
    if not boxes:
        return None
    mask = np.zeros((height, width), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        px0 = max(0, min(width, int(round(x0 * width))))
        py0 = max(0, min(height, int(round(y0 * height))))
        px1 = max(0, min(width, int(round(x1 * width))))
        py1 = max(0, min(height, int(round(y1 * height))))
        if px1 > px0 and py1 > py0:
            mask[py0:py1, px0:px1] = True
    return mask


def compute_masked_iou(
    ref_mask: np.ndarray,
    scaled_render: np.ndarray,
    tx: int,
    ty: int,
    ignore_mask: np.ndarray | None,
) -> float:
    """Compute IoU between ref_mask and translated scaled_render with ignore_mask zeroed on both."""
    ref_h, ref_w = ref_mask.shape
    scaled_h, scaled_w = scaled_render.shape
    canvas = np.zeros((ref_h, ref_w), dtype=np.float32)
    src_x0 = max(0, -tx)
    src_y0 = max(0, -ty)
    dst_x0 = max(0, tx)
    dst_y0 = max(0, ty)
    copy_w = min(scaled_w - src_x0, ref_w - dst_x0)
    copy_h = min(scaled_h - src_y0, ref_h - dst_y0)
    if copy_w > 0 and copy_h > 0:
        canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = scaled_render[
            src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
        ]
    ref_binary = ref_mask > 0.5
    ren_binary = canvas > 0.5
    if ignore_mask is not None:
        ref_binary = ref_binary & ~ignore_mask
        ren_binary = ren_binary & ~ignore_mask
    intersection = float(np.logical_and(ref_binary, ren_binary).sum())
    union = float(np.logical_or(ref_binary, ren_binary).sum())
    return intersection / union if union > 0.0 else 0.0


def solve_masked_shared_scale(
    view_references: list[ViewReference],
    render_masks: list[np.ndarray],
    work_size: int,
    refine_size: int,
) -> float:
    """Solve uniform shared scale maximizing mean masked IoU when ignore boxes are active."""
    height_ratios = []
    for view_ref, render_mask in zip(view_references, render_masks):
        ref_h = align_renders.bounding_box_height(view_ref.reference_mask)
        ren_h = align_renders.bounding_box_height(render_mask)
        if ref_h > 0 and ren_h > 0:
            height_ratios.append(ref_h / float(ren_h))
    if not height_ratios:
        return 1.0

    min_scale = max(0.05, min(height_ratios) * 0.65)
    max_scale = max(height_ratios) * 1.25

    def prepare(max_dim: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
        prepared = []
        for view_ref, render_mask in zip(view_references, render_masks):
            ref_small, factor = align_renders.downsample_mask(view_ref.reference_mask, max_dim)
            ren_w = max(1, int(round(render_mask.shape[1] * factor)))
            ren_h = max(1, int(round(render_mask.shape[0] * factor)))
            ren_small = align_renders.resize_mask(render_mask, ren_w, ren_h)
            ign_small = (
                align_renders.resize_mask(
                    view_ref.ignore_mask.astype(np.float32), ref_small.shape[1], ref_small.shape[0]
                )
                > 0.5
                if view_ref.ignore_mask is not None
                else None
            )
            prepared.append((ref_small, ren_small, ign_small))
        return prepared

    def mean_score(
        prepared: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]], scale: float
    ) -> float:
        total = 0.0
        for ref_small, ren_small, ign_small in prepared:
            tw = max(1, int(round(ren_small.shape[1] * scale)))
            th = max(1, int(round(ren_small.shape[0] * scale)))
            scaled = align_renders.resize_mask(ren_small, tw, th)
            tx, ty, _, _ = align_renders.find_best_translation(ref_small, scaled)
            total += compute_masked_iou(ref_small, scaled, tx, ty, ign_small)
        return total / len(prepared) if prepared else 0.0

    coarse = prepare(work_size)
    best_scale = 0.5 * (min_scale + max_scale)
    best_score = -1.0
    for candidate in np.linspace(min_scale, max_scale, 25):
        score = mean_score(coarse, float(candidate))
        if score > best_score:
            best_score = score
            best_scale = float(candidate)

    fine = prepare(refine_size)
    step = (max_scale - min_scale) / 24.0
    low = max(min_scale, best_scale - 1.5 * step)
    high = min(max_scale, best_scale + 1.5 * step)
    for candidate in np.linspace(low, high, 17):
        score = mean_score(fine, float(candidate))
        if score > best_score:
            best_score = score
            best_scale = float(candidate)
    return best_scale


def compute_edge_map(mask: np.ndarray) -> np.ndarray:
    binary = mask > 0.5
    if not np.any(binary):
        return np.zeros_like(binary, dtype=bool)
    eroded = ndimage.binary_erosion(binary, border_value=0)
    return binary & ~eroded


def compute_mask_normals(mask: np.ndarray, sigma: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """Compute smooth unit 2D contour normals `(nx, ny)` via Sobel on a Gaussian-smoothed mask."""
    smoothed = ndimage.gaussian_filter(mask.astype(np.float64), sigma=sigma)
    grad_y = ndimage.sobel(smoothed, axis=0)
    grad_x = ndimage.sobel(smoothed, axis=1)
    mag = np.hypot(grad_x, grad_y)
    safe_mag = np.where(mag > 1e-8, mag, 1.0)
    return grad_x / safe_mag, grad_y / safe_mag


def compute_chamfer_metrics(
    reference_distance: np.ndarray,
    reference_indices: np.ndarray,
    reference_normals: tuple[np.ndarray, np.ndarray],
    reference_edges: np.ndarray,
    render_mask: np.ndarray,
    protrusion_weight: float = 1.0,
) -> tuple[float, float, float]:
    """Return weighted (mean, p95) Chamfer distance in px and contour normal error in [0, 1].

    Uses nearest-neighbor indices from `distance_transform_edt` to compare smoothed 2D contour
    normals so sharp spikes/cones on rounded reference contours are penalized directly.
    """
    render_edges = compute_edge_map(render_mask)
    if not np.any(reference_edges) or not np.any(render_edges):
        fallback = float(max(render_mask.shape))
        return fallback, fallback, 1.0
    render_distance = ndimage.distance_transform_edt(~render_edges)
    ref_to_ren_samples = render_distance[reference_edges]
    ren_to_ref_samples = reference_distance[render_edges]
    denom = 1.0 + max(0.0, protrusion_weight)
    mean_dist = float(
        (ref_to_ren_samples.mean() + protrusion_weight * ren_to_ref_samples.mean()) / denom
    )
    p95_dist = float(
        (
            np.percentile(ref_to_ren_samples, 95)
            + protrusion_weight * np.percentile(ren_to_ref_samples, 95)
        )
        / denom
    )
    ren_nx, ren_ny = compute_mask_normals(render_mask, sigma=1.5)
    ref_nx, ref_ny = reference_normals
    edge_ys, edge_xs = np.where(render_edges)
    nearest_ys = reference_indices[0, edge_ys, edge_xs]
    nearest_xs = reference_indices[1, edge_ys, edge_xs]
    dots = ren_nx[edge_ys, edge_xs] * ref_nx[nearest_ys, nearest_xs] + ren_ny[edge_ys, edge_xs] * ref_ny[nearest_ys, nearest_xs]
    normal_error = float(np.mean(1.0 - np.clip(dots, -1.0, 1.0)) * 0.5)
    return mean_dist, p95_dist, normal_error


def prepare_view_references(
    view_specs: list[str],
    ignore_boxes: dict[str, list[tuple[float, float, float, float]]],
    view_weights: dict[str, float],
    alpha_threshold: int,
    work_size: int,
    clean_ref: bool = False,
) -> list[ViewReference]:
    extract_profile = load_extract_profile_module() if clean_ref else None
    references: list[ViewReference] = []
    seen_views: set[str] = set()
    for spec in view_specs:
        if "=" not in spec:
            raise ValueError(
                f"Invalid --view-ref '{spec}': expected VIEW=PATH (e.g. right=examples/head_right_ref.jpeg)"
            )
        view, ref_str = spec.split("=", 1)
        view = view.strip()
        seen_views.add(view)
        ref_path = Path(ref_str).resolve()
        if not ref_path.exists():
            raise FileNotFoundError(f"Reference image not found: {ref_path}")

        rgba = np.asarray(Image.open(ref_path).convert("RGBA"), dtype=np.uint8)
        if extract_profile is not None:
            rgb = rgba[..., :3]
            background = extract_profile.estimate_background_color(rgb)
            mask, _ = extract_profile.extract_silhouette_mask(
                rgb, background, background_tolerance=12.0, opening_size=0
            )
        else:
            mask = align_renders.extract_foreground_mask(rgba, alpha_threshold)
        mask = ndimage.binary_fill_holes(mask)
        boxes = ignore_boxes.get(view, []) + ignore_boxes.get("*", [])
        ignore_mask = load_ignore_mask(rgba.shape[1], rgba.shape[0], boxes)
        if ignore_mask is not None:
            mask = mask & ~ignore_mask

        small_ref, factor = align_renders.downsample_mask(mask, work_size)
        if ignore_mask is None:
            small_ref = ndimage.binary_fill_holes(small_ref > 0.5).astype(np.float32)
        edges = compute_edge_map(small_ref)
        if np.any(edges):
            distance, indices = ndimage.distance_transform_edt(~edges, return_indices=True)
        else:
            distance = np.zeros_like(small_ref, dtype=np.float64)
            indices = np.zeros((2, small_ref.shape[0], small_ref.shape[1]), dtype=np.int32)
        ref_normals = compute_mask_normals(small_ref, sigma=1.5)
        ref_height = float(max(1, align_renders.bounding_box_height(small_ref)))
        references.append(
            ViewReference(
                view=view,
                reference_path=ref_path,
                reference_rgba=rgba,
                reference_mask=mask,
                ignore_mask=ignore_mask,
                view_name=re.sub(r"[^a-zA-Z0-9_-]+", "_", view),
                weight=view_weights.get(view, 1.0),
                reference_edges=edges,
                reference_distance=distance,
                reference_indices=indices,
                reference_normals=ref_normals,
                reference_height=ref_height,
                work_scale_factor=factor,
            )
        )
    unknown_weight_views = sorted(set(view_weights) - seen_views)
    if unknown_weight_views:
        raise ValueError(
            f"--view-weight specified for unknown view(s): {', '.join(unknown_weight_views)}"
        )
    return references


def parse_view_paths(raw_specs: list[str], flag_name: str) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for spec in raw_specs:
        if "=" not in spec:
            raise ValueError(f"Invalid {flag_name} '{spec}': expected VIEW=PATH")
        view, path_text = spec.split("=", 1)
        path = Path(path_text.strip())
        if not path.exists():
            raise FileNotFoundError(f"{flag_name} file not found: {path}")
        paths[view.strip()] = path
    return paths


def replace_glbviewer_mode(glbviewer_args: list[str], mode: str) -> list[str]:
    out: list[str] = []
    skip_next = False
    replaced = False
    for token in glbviewer_args:
        if skip_next:
            skip_next = False
            continue
        if token == "--mode":
            out.extend(["--mode", mode])
            skip_next = True
            replaced = True
        elif token.startswith("--mode="):
            out.append(f"--mode={mode}")
            replaced = True
        else:
            out.append(token)
    if not replaced:
        out.extend(["--mode", mode])
    return out


def load_normal_map_float(path: Path, target_w: int, target_h: int, flip_y: bool = False) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((target_w, target_h), Image.Resampling.BILINEAR)
    vec = np.asarray(img, dtype=np.float32) / 255.0 * 2.0 - 1.0
    if flip_y:
        vec[:, :, 1] *= -1.0
    norm = np.linalg.norm(vec, axis=2, keepdims=True)
    return vec / np.maximum(norm, 1e-6)


def load_depth_map_float(path: Path, target_w: int, target_h: int) -> np.ndarray:
    img = Image.open(path)
    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    arr = arr.astype(np.float32)
    vmax = float(arr.max())
    if vmax > 255.0:
        arr = arr / 65535.0
    elif vmax > 1.0:
        arr = arr / 255.0
    resized = Image.fromarray(arr, mode="F").resize((target_w, target_h), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def parse_roi_boxes(raw_boxes: list[str]) -> dict[str, list[tuple[float, float, float, float, float]]]:
    boxes: dict[str, list[tuple[float, float, float, float, float]]] = {}
    for spec in raw_boxes:
        if "=" not in spec:
            raise ValueError(f"Invalid --roi-box '{spec}': expected VIEW=X0,Y0,X1,Y1[:WEIGHT]")
        view, coords_text = spec.split("=", 1)
        parts = [p.strip() for p in coords_text.split(",")]
        if len(parts) == 4:
            if ":" in parts[3]:
                y1_text, w_text = parts[3].split(":", 1)
                x0, y0, x1, y1, weight = float(parts[0]), float(parts[1]), float(parts[2]), float(y1_text), float(w_text)
            else:
                x0, y0, x1, y1, weight = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), 4.0
        else:
            raise ValueError(f"Invalid --roi-box '{spec}': expected VIEW=X0,Y0,X1,Y1[:WEIGHT]")
        if weight < 0.0:
            raise ValueError(f"--roi-box weight must be non-negative in '{spec}'")
        boxes.setdefault(view.strip(), []).append((x0, y0, x1, y1, weight))
    return boxes


def build_roi_weight_map(
    width: int,
    height: int,
    boxes: list[tuple[float, float, float, float, float]],
    base_weight: float = 1.0,
) -> np.ndarray | None:
    if not boxes:
        return None
    weights = np.full((height, width), float(base_weight), dtype=np.float32)
    for x0, y0, x1, y1, w in boxes:
        px0 = max(0, min(width, int(round(x0 * width))))
        py0 = max(0, min(height, int(round(y0 * height))))
        px1 = max(0, min(width, int(round(x1 * width))))
        py1 = max(0, min(height, int(round(y1 * height))))
        if px1 > px0 and py1 > py0:
            weights[py0:py1, px0:px1] = np.maximum(weights[py0:py1, px0:px1], float(w))
    return weights


def compute_normal_seam_magnitude(normals: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-pixel max neighbor normal-angle jump (normalized to [0, 1] by pi/2)."""
    mag = np.zeros(mask.shape, dtype=np.float32)
    dx_mask = mask[:, :-1] & mask[:, 1:]
    dot_x = np.clip(np.sum(normals[:, :-1] * normals[:, 1:], axis=2), -1.0, 1.0)
    ang_x = np.arccos(dot_x) * dx_mask
    dy_mask = mask[:-1, :] & mask[1:, :]
    dot_y = np.clip(np.sum(normals[:-1, :] * normals[1:, :], axis=2), -1.0, 1.0)
    ang_y = np.arccos(dot_y) * dy_mask
    mag[:, :-1] = np.maximum(mag[:, :-1], ang_x)
    mag[:-1, :] = np.maximum(mag[:-1, :], ang_y)
    return np.clip(mag / (np.pi * 0.5), 0.0, 1.0)


def compute_normal_map_error(
    ref_normals: np.ndarray,
    ren_normals_path: Path,
    valid_mask: np.ndarray,
    scaled_w: int,
    scaled_h: int,
    tx: int,
    ty: int,
    weight_map: np.ndarray | None = None,
    compute_seam: bool = False,
) -> tuple[float, float]:
    ref_h, ref_w = valid_mask.shape
    ren_img = Image.open(ren_normals_path).convert("RGB").resize(
        (scaled_w, scaled_h), Image.Resampling.BILINEAR
    )
    ren_vec = np.asarray(ren_img, dtype=np.float32) / 255.0 * 2.0 - 1.0
    canvas = np.zeros((ref_h, ref_w, 3), dtype=np.float32)
    placed = np.zeros((ref_h, ref_w), dtype=bool)
    src_x0 = max(0, -tx)
    src_y0 = max(0, -ty)
    dst_x0 = max(0, tx)
    dst_y0 = max(0, ty)
    copy_w = min(scaled_w - src_x0, ref_w - dst_x0)
    copy_h = min(scaled_h - src_y0, ref_h - dst_y0)
    if copy_w <= 0 or copy_h <= 0:
        return 1.0, 1.0
    canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = ren_vec[
        src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
    ]
    placed[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = True
    mask = valid_mask & placed
    if int(mask.sum()) < 16:
        return 1.0, 1.0
    ren_unit = canvas / np.maximum(np.linalg.norm(canvas, axis=2, keepdims=True), 1e-6)
    dots = np.clip(np.sum(ren_unit[mask] * ref_normals[mask], axis=1), -1.0, 1.0)
    err = (1.0 - dots) * 0.5
    if weight_map is not None:
        w = weight_map[mask]
        w_sum = float(w.sum())
        normal_err = float(np.sum(err * w) / w_sum) if w_sum > 1e-6 else float(np.mean(err))
    else:
        normal_err = float(np.mean(err))
    seam_err = 0.0
    if compute_seam:
        ref_seam = compute_normal_seam_magnitude(ref_normals, mask)
        ren_seam = compute_normal_seam_magnitude(ren_unit, mask)
        s_diff = np.abs(ren_seam[mask] - ref_seam[mask])
        if weight_map is not None:
            w = weight_map[mask]
            w_sum = float(w.sum())
            seam_err = float(np.sum(s_diff * w) / w_sum) if w_sum > 1e-6 else float(np.mean(s_diff))
        else:
            seam_err = float(np.mean(s_diff))
    return normal_err, seam_err


def compute_depth_map_error(
    ref_depth: np.ndarray,
    ren_depth_path: Path,
    valid_mask: np.ndarray,
    scaled_w: int,
    scaled_h: int,
    tx: int,
    ty: int,
    weight_map: np.ndarray | None = None,
) -> float:
    ref_h, ref_w = valid_mask.shape
    ren_d_small = load_depth_map_float(ren_depth_path, scaled_w, scaled_h)
    canvas = np.zeros((ref_h, ref_w), dtype=np.float32)
    placed = np.zeros((ref_h, ref_w), dtype=bool)
    src_x0 = max(0, -tx)
    src_y0 = max(0, -ty)
    dst_x0 = max(0, tx)
    dst_y0 = max(0, ty)
    copy_w = min(scaled_w - src_x0, ref_w - dst_x0)
    copy_h = min(scaled_h - src_y0, ref_h - dst_y0)
    if copy_w <= 0 or copy_h <= 0:
        return 1.0
    canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = ren_d_small[
        src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
    ]
    placed[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = True
    mask = valid_mask & placed & (ref_depth > 1e-4) & (canvas > 1e-4)
    if int(mask.sum()) < 16:
        return 1.0
    x = canvas[mask]
    y = ref_depth[mask]
    if float(np.std(x)) < 1e-6:
        return 1.0
    a_mat = np.stack([x, np.ones_like(x)], axis=1)
    coeffs, _, _, _ = np.linalg.lstsq(a_mat, y, rcond=None)
    pred = coeffs[0] * x + coeffs[1]
    err = np.abs(pred - y)
    if weight_map is not None:
        w = weight_map[mask]
        w_sum = float(w.sum())
        if w_sum > 1e-6:
            return float(np.sum(err * w) / w_sum)
    return float(np.mean(err))


def parse_view_weights(raw_weights: list[str]) -> dict[str, float]:
    parsed: dict[str, float] = {}
    for entry in raw_weights:
        if "=" not in entry:
            raise ValueError(f"Invalid --view-weight '{entry}': expected VIEW=WEIGHT")
        view, weight_text = entry.split("=", 1)
        view = view.strip()
        if not view:
            raise ValueError(f"Empty view name in --view-weight '{entry}'")
        weight = float(weight_text.strip())
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError(
                f"Weight for view '{view}' must be a positive finite number, got {weight_text!r}"
            )
        parsed[view] = weight
    return parsed


def parse_ignore_boxes(raw_boxes: list[str]) -> dict[str, list[tuple[float, float, float, float]]]:
    parsed: dict[str, list[tuple[float, float, float, float]]] = {}
    for entry in raw_boxes:
        if "=" not in entry:
            raise ValueError(f"Invalid --ignore-box '{entry}': expected VIEW=X0,Y0,X1,Y1")
        key, coords_text = entry.split("=", 1)
        coords = [float(value.strip()) for value in coords_text.split(",")]
        if len(coords) != 4:
            raise ValueError(f"Invalid --ignore-box '{entry}': expected 4 coordinates")
        parsed.setdefault(key.strip(), []).append((coords[0], coords[1], coords[2], coords[3]))
    return parsed


def resolve_ulam_binary(explicit: str | None) -> str:
    if explicit:
        return explicit
    repo_release = SCRIPT_DIR.parent / "target" / "release" / "ulam"
    if repo_release.exists() and os.access(repo_release, os.X_OK):
        return str(repo_release)
    found = shutil.which("ulam")
    if found:
        return found
    raise FileNotFoundError("Could not locate `ulam` binary (pass --ulam /path/to/ulam)")


def resolve_glbviewer_binary(explicit: str | None) -> str:
    if explicit:
        return explicit
    found = shutil.which("glbviewer")
    if found:
        return found
    raise FileNotFoundError(
        "Could not locate `glbviewer` binary (pass --glbviewer /path/to/glbviewer)"
    )


class SilhouetteFitter:
    def __init__(
        self,
        entry_file: Path,
        modules: list[Path],
        parameters: list[ParameterSpec],
        view_references: list[ViewReference],
        ulam_binary: str,
        glbviewer_binary: str,
        glbviewer_args: list[str],
        render_size: str,
        alpha_threshold: int,
        work_size: int,
        refine_size: int,
        chamfer_weight: float,
        chamfer_p95_weight: float,
        protrusion_weight: float,
        normal_weight: float,
        worst_view_weight: float,
        regularization: float,
        smoothness_weight: float,
        fixed_scale: float | None,
        scale_mode: str,
        lock_scale: bool,
        coarse_overrides: list[tuple[Path, re.Pattern[str], str]],
        timeout_seconds: int,
        verbose: bool,
        work_dir: Path,
        normal_map_weight: float = 0.0,
        depth_map_weight: float = 0.0,
        normal_seam_weight: float = 0.0,
        gate_cmd: str | None = None,
        gate_weight: float = 1.0,
    ) -> None:
        self.entry_file = entry_file
        self.modules = modules
        self.parameters = parameters
        self.view_references = view_references
        self.ulam_binary = ulam_binary
        self.glbviewer_binary = glbviewer_binary
        self.glbviewer_args = glbviewer_args
        self.render_size = render_size
        self.alpha_threshold = alpha_threshold
        self.work_size = work_size
        self.refine_size = refine_size
        self.chamfer_weight = chamfer_weight
        self.chamfer_p95_weight = chamfer_p95_weight
        self.protrusion_weight = protrusion_weight
        self.normal_weight = normal_weight
        self.normal_map_weight = normal_map_weight
        self.depth_map_weight = depth_map_weight
        self.normal_seam_weight = normal_seam_weight
        self.gate_cmd = gate_cmd
        self.gate_weight = gate_weight
        self.worst_view_weight = worst_view_weight
        self.regularization = regularization
        self.smoothness_weight = smoothness_weight
        self.fixed_scale = fixed_scale
        self.scale_mode = scale_mode
        self.fixed_view_scales: dict[str, float] = (
            {view_ref.view: fixed_scale for view_ref in view_references}
            if fixed_scale is not None
            else {}
        )
        self.lock_scale = lock_scale
        self.coarse_overrides_by_file: dict[Path, list[tuple[re.Pattern[str], str]]] = {}
        for source_path, pattern, value in coarse_overrides:
            self.coarse_overrides_by_file.setdefault(source_path, []).append((pattern, value))
        self.timeout_seconds = timeout_seconds
        self.verbose = verbose
        self.work_dir = work_dir

        self.initial_vector = np.array(
            [spec.to_normalized(spec.initial or 0.5 * (spec.minimum + spec.maximum)) for spec in parameters],
            dtype=np.float64,
        )
        self.source_texts: dict[Path, str] = {}
        for spec in parameters:
            if spec.kind == "patch" and spec.source_file is not None:
                if spec.source_file not in self.source_texts:
                    self.source_texts[spec.source_file] = spec.source_file.read_text(encoding="utf-8")
        for source_path in self.coarse_overrides_by_file:
            if source_path not in self.source_texts:
                self.source_texts[source_path] = source_path.read_text(encoding="utf-8")

        self.cache: dict[tuple[float, ...], EvaluationResult] = {}
        self.history: list[dict[str, Any]] = []
        self.evaluation_count = 0
        self.best_result: EvaluationResult | None = None
        self._lock = threading.Lock()
        self._thread_local = threading.local()
        self._workers: list[subprocess.Popen[str]] = []
        self._worker_enabled = True

    def _prepare_module_paths(
        self, param_values: dict[str, float], eval_dir: Path, use_coarse: bool = True
    ) -> list[Path]:
        patches_by_file: dict[Path, list[tuple[ParameterSpec, float]]] = {}
        for spec in self.parameters:
            if spec.kind == "patch" and spec.source_file is not None:
                patches_by_file.setdefault(spec.source_file, []).append((spec, param_values[spec.name]))

        active_coarse = self.coarse_overrides_by_file if use_coarse else {}
        if not patches_by_file and not active_coarse:
            return self.modules

        resolved_modules: list[Path] = []
        for module in self.modules:
            if module in patches_by_file or module in active_coarse:
                patched_text = self.source_texts[module]
                if module in patches_by_file:
                    patched_text = apply_patches_to_text(patched_text, patches_by_file[module])
                if module in active_coarse:
                    patched_text = apply_coarse_overrides_to_text(patched_text, active_coarse[module])
                temp_path = eval_dir / module.name
                temp_path.write_text(patched_text, encoding="utf-8")
                resolved_modules.append(temp_path)
            else:
                resolved_modules.append(module)
        return resolved_modules

    def _compile_model(
        self, param_values: dict[str, float], eval_dir: Path, use_coarse: bool = True
    ) -> Path:
        glb_path = eval_dir / "candidate.glb"
        module_paths = self._prepare_module_paths(param_values, eval_dir, use_coarse=use_coarse)
        command = [
            self.ulam_binary,
            "-o",
            str(glb_path),
            *[str(path) for path in module_paths],
        ]
        for spec in self.parameters:
            if spec.kind == "cli":
                command.extend([f"--{spec.name}", spec.format_value(param_values[spec.name])])

        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        if completed.returncode != 0 or not glb_path.exists():
            raise RuntimeError(
                f"`ulam` failed (exit {completed.returncode}):\n"
                f"command: {' '.join(command)}\n"
                f"stderr: {completed.stderr[-1200:]}"
            )
        return glb_path

    def _get_worker(self) -> subprocess.Popen[str] | None:
        if not self._worker_enabled:
            return None
        proc = getattr(self._thread_local, "worker", None)
        if proc is not None and proc.poll() is None:
            return proc
        try:
            proc = subprocess.Popen(
                [self.glbviewer_binary, "--worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            self._thread_local.worker = proc
            with self._lock:
                self._workers.append(proc)
            return proc
        except OSError:
            self._worker_enabled = False
            return None

    def close_workers(self) -> None:
        with self._lock:
            workers = list(self._workers)
            self._workers.clear()
        for proc in workers:
            if proc.poll() is None:
                try:
                    if proc.stdin is not None:
                        proc.stdin.write(json.dumps({"quit": True}) + "\n")
                        proc.stdin.flush()
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.kill()

    def _render_batches_worker(self, batches: list[list[str]]) -> bool:
        proc = self._get_worker()
        if proc is None or proc.stdin is None or proc.stdout is None:
            return False
        try:
            proc.stdin.write(json.dumps({"batches": batches}) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                return False
            resp = json.loads(line)
            return bool(resp.get("ok"))
        except Exception:
            return False

    def _render_views(
        self,
        glb_path: Path,
        output_paths: list[Path],
        mode_override: str | None = None,
        target_views: list[ViewReference] | None = None,
    ) -> None:
        args = (
            replace_glbviewer_mode(self.glbviewer_args, mode_override)
            if mode_override is not None
            else self.glbviewer_args
        )
        command = [
            self.glbviewer_binary,
            str(glb_path),
            "--size",
            self.render_size,
            *args,
        ]
        views_to_render = target_views if target_views is not None else self.view_references
        for view_ref, output_path in zip(views_to_render, output_paths):
            command.extend(["--view", view_ref.view, "--output", str(output_path)])
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )
        missing = [str(path) for path in output_paths if not path.exists()]
        if completed.returncode != 0 or missing:
            views = ", ".join(view_ref.view for view_ref in views_to_render)
            raise RuntimeError(
                f"`glbviewer` failed for views [{views}] (exit {completed.returncode}):\n"
                f"command: {' '.join(command)}\n"
                f"missing: {missing}\n"
                f"stderr: {completed.stderr[-1200:]}"
            )

    def _resolve_view_scales(
        self,
        image_pairs: list[Any],
        render_masks: list[np.ndarray],
    ) -> list[float]:
        if self.scale_mode == "per-view":
            scales: list[float] = []
            for view_ref, pair, render_mask in zip(
                self.view_references, image_pairs, render_masks
            ):
                with self._lock:
                    locked_scale = self.fixed_view_scales.get(view_ref.view)
                if locked_scale is not None:
                    view_scale = locked_scale
                elif view_ref.ignore_mask is not None:
                    view_scale = solve_masked_shared_scale(
                        [view_ref], [render_mask], self.work_size, self.refine_size
                    )
                else:
                    view_scale = align_renders.solve_shared_scale(
                        [pair], self.work_size, self.refine_size
                    )
                if self.lock_scale and locked_scale is None:
                    with self._lock:
                        self.fixed_view_scales.setdefault(view_ref.view, float(view_scale))
                        view_scale = self.fixed_view_scales[view_ref.view]
                scales.append(float(view_scale))
            return scales

        with self._lock:
            current_fixed_scale = self.fixed_scale
        if current_fixed_scale is not None:
            shared_scale = current_fixed_scale
        elif any(view_ref.ignore_mask is not None for view_ref in self.view_references):
            shared_scale = solve_masked_shared_scale(
                self.view_references, render_masks, self.work_size, self.refine_size
            )
        else:
            shared_scale = align_renders.solve_shared_scale(
                image_pairs, self.work_size, self.refine_size
            )
        if self.lock_scale and current_fixed_scale is None:
            with self._lock:
                if self.fixed_scale is None:
                    self.fixed_scale = float(shared_scale)
                shared_scale = self.fixed_scale
        return [float(shared_scale)] * len(self.view_references)

    def _score_renders(
        self,
        render_paths: list[Path],
        normals_render_paths: dict[str, Path] | None = None,
        depth_render_paths: dict[str, Path] | None = None,
    ) -> tuple[float, float, float, float, float, str, list[ViewScore]]:
        image_pairs = []
        render_masks: list[np.ndarray] = []
        for view_ref, render_path in zip(self.view_references, render_paths):
            render_rgba = np.asarray(Image.open(render_path).convert("RGBA"), dtype=np.uint8)
            render_mask = align_renders.extract_foreground_mask(render_rgba, self.alpha_threshold)
            render_masks.append(render_mask)
            image_pairs.append(
                align_renders.ImagePair(
                    name=view_ref.view_name,
                    render_path=render_path,
                    ref_path=view_ref.reference_path,
                    render_rgba=render_rgba,
                    ref_rgba=view_ref.reference_rgba,
                    render_mask=render_mask,
                    ref_mask=view_ref.reference_mask,
                    ignore_mask=view_ref.ignore_mask,
                )
            )

        view_scales = self._resolve_view_scales(image_pairs, render_masks)

        view_scores: list[ViewScore] = []
        weight_sum = sum(view_ref.weight for view_ref in self.view_references) or 1.0
        weighted_iou = 0.0
        weighted_chamfer = 0.0
        weighted_chamfer_p95 = 0.0
        weighted_normal_error = 0.0
        for view_ref, render_mask, view_scale in zip(
            self.view_references, render_masks, view_scales
        ):
            small_ref, ref_factor = align_renders.downsample_mask(
                view_ref.reference_mask, self.work_size
            )
            scaled_w = max(1, int(round(render_mask.shape[1] * view_scale * ref_factor)))
            scaled_h = max(1, int(round(render_mask.shape[0] * view_scale * ref_factor)))
            scaled_render = align_renders.resize_mask(render_mask, scaled_w, scaled_h)
            tx, ty, iou, _ = align_renders.find_best_translation(small_ref, scaled_render)

            # Place aligned render mask on small_ref grid so ignore_mask applies to both IoU and Chamfer.
            ref_h, ref_w = small_ref.shape
            canvas = np.zeros((ref_h, ref_w), dtype=np.float32)
            src_x0 = max(0, -tx)
            src_y0 = max(0, -ty)
            dst_x0 = max(0, tx)
            dst_y0 = max(0, ty)
            copy_w = min(scaled_w - src_x0, ref_w - dst_x0)
            copy_h = min(scaled_h - src_y0, ref_h - dst_y0)
            if copy_w > 0 and copy_h > 0:
                canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = scaled_render[
                    src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
                ]

            ref_binary = small_ref > 0.5
            ren_binary = canvas > 0.5
            if view_ref.ignore_mask is not None:
                small_ignore = align_renders.resize_mask(
                    view_ref.ignore_mask.astype(np.float32), ref_w, ref_h
                ) > 0.5
                canvas[small_ignore] = 0.0
                ren_binary = canvas > 0.5
                intersection = float(np.logical_and(ref_binary, ren_binary).sum())
                union = float(np.logical_or(ref_binary, ren_binary).sum())
                iou = intersection / union if union > 0.0 else 0.0
            union_count = float(np.logical_or(ref_binary, ren_binary).sum())
            ref_only_pct = (
                100.0 * float(np.logical_and(ref_binary, ~ren_binary).sum()) / union_count
                if union_count > 0.0
                else 0.0
            )
            render_only_pct = (
                100.0 * float(np.logical_and(~ref_binary, ren_binary).sum()) / union_count
                if union_count > 0.0
                else 0.0
            )

            assert view_ref.reference_distance is not None
            assert view_ref.reference_indices is not None
            assert view_ref.reference_normals is not None
            assert view_ref.reference_edges is not None
            chamfer_px, chamfer_p95_px, normal_error = compute_chamfer_metrics(
                view_ref.reference_distance,
                view_ref.reference_indices,
                view_ref.reference_normals,
                view_ref.reference_edges,
                canvas,
                protrusion_weight=self.protrusion_weight,
            )
            # Normalize by foreground bounding-box height (invariant to canvas padding).
            norm_scale = max(1.0, view_ref.reference_height)
            chamfer_norm = chamfer_px / norm_scale
            chamfer_p95_norm = chamfer_p95_px / norm_scale
            valid_mask = (small_ref > 0.5) & (canvas > 0.5)
            normal_map_error = 0.0
            normal_seam_error = 0.0
            if (
                (self.normal_map_weight > 0.0 or self.normal_seam_weight > 0.0)
                and normals_render_paths is not None
                and view_ref.view in normals_render_paths
                and view_ref.reference_normal_map is not None
            ):
                normal_map_error, normal_seam_error = compute_normal_map_error(
                    view_ref.reference_normal_map,
                    normals_render_paths[view_ref.view],
                    valid_mask,
                    scaled_w,
                    scaled_h,
                    tx,
                    ty,
                    weight_map=view_ref.roi_weight_map,
                    compute_seam=self.normal_seam_weight > 0.0,
                )
            depth_map_error = 0.0
            if (
                self.depth_map_weight > 0.0
                and depth_render_paths is not None
                and view_ref.view in depth_render_paths
                and view_ref.reference_depth_map is not None
            ):
                depth_map_error = compute_depth_map_error(
                    view_ref.reference_depth_map,
                    depth_render_paths[view_ref.view],
                    valid_mask,
                    scaled_w,
                    scaled_h,
                    tx,
                    ty,
                    weight_map=view_ref.roi_weight_map,
                )
            view_loss = (
                (1.0 - iou)
                + self.chamfer_weight * chamfer_norm
                + self.chamfer_p95_weight * chamfer_p95_norm
                + self.normal_weight * normal_error
                + self.normal_map_weight * normal_map_error
                + self.normal_seam_weight * normal_seam_error
                + self.depth_map_weight * depth_map_error
            )

            view_scores.append(
                ViewScore(
                    view=view_ref.view,
                    weight=float(view_ref.weight),
                    loss=float(view_loss),
                    iou=float(iou),
                    chamfer_normalized=float(chamfer_norm),
                    chamfer_pixels=float(chamfer_px),
                    chamfer_p95_normalized=float(chamfer_p95_norm),
                    chamfer_p95_pixels=float(chamfer_p95_px),
                    normal_error=float(normal_error),
                    translate_x=int(round(tx / ref_factor)),
                    translate_y=int(round(ty / ref_factor)),
                    scale=float(view_scale),
                    normal_map_error=float(normal_map_error),
                    depth_map_error=float(depth_map_error),
                    normal_seam_error=float(normal_seam_error),
                    ref_only_pct=float(ref_only_pct),
                    render_only_pct=float(render_only_pct),
                )
            )
            normalized_weight = view_ref.weight / weight_sum
            weighted_iou += normalized_weight * iou
            weighted_chamfer += normalized_weight * chamfer_norm
            weighted_chamfer_p95 += normalized_weight * chamfer_p95_norm
            weighted_normal_error += normalized_weight * normal_error

        worst_score = max(view_scores, key=lambda score: score.loss)
        return (
            weighted_iou,
            weighted_chamfer,
            weighted_chamfer_p95,
            weighted_normal_error,
            worst_score.loss,
            worst_score.view,
            view_scores,
        )

    def evaluate(self, normalized_vector: np.ndarray) -> float:
        clipped = np.clip(normalized_vector, 0.0, 1.0)
        cache_key = tuple(round(float(value), 5) for value in clipped)
        with self._lock:
            if cache_key in self.cache:
                return self.cache[cache_key].loss
            self.evaluation_count += 1
            eval_id = self.evaluation_count

        param_values = {
            spec.name: spec.from_normalized(float(value))
            for spec, value in zip(self.parameters, clipped)
        }
        eval_dir = self.work_dir / f"eval_{eval_id:04d}"
        eval_dir.mkdir(parents=True, exist_ok=True)

        start_time = time.monotonic()
        try:
            glb_path = self._compile_model(param_values, eval_dir)
            normals_render_paths: dict[str, Path] | None = None
            n_views: list[ViewReference] = []
            n_paths: list[Path] = []
            if self.normal_map_weight > 0.0 or self.normal_seam_weight > 0.0:
                n_views = [vr for vr in self.view_references if vr.reference_normal_map is not None]
                if n_views:
                    n_paths = [eval_dir / f"{vr.view_name}_view_normals.png" for vr in n_views]
                    normals_render_paths = {vr.view: p for vr, p in zip(n_views, n_paths)}
            depth_render_paths: dict[str, Path] | None = None
            d_views: list[ViewReference] = []
            d_paths: list[Path] = []
            if self.depth_map_weight > 0.0:
                d_views = [vr for vr in self.view_references if vr.reference_depth_map is not None]
                if d_views:
                    d_paths = [eval_dir / f"{vr.view_name}_depth.png" for vr in d_views]
                    depth_render_paths = {vr.view: p for vr, p in zip(d_views, d_paths)}
            # Reuse view-normals/depth alpha masks directly for silhouette alignment instead of
            # paying for a redundant clay render pass on views that already have one.
            missing_views = [
                vr
                for vr in self.view_references
                if not (normals_render_paths and vr.view in normals_render_paths)
                and not (depth_render_paths and vr.view in depth_render_paths)
            ]
            clay_render_paths: dict[str, Path] = {}
            c_paths: list[Path] = []
            if missing_views:
                c_paths = [eval_dir / f"{vr.view_name}.png" for vr in missing_views]
                clay_render_paths = {vr.view: p for vr, p in zip(missing_views, c_paths)}

            def _make_batch(
                views: list[ViewReference],
                paths: list[Path],
                mode_override: str | None = None,
            ) -> list[str]:
                b_args = (
                    replace_glbviewer_mode(self.glbviewer_args, mode_override)
                    if mode_override is not None
                    else self.glbviewer_args
                )
                batch = [str(glb_path), "--size", self.render_size, "-f", *b_args]
                for vr, p in zip(views, paths):
                    batch.extend(["--view", vr.view, "--output", str(p)])
                return batch

            batches: list[list[str]] = []
            if n_views:
                batches.append(_make_batch(n_views, n_paths, "view-normals"))
            if d_views:
                batches.append(_make_batch(d_views, d_paths, "depth"))
            if missing_views:
                batches.append(_make_batch(missing_views, c_paths, None))

            worker_ok = bool(batches) and self._render_batches_worker(batches)
            if not worker_ok:
                if n_views:
                    self._render_views(glb_path, n_paths, mode_override="view-normals", target_views=n_views)
                if d_views:
                    self._render_views(glb_path, d_paths, mode_override="depth", target_views=d_views)
                if missing_views:
                    self._render_views(glb_path, c_paths, target_views=missing_views)

            render_paths = [
                (
                    normals_render_paths[vr.view]
                    if normals_render_paths and vr.view in normals_render_paths
                    else depth_render_paths[vr.view]
                    if depth_render_paths and vr.view in depth_render_paths
                    else clay_render_paths[vr.view]
                )
                for vr in self.view_references
            ]
            (
                mean_iou,
                mean_chamfer,
                mean_chamfer_p95,
                mean_normal_error,
                worst_view_loss,
                worst_view,
                view_scores,
            ) = self._score_renders(
                render_paths,
                normals_render_paths=normals_render_paths,
                depth_render_paths=depth_render_paths,
            )
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            if self.verbose:
                with self._lock:
                    print(f"[eval {eval_id:03d}] FAILED: {error}", file=sys.stderr)
            shutil.rmtree(eval_dir, ignore_errors=True)
            return 10.0

        delta = clipped - self.initial_vector
        reg_penalty = self.regularization * float(np.mean(delta * delta)) if delta.size else 0.0
        if self.smoothness_weight > 0.0 and delta.size >= 3:
            second_diff = delta[2:] - 2.0 * delta[1:-1] + delta[:-2]
            smooth_penalty = self.smoothness_weight * float(np.mean(second_diff * second_diff))
        else:
            smooth_penalty = 0.0
        weight_sum = sum(score.weight for score in view_scores) or 1.0
        mean_map_term = sum(
            (score.weight / weight_sum)
            * (
                self.normal_map_weight * score.normal_map_error
                + self.normal_seam_weight * score.normal_seam_error
                + self.depth_map_weight * score.depth_map_error
            )
            for score in view_scores
        )
        mean_silhouette_loss = (
            (1.0 - mean_iou)
            + self.chamfer_weight * mean_chamfer
            + self.chamfer_p95_weight * mean_chamfer_p95
            + self.normal_weight * mean_normal_error
            + mean_map_term
        )
        silhouette_loss = mean_silhouette_loss + self.worst_view_weight * (
            worst_view_loss - mean_silhouette_loss
        )
        gate_penalty = 0.0
        if self.gate_cmd:
            cmd_text = self.gate_cmd.format(glb=glb_path, eval_dir=eval_dir)
            gate_proc = subprocess.run(
                cmd_text,
                shell=True,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
            parsed_penalty: float | None = None
            for line in reversed(gate_proc.stdout.splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        payload = json.loads(line)
                        if "penalty" in payload:
                            parsed_penalty = max(0.0, float(payload["penalty"]))
                            break
                    except ValueError:
                        pass
            if parsed_penalty is not None:
                gate_penalty = self.gate_weight * parsed_penalty
            elif gate_proc.returncode != 0:
                gate_penalty = self.gate_weight
        loss = silhouette_loss + reg_penalty + smooth_penalty + gate_penalty

        result = EvaluationResult(
            loss=float(loss),
            mean_iou=float(mean_iou),
            mean_chamfer=float(mean_chamfer),
            mean_chamfer_p95=float(mean_chamfer_p95),
            mean_normal_error=float(mean_normal_error),
            worst_view_loss=float(worst_view_loss),
            worst_view=worst_view,
            regularization_penalty=float(reg_penalty),
            smoothness_penalty=float(smooth_penalty),
            parameters=param_values,
            views=view_scores,
            glb_path=glb_path,
            render_paths=render_paths,
        )
        elapsed = time.monotonic() - start_time

        with self._lock:
            self.cache[cache_key] = result
            is_new_best = self.best_result is None or result.loss < self.best_result.loss
            if is_new_best:
                previous_best_dir = (
                    self.best_result.glb_path.parent
                    if self.best_result is not None and self.best_result.glb_path is not None
                    else None
                )
                self.best_result = result
                if previous_best_dir is not None and previous_best_dir != eval_dir:
                    shutil.rmtree(previous_best_dir, ignore_errors=True)
            else:
                shutil.rmtree(eval_dir, ignore_errors=True)

            self.history.append(
                {
                    "eval": eval_id,
                    "loss": round(result.loss, 6),
                    "mean_iou": round(result.mean_iou, 6),
                    "mean_chamfer": round(result.mean_chamfer, 6),
                    "mean_chamfer_p95": round(result.mean_chamfer_p95, 6),
                    "mean_normal_error": round(result.mean_normal_error, 6),
                    "worst_view": result.worst_view,
                    "worst_view_loss": round(result.worst_view_loss, 6),
                    "elapsed_seconds": round(elapsed, 3),
                    "parameters": {k: round(v, 6) for k, v in param_values.items()},
                    "views": [
                        {
                            "view": score.view,
                            "weight": round(score.weight, 6),
                            "loss": round(score.loss, 6),
                            "iou": round(score.iou, 6),
                            "chamfer_normalized": round(score.chamfer_normalized, 6),
                            "chamfer_pixels": round(score.chamfer_pixels, 3),
                            "chamfer_p95_normalized": round(score.chamfer_p95_normalized, 6),
                            "chamfer_p95_pixels": round(score.chamfer_p95_pixels, 3),
                            "normal_error": round(score.normal_error, 6),
                            "normal_map_error": round(score.normal_map_error, 6),
                            "normal_seam_error": round(score.normal_seam_error, 6),
                            "depth_map_error": round(score.depth_map_error, 6),
                            "scale": round(score.scale, 6),
                            "translate_x": score.translate_x,
                            "translate_y": score.translate_y,
                        }
                        for score in view_scores
                    ],
                    "best": is_new_best,
                }
            )

            if self.verbose or is_new_best:
                tag = " *BEST*" if is_new_best else ""
                view_summary = ", ".join(
                    f"{score.view}: loss={score.loss:.4f} IoU={score.iou:.4f} chamfer={score.chamfer_pixels:.1f}px"
                    for score in view_scores
                )
                print(
                    f"[eval {eval_id:03d}] loss={result.loss:.5f} "
                    f"mean_iou={result.mean_iou:.4f} ({view_summary}) {elapsed:.2f}s{tag}"
                )
        return float(loss)

    def run_coordinate_descent(self, max_evals: int, tol: float) -> np.ndarray:
        """Bounded 1D Brent minimization per parameter in alternating passes."""
        current = self.initial_vector.copy()
        current_loss = self.evaluate(current)
        while self.evaluation_count < max_evals:
            round_start_loss = current_loss
            for index in range(len(self.parameters)):
                if self.evaluation_count >= max_evals:
                    break
                remaining = max_evals - self.evaluation_count
                eval_budget = max(3, min(9, remaining))

                def objective_1d(value: float) -> float:
                    candidate = current.copy()
                    candidate[index] = float(value)
                    return self.evaluate(candidate)

                opt = optimize.minimize_scalar(
                    objective_1d,
                    bounds=(0.0, 1.0),
                    method="bounded",
                    options={"maxiter": eval_budget, "xatol": max(1e-3, tol)},
                )
                if float(opt.fun) < current_loss:
                    current[index] = float(np.clip(opt.x, 0.0, 1.0))
                    current_loss = float(opt.fun)
            if round_start_loss - current_loss < tol:
                break
        return current

    def run_cma_es(
        self, max_evals: int, tol: float, seed: int, sigma_init: float, jobs: int = 1
    ) -> np.ndarray:
        """Pure-NumPy Hansen (2016) CMA-ES in normalized [0, 1]^n space."""
        dimension = len(self.parameters)
        if dimension == 1:
            return self.run_coordinate_descent(max_evals=max_evals, tol=tol)

        rng = np.random.default_rng(seed)
        mean = self.initial_vector.copy()
        sigma = float(max(1e-4, sigma_init))

        population_size = max(4, 4 + int(3.0 * math.log(dimension)))
        mu = population_size // 2
        raw_weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1, dtype=np.float64))
        weights = raw_weights / raw_weights.sum()
        mu_eff = 1.0 / float(np.sum(weights * weights))

        c_sigma = (mu_eff + 2.0) / (dimension + mu_eff + 5.0)
        d_sigma = (
            1.0
            + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (dimension + 1.0)) - 1.0)
            + c_sigma
        )
        c_c = (4.0 + mu_eff / dimension) / (dimension + 4.0 + 2.0 * mu_eff / dimension)
        c_1 = 2.0 / ((dimension + 1.3) ** 2 + mu_eff)
        c_mu = min(
            1.0 - c_1,
            2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((dimension + 2.0) ** 2 + mu_eff),
        )
        chi_n = math.sqrt(dimension) * (
            1.0 - 1.0 / (4.0 * dimension) + 1.0 / (21.0 * dimension * dimension)
        )

        path_sigma = np.zeros(dimension, dtype=np.float64)
        path_cov = np.zeros(dimension, dtype=np.float64)
        rotation = np.eye(dimension, dtype=np.float64)
        axis_scales = np.ones(dimension, dtype=np.float64)
        covariance = np.eye(dimension, dtype=np.float64)
        inv_sqrt_cov = np.eye(dimension, dtype=np.float64)

        generation = 0
        while self.evaluation_count < max_evals:
            generation += 1
            remaining = max_evals - self.evaluation_count
            batch_size = population_size if remaining >= population_size else remaining
            if batch_size < 2:
                break

            candidates: list[np.ndarray] = []
            steps: list[np.ndarray] = []
            clipped_list: list[np.ndarray] = []
            boundary_penalties: list[float] = []

            for _ in range(batch_size):
                z = rng.standard_normal(dimension)
                step = rotation @ (axis_scales * z)
                candidate = mean + sigma * step
                clipped = np.clip(candidate, 0.0, 1.0)
                overshoot = candidate - clipped
                candidates.append(candidate)
                steps.append(step)
                clipped_list.append(clipped)
                boundary_penalties.append(0.01 * float(np.dot(overshoot, overshoot)))

            if jobs > 1 and len(clipped_list) > 1:
                with ThreadPoolExecutor(max_workers=min(jobs, len(clipped_list))) as executor:
                    raw_losses = list(executor.map(self.evaluate, clipped_list))
            else:
                raw_losses = [self.evaluate(clipped) for clipped in clipped_list]

            penalized_losses = [
                raw_loss + penalty for raw_loss, penalty in zip(raw_losses, boundary_penalties)
            ]

            order = np.argsort(penalized_losses)
            active_mu = min(mu, len(order))
            if active_mu < mu:
                active_weights = weights[:active_mu]
                active_weights = active_weights / active_weights.sum()
            else:
                active_weights = weights

            selected_steps = np.array([steps[index] for index in order[:active_mu]], dtype=np.float64)
            selected_candidates = np.array(
                [candidates[index] for index in order[:active_mu]], dtype=np.float64
            )
            mean_step = active_weights @ selected_steps
            mean = np.clip(active_weights @ selected_candidates, 0.0, 1.0)

            path_sigma = (1.0 - c_sigma) * path_sigma + math.sqrt(
                c_sigma * (2.0 - c_sigma) * mu_eff
            ) * (inv_sqrt_cov @ mean_step)
            path_sigma_norm = float(np.linalg.norm(path_sigma))

            h_sigma = float(
                (path_sigma_norm / math.sqrt(1.0 - (1.0 - c_sigma) ** (2 * generation)))
                < (1.4 + 2.0 / (dimension + 1.0)) * chi_n
            )
            path_cov = (1.0 - c_c) * path_cov + h_sigma * math.sqrt(
                c_c * (2.0 - c_c) * mu_eff
            ) * mean_step

            delta_h = (1.0 - h_sigma) * c_c * (2.0 - c_c)
            rank_one = np.outer(path_cov, path_cov)
            rank_mu = (selected_steps.T * active_weights) @ selected_steps
            covariance = (
                (1.0 - c_1 - c_mu + c_1 * delta_h) * covariance
                + c_1 * rank_one
                + c_mu * rank_mu
            )
            covariance = 0.5 * (covariance + covariance.T)

            sigma *= math.exp((c_sigma / d_sigma) * (path_sigma_norm / chi_n - 1.0))
            eigenvalues, rotation = np.linalg.eigh(covariance)
            eigenvalues = np.maximum(eigenvalues, 1e-12)
            axis_scales = np.sqrt(eigenvalues)
            inv_sqrt_cov = (rotation / axis_scales) @ rotation.T

            if sigma < tol * 0.1 or float(np.max(axis_scales)) * sigma < tol * 0.1:
                break
        return mean

    def optimize(
        self,
        method: str,
        max_evals: int,
        tol: float,
        seed: int,
        sigma: float = 0.2,
        jobs: int = 1,
    ) -> EvaluationResult:
        # Always evaluate the baseline first.
        self.evaluate(self.initial_vector)
        if len(self.parameters) == 0 or max_evals <= 1:
            assert self.best_result is not None
            return self.best_result

        if method == "coord":
            self.run_coordinate_descent(max_evals=max_evals, tol=tol)
        elif method == "cma-es":
            self.run_cma_es(max_evals=max_evals, tol=tol, seed=seed, sigma_init=sigma, jobs=jobs)
        elif method == "powell":
            optimize.minimize(
                self.evaluate,
                self.initial_vector,
                method="Powell",
                bounds=[(0.0, 1.0)] * len(self.parameters),
                options={"maxfev": max_evals, "ftol": tol, "xtol": tol},
            )
        elif method == "nelder-mead":
            simplex = np.vstack([self.initial_vector] * (len(self.parameters) + 1))
            for index in range(len(self.parameters)):
                step = 0.15 if simplex[index + 1, index] < 0.8 else -0.15
                simplex[index + 1, index] = np.clip(simplex[index + 1, index] + step, 0.0, 1.0)
            optimize.minimize(
                self.evaluate,
                self.initial_vector,
                method="Nelder-Mead",
                bounds=[(0.0, 1.0)] * len(self.parameters),
                options={
                    "initial_simplex": simplex,
                    "maxfev": max_evals,
                    "xatol": tol,
                    "fatol": tol,
                },
            )
        elif method == "de":
            popsize = max(4, min(10, max_evals // max(1, len(self.parameters) * 2)))
            maxiter = max(1, (max_evals // max(1, popsize * len(self.parameters))) - 1)
            optimize.differential_evolution(
                self.evaluate,
                bounds=[(0.0, 1.0)] * len(self.parameters),
                x0=self.initial_vector,
                seed=seed,
                maxiter=maxiter,
                popsize=popsize,
                tol=tol,
                polish=False,
            )
        else:
            raise ValueError(f"Unknown optimization method: {method}")

        assert self.best_result is not None
        return self.best_result

    def apply_best_patches(self, best: EvaluationResult) -> list[Path]:
        patches_by_file: dict[Path, list[tuple[ParameterSpec, float]]] = {}
        for spec in self.parameters:
            if spec.kind == "patch" and spec.source_file is not None:
                patches_by_file.setdefault(spec.source_file, []).append(
                    (spec, best.parameters[spec.name])
                )
        written: list[Path] = []
        for source_file, items in patches_by_file.items():
            original = self.source_texts[source_file]
            updated = apply_patches_to_text(original, items)
            source_file.write_text(updated, encoding="utf-8")
            written.append(source_file)
        return written


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Automatically optimize numeric `.ulam` parameters to fit one or more "
            "reference silhouettes using `ulam`, `glbviewer`, and `align-renders.py`."
        )
    )
    parser.add_argument("model", type=Path, help="Entry `.ulam` script path.")
    parser.add_argument(
        "--view-ref",
        action="append",
        required=True,
        metavar="VIEW=PATH",
        help="Camera view and reference image path (repeatable, e.g. right=examples/head_right_ref.jpeg).",
    )
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="NAME=MIN:MAX",
        help="CLI float parameter passed as `--NAME <val>` to `ulam` (repeatable).",
    )
    parser.add_argument(
        "--let-field",
        action="append",
        default=[],
        metavar="NAME=FILE:FIELD:MIN:MAX[:OCC]",
        help="Patch a record field or top-level `let` numeric literal in a `.ulam` file (repeatable).",
    )
    parser.add_argument(
        "--patch",
        action="append",
        default=[],
        metavar="NAME=FILE:REGEX:MIN:MAX[:OCC]",
        help="Patch capture group 1 of a regex match in a `.ulam` file (repeatable).",
    )
    parser.add_argument(
        "--method",
        choices=("coord", "cma-es", "powell", "nelder-mead", "de"),
        default="coord",
        help="Optimization algorithm (default: coord).",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=0.2,
        help="Initial normalized step size for CMA-ES in [0, 1] space (default: 0.2).",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=max(1, min(8, os.cpu_count() or 1)),
        help="Parallel worker count for CMA-ES generation batches (default: min(8, cpu_count)).",
    )
    parser.add_argument(
        "--max-evals",
        type=int,
        default=40,
        help="Maximum number of compile+render evaluations (default: 40).",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=1e-3,
        help="Convergence tolerance (default: 1e-3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for stochastic optimizers (default: 42).",
    )
    parser.add_argument(
        "--precision",
        type=int,
        default=5,
        help="Decimal places when formatting candidate values (default: 5).",
    )
    parser.add_argument(
        "--chamfer-weight",
        type=float,
        default=1.5,
        help="Weight on normalized mean Chamfer distance (default: 1.5).",
    )
    parser.add_argument(
        "--chamfer-p95-weight",
        type=float,
        default=0.5,
        help="Weight on normalized p95 Chamfer distance so localized webs/notches aren't diluted (default: 0.5).",
    )
    parser.add_argument(
        "--protrusion-weight",
        type=float,
        default=1.0,
        help="Asymmetry weight on outside-mask protrusions (`ren_to_ref`) relative to deficits (default: 1.0 = symmetric).",
    )
    parser.add_argument(
        "--normal-weight",
        type=float,
        default=0.5,
        help="Weight on 2D smoothed contour normal alignment error (`1 - dot(n_ren, n_ref)`) to penalize sharp spikes/cones on rounded curves (default: 0.5).",
    )
    parser.add_argument(
        "--view-normals-ref",
        action="append",
        default=[],
        metavar="VIEW=PATH",
        help="Reference view-space normal map PNG for VIEW (repeatable; used when --normal-map-weight > 0).",
    )
    parser.add_argument(
        "--view-depth-ref",
        action="append",
        default=[],
        metavar="VIEW=PATH",
        help="Reference depth map PNG for VIEW (repeatable; used when --depth-map-weight > 0).",
    )
    parser.add_argument(
        "--normal-map-weight",
        type=float,
        default=0.0,
        help="Weight on interior view-space normal angular error `(1 - dot)/2` inside mask intersection (default: 0.0).",
    )
    parser.add_argument(
        "--normal-seam-weight",
        type=float,
        default=0.0,
        help="Weight on lighting-invariant normal-seam magnitude MAE inside mask intersection (default: 0.0).",
    )
    parser.add_argument(
        "--depth-map-weight",
        type=float,
        default=0.0,
        help="Weight on affine-aligned interior depth MAE inside mask intersection (default: 0.0).",
    )
    parser.add_argument(
        "--flip-ref-normal-y",
        action="store_true",
        help="Flip reference normal green (Y) channel (only needed for legacy -Y-down normal maps; both Marigold and glbviewer use +Y-up).",
    )
    parser.add_argument(
        "--roi-box",
        action="append",
        default=[],
        metavar="VIEW=X0,Y0,X1,Y1[:WEIGHT]",
        help="Normalized [0..1] ROI box weighting normal/depth loss higher on key features (default weight 4.0, repeatable).",
    )
    parser.add_argument(
        "--roi-base-weight",
        type=float,
        default=1.0,
        help="Baseline normal/depth weight for pixels outside --roi-box regions (default: 1.0).",
    )
    parser.add_argument(
        "--view-weight",
        action="append",
        default=[],
        metavar="VIEW=WEIGHT",
        help="Relative positive loss weight for VIEW when optimizing multiple views (default: 1.0 per view, repeatable).",
    )
    parser.add_argument(
        "--gate-cmd",
        default=None,
        help="Optional external validator command template ({glb}, {eval_dir}). Reads JSON {\"penalty\": float} from stdout or applies --gate-weight on non-zero exit.",
    )
    parser.add_argument(
        "--gate-weight",
        type=float,
        default=1.0,
        help="Multiplier applied to --gate-cmd penalty (default: 1.0).",
    )
    parser.add_argument(
        "--worst-view-weight",
        type=float,
        default=0.0,
        help="Blend factor [0..1] adding the worst-view silhouette loss gap above the weighted mean (default: 0.0 = mean only).",
    )
    parser.add_argument(
        "--regularization",
        type=float,
        default=0.0,
        help="L2 penalty weight pulling normalized parameters toward initial values (default: 0.0).",
    )
    parser.add_argument(
        "--smoothness-weight",
        type=float,
        default=0.0,
        help="1D parameter-space second-difference penalty to prevent jagged oscillations without blunting mask corners (default: 0.0).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help="Optional fixed uniform scale instead of solving scale per evaluation.",
    )
    parser.add_argument(
        "--scale-mode",
        choices=("shared", "per-view"),
        default="shared",
        help="Solve one shared uniform scale across all views or an independent scale per view (default: shared).",
    )
    parser.add_argument(
        "--lock-scale",
        action="store_true",
        help="Solve scale (shared or per-view) once on the baseline evaluation and lock it for all subsequent evaluations.",
    )
    parser.add_argument(
        "--coarse-override",
        action="append",
        default=[],
        metavar="FILE:REGEX:VALUE",
        help="Temporary literal override (e.g. lower smooth_union res) applied only during optimization, never on --apply or final export (repeatable).",
    )
    parser.add_argument(
        "--clean-ref",
        action="store_true",
        help="Strip thin construction/grid lines from reference images using `scripts/extract-profile.py`.",
    )
    parser.add_argument(
        "--ignore-box",
        action="append",
        default=[],
        metavar="VIEW=X0,Y0,X1,Y1",
        help="Normalized [0..1] box to ignore in VIEW (or '*') during scoring (repeatable).",
    )
    parser.add_argument(
        "--glbviewer-args",
        default="--ortho --mode clay",
        help="Extra flags forwarded to `glbviewer` (default: '--ortho --mode clay').",
    )
    parser.add_argument(
        "--render-size",
        default="512x512",
        help="Render resolution for optimization evaluations (default: 512x512).",
    )
    parser.add_argument(
        "--alpha-threshold",
        type=int,
        default=16,
        help="Alpha threshold for foreground extraction (default: 16).",
    )
    parser.add_argument(
        "--work-size",
        type=int,
        default=256,
        help="Max image dimension during optimization scoring (default: 256).",
    )
    parser.add_argument(
        "--refine-size",
        type=int,
        default=512,
        help="Max image dimension during shared-scale refinement (default: 512).",
    )
    parser.add_argument("--ulam", default=None, help="Path to `ulam` binary.")
    parser.add_argument("--glbviewer", default=None, help="Path to `glbviewer` binary.")
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Per-command timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "--save-best-glb",
        type=Path,
        default=None,
        help="Copy the best compiled `.glb` to this path.",
    )
    parser.add_argument(
        "--save-diffs",
        type=Path,
        default=None,
        help="Directory to save final visual diff PNGs generated via `align-renders.py`.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Write a JSON summary report including optimization history.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write winning patch parameters back into their `.ulam` source files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate only the baseline parameters and verify matches without optimizing.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print every evaluation instead of only new best improvements.",
    )
    return parser


def save_alignment_diffs(
    fitter: SilhouetteFitter, best: EvaluationResult, output_dir: Path
) -> None:
    if not best.render_paths:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ulam-fit-diffs-") as temp_ref_dir:
        ref_paths: list[Path] = []
        for view_ref in fitter.view_references:
            rgba = view_ref.reference_rgba.copy()
            rgba[..., 3] = (view_ref.reference_mask.astype(np.uint8) * 255)
            temp_ref_path = Path(temp_ref_dir) / f"{view_ref.view_name}_ref.png"
            Image.fromarray(rgba, mode="RGBA").save(temp_ref_path)
            ref_paths.append(temp_ref_path)

        if fitter.scale_mode == "per-view":
            for ref_path, render_path, view_score in zip(
                ref_paths, best.render_paths, best.views
            ):
                command = [
                    sys.executable,
                    str(SCRIPT_DIR / "align-renders.py"),
                    "-o",
                    str(output_dir),
                    "--mode",
                    "both",
                    "--pair",
                    str(render_path),
                    str(ref_path),
                    "--scale",
                    str(view_score.scale),
                ]
                subprocess.run(command, check=True)
            return

        command = [sys.executable, str(SCRIPT_DIR / "align-renders.py"), "-o", str(output_dir), "--mode", "both"]
        for ref_path, render_path in zip(ref_paths, best.render_paths):
            command.extend(["--pair", str(render_path), str(ref_path)])
        if fitter.fixed_scale is not None:
            command.extend(["--scale", str(fitter.fixed_scale)])
        subprocess.run(command, check=True)


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    entry_file = args.model.resolve()
    if not entry_file.exists():
        print(f"Error: model file not found: {entry_file}", file=sys.stderr)
        return 1

    parameters: list[ParameterSpec] = []
    for text in args.param:
        parameters.append(parse_cli_parameter(text, args.precision))
    for text in args.let_field:
        parameters.append(parse_let_field_parameter(text, args.precision))
    for text in args.patch:
        parameters.append(parse_patch_parameter(text, args.precision))

    if not parameters:
        print("Error: specify at least one --param, --let-field, or --patch", file=sys.stderr)
        return 1

    seen_names: set[str] = set()
    for spec in parameters:
        if spec.name in seen_names:
            print(f"Error: duplicate parameter name '{spec.name}'", file=sys.stderr)
            return 1
        seen_names.add(spec.name)

    if args.worst_view_weight < 0.0:
        print("Error: --worst-view-weight must be non-negative", file=sys.stderr)
        return 1

    coarse_overrides = [parse_coarse_override(text) for text in args.coarse_override]
    ignore_boxes = parse_ignore_boxes(args.ignore_box)
    view_weights = parse_view_weights(args.view_weight)
    view_references = prepare_view_references(
        args.view_ref,
        ignore_boxes,
        view_weights,
        args.alpha_threshold,
        args.work_size,
        clean_ref=args.clean_ref,
    )
    normals_ref_paths = parse_view_paths(args.view_normals_ref, "--view-normals-ref")
    depth_ref_paths = parse_view_paths(args.view_depth_ref, "--view-depth-ref")
    roi_boxes = parse_roi_boxes(args.roi_box)
    for view_ref in view_references:
        small_ref, _ = align_renders.downsample_mask(view_ref.reference_mask, args.work_size)
        ref_h, ref_w = small_ref.shape
        if view_ref.view in normals_ref_paths:
            view_ref.normals_ref_path = normals_ref_paths[view_ref.view]
            view_ref.reference_normal_map = load_normal_map_float(
                view_ref.normals_ref_path, ref_w, ref_h, flip_y=args.flip_ref_normal_y
            )
        if view_ref.view in depth_ref_paths:
            view_ref.depth_ref_path = depth_ref_paths[view_ref.view]
            view_ref.reference_depth_map = load_depth_map_float(
                view_ref.depth_ref_path, ref_w, ref_h
            )
        view_roi = roi_boxes.get(view_ref.view, []) + roi_boxes.get("*", [])
        view_ref.roi_weight_map = build_roi_weight_map(
            ref_w, ref_h, view_roi, base_weight=args.roi_base_weight
        )
    modules = read_shebang_modules(entry_file)
    ulam_binary = resolve_ulam_binary(args.ulam)
    glbviewer_binary = resolve_glbviewer_binary(args.glbviewer)
    glbviewer_args = shlex.split(args.glbviewer_args)

    with tempfile.TemporaryDirectory(prefix="ulam-fit-") as temp_dir:
        fitter = SilhouetteFitter(
            entry_file=entry_file,
            modules=modules,
            parameters=parameters,
            view_references=view_references,
            ulam_binary=ulam_binary,
            glbviewer_binary=glbviewer_binary,
            glbviewer_args=glbviewer_args,
            render_size=args.render_size,
            alpha_threshold=args.alpha_threshold,
            work_size=args.work_size,
            refine_size=args.refine_size,
            chamfer_weight=args.chamfer_weight,
            chamfer_p95_weight=args.chamfer_p95_weight,
            protrusion_weight=args.protrusion_weight,
            normal_weight=args.normal_weight,
            worst_view_weight=args.worst_view_weight,
            regularization=args.regularization,
            smoothness_weight=args.smoothness_weight,
            fixed_scale=args.scale,
            scale_mode=args.scale_mode,
            lock_scale=args.lock_scale,
            coarse_overrides=coarse_overrides,
            timeout_seconds=args.timeout,
            verbose=args.verbose,
            work_dir=Path(temp_dir),
            normal_map_weight=args.normal_map_weight,
            depth_map_weight=args.depth_map_weight,
            normal_seam_weight=args.normal_seam_weight,
            gate_cmd=args.gate_cmd,
            gate_weight=args.gate_weight,
        )

        max_evals = 1 if args.dry_run else args.max_evals
        best = fitter.optimize(
            method=args.method,
            max_evals=max_evals,
            tol=args.tol,
            seed=args.seed,
            sigma=args.sigma,
            jobs=max(1, args.jobs),
        )
        baseline = fitter.history[0] if fitter.history else None
        baseline_views = (
            {entry["view"]: entry for entry in baseline.get("views", [])}
            if baseline is not None
            else {}
        )

        print("\n=== Fit Summary ===")
        if baseline is not None:
            print(
                f"Evaluations: {fitter.evaluation_count} | "
                f"loss: {baseline['loss']:.5f} -> {best.loss:.5f} | "
                f"mean IoU: {baseline['mean_iou']:.4f} -> {best.mean_iou:.4f} | "
                f"mean Chamfer: {baseline['mean_chamfer']:.5f} -> {best.mean_chamfer:.5f} | "
                f"worst view: {best.worst_view} ({best.worst_view_loss:.5f})"
            )
        for view_score in best.views:
            base_view = baseline_views.get(view_score.view)
            delta_str = ""
            if base_view is not None:
                delta_str = (
                    f" (IoU {base_view['iou']:.4f}->{view_score.iou:.4f}, "
                    f"loss {base_view['loss']:.4f}->{view_score.loss:.4f})"
                )
            print(
                f"  view={view_score.view} (w={view_score.weight:g}): "
                f"loss={view_score.loss:.4f} IoU={view_score.iou:.4f} "
                f"chamfer={view_score.chamfer_pixels:.2f}px p95={view_score.chamfer_p95_pixels:.2f}px "
                f"normal={view_score.normal_error:.4f} "
                f"scale={view_score.scale:.4f} tx={view_score.translate_x} ty={view_score.translate_y}"
                f"{delta_str}"
            )
            if args.scale_mode == "shared" and (
                (view_score.ref_only_pct < 1.0 and view_score.render_only_pct > 10.0)
                or (view_score.render_only_pct < 1.0 and view_score.ref_only_pct > 10.0)
            ):
                print(
                    f"WARNING: view '{view_score.view}' has severe one-sided scale mismatch "
                    f"(ref_only={view_score.ref_only_pct:.1f}%, render_only={view_score.render_only_pct:.1f}%) "
                    f"under --scale-mode shared. Reference photos may be framed at different zooms; "
                    f"consider --scale-mode per-view.",
                    file=sys.stderr,
                )
        print("Parameters:")
        bound_hits: list[dict[str, Any]] = []
        for spec in parameters:
            initial = spec.initial if spec.initial is not None else 0.0
            final = best.parameters[spec.name]
            delta = final - initial
            normalized = spec.to_normalized(final)
            bound_note = ""
            if normalized <= 0.01:
                bound_note = " [AT LOWER BOUND]"
                bound_hits.append(
                    {
                        "name": spec.name,
                        "side": "lower",
                        "value": final,
                        "bound": spec.minimum,
                        "normalized": round(normalized, 6),
                    }
                )
            elif normalized >= 0.99:
                bound_note = " [AT UPPER BOUND]"
                bound_hits.append(
                    {
                        "name": spec.name,
                        "side": "upper",
                        "value": final,
                        "bound": spec.maximum,
                        "normalized": round(normalized, 6),
                    }
                )
            print(
                f"  {spec.name} ({spec.kind}): {initial:.{args.precision}f} -> "
                f"{final:.{args.precision}f} (delta={delta:+.{args.precision}f}, "
                f"bounds=[{spec.minimum}, {spec.maximum}]){bound_note}"
            )
        if bound_hits:
            names = ", ".join(f"{hit['name']} ({hit['side']})" for hit in bound_hits)
            print(f"Warning: parameter(s) hit search bound (within 1%): {names}")

        fitter.close_workers()
        if fitter.coarse_overrides_by_file and (args.save_best_glb is not None or args.save_diffs is not None):
            final_dir = Path(temp_dir) / "final_full_res"
            final_dir.mkdir(parents=True, exist_ok=True)
            final_glb = fitter._compile_model(best.parameters, final_dir, use_coarse=False)
            final_renders = [final_dir / f"{view_ref.view_name}.png" for view_ref in fitter.view_references]
            fitter._render_views(final_glb, final_renders)
            best.glb_path = final_glb
            best.render_paths = final_renders

        if args.save_best_glb is not None and best.glb_path is not None:
            args.save_best_glb.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best.glb_path, args.save_best_glb)
            print(f"Saved best GLB: {args.save_best_glb}")

        if args.save_diffs is not None:
            save_alignment_diffs(fitter, best, args.save_diffs)
            print(f"Saved diff overlays: {args.save_diffs}")

        applied_files: list[str] = []
        if args.apply and not args.dry_run:
            written = fitter.apply_best_patches(best)
            applied_files = [str(path) for path in written]
            if written:
                print(f"Applied patches to: {', '.join(applied_files)}")
            else:
                cli_flags = " ".join(
                    f"--{spec.name} {spec.format_value(best.parameters[spec.name])}"
                    for spec in parameters
                    if spec.kind == "cli"
                )
                print(f"No patch parameters to apply. Winning CLI flags: {cli_flags}")

        if args.report is not None:
            def _json_value(value: Any) -> Any:
                if isinstance(value, Path):
                    return str(value)
                if isinstance(value, list):
                    return [_json_value(item) for item in value]
                if isinstance(value, dict):
                    return {str(k): _json_value(v) for k, v in value.items()}
                return value

            config = {key: _json_value(value) for key, value in sorted(vars(args).items())}
            config["argv"] = sys.argv[1:]
            report = {
                "model": str(entry_file),
                "method": args.method,
                "config": config,
                "evaluations": fitter.evaluation_count,
                "baseline": baseline,
                "best": {
                    "loss": best.loss,
                    "mean_iou": best.mean_iou,
                    "mean_chamfer": best.mean_chamfer,
                    "mean_chamfer_p95": best.mean_chamfer_p95,
                    "mean_normal_error": best.mean_normal_error,
                    "worst_view": best.worst_view,
                    "worst_view_loss": best.worst_view_loss,
                    "scale_mode": args.scale_mode,
                    "regularization_penalty": best.regularization_penalty,
                    "smoothness_penalty": best.smoothness_penalty,
                    "parameters": best.parameters,
                    "views": [
                        {
                            "view": score.view,
                            "weight": score.weight,
                            "loss": score.loss,
                            "iou": score.iou,
                            "chamfer_normalized": score.chamfer_normalized,
                            "chamfer_pixels": score.chamfer_pixels,
                            "chamfer_p95_normalized": score.chamfer_p95_normalized,
                            "chamfer_p95_pixels": score.chamfer_p95_pixels,
                            "normal_error": score.normal_error,
                            "scale": score.scale,
                            "translate_x": score.translate_x,
                            "translate_y": score.translate_y,
                        }
                        for score in best.views
                    ],
                },
                "applied_files": applied_files,
                "bound_hits": bound_hits,
                "history": fitter.history,
            }
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"Saved report: {args.report}")

        fitter.close_workers()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

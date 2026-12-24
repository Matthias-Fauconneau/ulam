#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pillow"]
# ///
from collections import deque
from pathlib import Path
import numpy as np
from PIL import Image


def split_orthos(
    input_path: str | Path,
    out_dir: str | Path = "ortho_out",
    white_threshold: int = 248,
    grid_threshold: int = 205,
    pad: int = 8,
    make_alpha: bool = True,
    expected_views: int = 4,
    names: tuple[str, ...] | None = None,
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    img = Image.open(input_path).convert("RGBA")
    arr = np.array(img, dtype=np.uint8)
    h, w, _ = arr.shape

    # Mask of foreground subjects (ignoring existing alpha borders if opaque, or grid lines)
    has_alpha = arr[:, :, 3].min() < 255
    if has_alpha:
        fg = arr[:, :, 3] > 16
    else:
        rgb = arr[:, :, :3]
        # Treat light/neutral grid lines and near-white background as non-foreground
        # for column-span detection so continuous grids don't bridge views.
        gray = rgb.mean(axis=2)
        chroma = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
        is_grid_or_bg = (gray >= grid_threshold) & (chroma <= 18)
        fg = ~is_grid_or_bg

    # Remove thin 1D grid-line artifacts before projecting columns
    # (keeps solid subjects while dropping sparse dashed/hairline columns)
    col_fg_count = fg.sum(axis=0)
    col_has_fg = col_fg_count > max(12, int(h * 0.04))

    spans: list[tuple[int, int]] = []
    start = None
    for x in range(w):
        if col_has_fg[x] and start is None:
            start = x
        elif not col_has_fg[x] and start is not None:
            spans.append((start, x))
            start = None
    if start is not None:
        spans.append((start, w))

    # Merge tiny gaps (e.g. stray specular/anti-aliased columns)
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and (s - merged[-1][1]) < 24:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    # Fallback: if a continuous dark/heavy grid still merged views, split at local minima
    if len(merged) != expected_views:
        # Use low-chroma darkness as a fallback signal when grid lines are darker
        if not has_alpha:
            rgb = arr[:, :, :3]
            dark_fg = (rgb.min(axis=2) < white_threshold)
            profile = dark_fg.sum(axis=0).astype(np.float32)
            kernel = np.ones(15, dtype=np.float32) / 15.0
            smooth = np.convolve(profile, kernel, mode="same")
            # Find spans above a fraction of the median peak
            thresh = max(12.0, float(np.percentile(smooth, 60)) * 0.35)
            active = smooth > thresh
            fb_spans: list[tuple[int, int]] = []
            s = None
            for x in range(w):
                if active[x] and s is None:
                    s = x
                elif not active[x] and s is not None:
                    fb_spans.append((s, x))
                    s = None
            if s is not None:
                fb_spans.append((s, w))
            fb_merged: list[tuple[int, int]] = []
            for a, b in fb_spans:
                if fb_merged and (a - fb_merged[-1][1]) < 24:
                    fb_merged[-1] = (fb_merged[-1][0], b)
                else:
                    fb_merged.append((a, b))
            if len(fb_merged) == expected_views:
                merged = fb_merged
            else:
                raise RuntimeError(
                    f"Expected {expected_views} views, found {len(merged)}: {merged} "
                    f"(fallback found {len(fb_merged)}: {fb_merged})"
                )
        else:
            raise RuntimeError(f"Expected {expected_views} views, found {len(merged)}: {merged}")

    # Shared Y bounds from the actual subjects (ignoring ruler/grid edges)
    row_fg_count = fg.sum(axis=1)
    ys = np.where(row_fg_count > max(8, int(w * 0.02)))[0]
    if ys.size == 0:
        ys = np.where(fg.any(axis=1))[0]
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + 1 + pad)

    if names is None:
        if expected_views == 4:
            names = ("front", "three_quarter", "right", "back")
        elif expected_views == 3:
            names = ("back", "front", "right")
        else:
            names = tuple(f"view_{i}" for i in range(expected_views))

    for name, (x_start, x_end) in zip(names, merged):
        x0 = max(0, x_start - pad)
        x1 = min(w, x_end + pad)

        crop = Image.fromarray(arr[y0:y1, x0:x1].copy(), mode="RGBA")

        if make_alpha and not has_alpha:
            crop = flood_fill_alpha(crop, tol=max(18, 255 - grid_threshold))

        crop.save(out / f"{name}.png")
        print(f"Saved {out / f'{name}.png'}  box=({x0}, {y0}, {x1}, {y1})")


def flood_fill_alpha(img: Image.Image, tol: int = 18) -> Image.Image:
    """Flood-fills background and connected grid lines from the border to alpha=0."""
    arr = np.array(img, dtype=np.uint8)
    h, w, _ = arr.shape
    rgb = arr[:, :, :3].astype(np.int16)

    # Sample border pixels to pick the brightest neutral background reference
    border_pixels = np.concatenate(
        [rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0
    )
    bg_ref = border_pixels[np.argmax(border_pixels.mean(axis=1))]

    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()

    def is_bg_or_grid(y: int, x: int) -> bool:
        px = rgb[y, x]
        chroma = int(px.max() - px.min())
        # Light neutral pixels (background + faint/dashed grid)
        if px.mean() >= 255 - tol and chroma <= 18:
            return True
        return bool(np.max(np.abs(px - bg_ref)) <= tol)

    for x in range(w):
        for y in (0, h - 1):
            if not visited[y, x] and is_bg_or_grid(y, x):
                visited[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if not visited[y, x] and is_bg_or_grid(y, x):
                visited[y, x] = True
                q.append((y, x))

    while q:
        y, x = q.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_bg_or_grid(ny, nx):
                visited[ny, nx] = True
                q.append((ny, nx))

    arr[visited, 3] = 0
    return Image.fromarray(arr, mode="RGBA")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        raise SystemExit(f"Usage: {Path(sys.argv[0]).name} <image> [out_dir] [views]")

    out_dir = sys.argv[2] if len(sys.argv) > 2 else "ortho_out"
    views = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    split_orthos(sys.argv[1], out_dir=out_dir, expected_views=views)

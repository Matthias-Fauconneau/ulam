#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "pillow"]
# ///
from pathlib import Path
import numpy as np
from PIL import Image


def split_orthos(
    input_path: str | Path,
    out_dir: str | Path = "ortho_out",
    white_threshold: int = 248,
    pad: int = 8,
    make_alpha: bool = True,
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    img = Image.open(input_path).convert("RGBA")
    arr = np.array(img, dtype=np.uint8)
    h, w, _ = arr.shape

    # Mask of non-background pixels (or existing alpha if already transparent)
    has_alpha = arr[:, :, 3].min() < 255
    if has_alpha:
        fg = arr[:, :, 3] > 16
    else:
        rgb = arr[:, :, :3]
        near_white = (
            (rgb[:, :, 0] >= white_threshold)
            & (rgb[:, :, 1] >= white_threshold)
            & (rgb[:, :, 2] >= white_threshold)
        )
        fg = ~near_white

    # Group foreground columns into the 3 views (back, front, right)
    col_has_fg = fg.any(axis=0)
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

    # Merge tiny gaps (e.g. stray specular/anti-aliased columns) if >3 components
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and (s - merged[-1][1]) < 24:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    if len(merged) != 3:
        raise RuntimeError(f"Expected 3 views, found {len(merged)}: {merged}")

    # Shared Y bounds so collar & hem stay aligned at the exact same scale
    ys = np.where(fg.any(axis=1))[0]
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + 1 + pad)

    names = ("back", "front", "right")
    for name, (x_start, x_end) in zip(names, merged):
        x0 = max(0, x_start - pad)
        x1 = min(w, x_end + pad)

        crop = Image.fromarray(arr[y0:y1, x0:x1].copy(), mode="RGBA")

        if make_alpha and not has_alpha:
            crop = flood_fill_alpha(crop, tol=18)

        crop.save(out / f"{name}.png")
        print(f"Saved {out / f'{name}.png'}  box=({x0}, {y0}, {x1}, {y1})")


def flood_fill_alpha(img: Image.Image, tol: int = 18) -> Image.Image:
    """Flood-fills background connected to the border to alpha=0."""
    from collections import deque

    arr = np.array(img, dtype=np.uint8)
    h, w, _ = arr.shape
    rgb = arr[:, :, :3].astype(np.int16)

    bg_ref = rgb[0, 0]
    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()

    def is_bg(y: int, x: int) -> bool:
        return bool(np.max(np.abs(rgb[y, x] - bg_ref)) <= tol)

    for x in range(w):
        for y in (0, h - 1):
            if not visited[y, x] and is_bg(y, x):
                visited[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if not visited[y, x] and is_bg(y, x):
                visited[y, x] = True
                q.append((y, x))

    while q:
        y, x = q.popleft()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_bg(ny, nx):
                visited[ny, nx] = True
                q.append((ny, nx))

    arr[visited, 3] = 0
    return Image.fromarray(arr, mode="RGBA")

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        raise SystemExit(f"Usage: {Path(sys.argv[0]).name} <image> [out_dir]")

    out_dir = sys.argv[2] if len(sys.argv) > 2 else "ortho_out"
    split_orthos(sys.argv[1], out_dir=out_dir)
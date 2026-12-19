---
name: visual-inspect
description: >-
  3D sculpting and visual inspection workflow for `.ulam` models. Use whenever
  authoring, refining, or matching `.ulam` geometry against a reference image
  (animals, characters, props, vehicles, or architecture) so 3D form,
  silhouette, and proportions are verified with `--mode normals`, `--mode clay`,
  multi-angle views, `--hide-part`, and reference comparisons.
---

# `.ulam` Sculpting & 3D Inspection Workflow

Never evaluate 3D geometry from a single lit front render. Smooth shading, texture, and low-contrast albedo hide depth, protrusions, overhangs, recesses, and plane transitions.

## 1. Multi-Angle References
- Gather **at least 2–3 angles** (e.g., front, 3/4, and side profile) via `search_web` + `curl` (unsandboxed) into the scratch directory, and inspect them with `read_file`.
- A single 3/4 photo leaves depth along the view axis ambiguous.

## 2. Multi-Mode Contact Sheets (`lit` + `normals` + `clay`)
Run `scripts/audit-glb.py` for instant static GLB checks (`alphaMode`, `alphaCutoff`, `TEXCOORD_0`, bound textures — exits non-zero on missing UVs) and `scripts/render-compare.py` after each meaningful geometry change:

```bash
python3 scripts/audit-glb.py examples/<name>.glb
python3 scripts/render-compare.py examples/<name>.glb \
  -o /tmp/<name>_sheet.png \
  --views "front;25,10;right"
```

- **`--mode normals` / `--mode view-normals`**: `--mode normals` maps world-space orientation (`n.x, n.z, n.y` -> RGB); `--mode view-normals` maps camera-space normals (`R=+X right, G=+Y down, B=+Z toward camera`), matching `vision-map.py` `ref normals` for direct 1:1 comparison.
- **`--mode clay`**: Neutral matte gray with directional lighting and shadows; use it to read volume, overhangs, and subtle curvature.
- **`--mode depth`**: View-space proximity (`1.0` near, `0.0` far; 16-bit grayscale).
- **`--mode lit`**: Checks final albedo, roughness, and shadow readability.
- **`--ortho`**: Removes perspective foreshortening when checking proportions and profiles.

## 3. Part Isolation & Reference Comparison
- Inspect submesh names with `glbviewer --list-parts examples/<name>.glb` and skeleton joints with `glbviewer --list-joints examples/<name>.glb`.
- Use `--hide-part <PART,...>` to strip occluding outer layers (shells, foliage, fur, clothing, canopies) and inspect the underlying structure directly.
- Use `--frame-part <PART,...>` to frame sub-assemblies without selection highlighting (or `--part <PART,...>` to frame + highlight), `--pose <JOINT=YAW,PITCH[,ROLL]>` to match a rigged model's head/limb pose to the reference, `--zoom` / `--target X,Y,Z` to zoom in, and `--ref` + `--ref-view` + `--ref-crop` + `--render-crop` for 1:1 scale comparison.
- **Automated pose & camera alignment (`align-glb`)**: When matching a reference image, run `align-glb` to solve camera view, FOV, and joint poses rather than guessing them by hand (use `BypassSandbox: true` if CUDA needs `libdevice.10.bc`). Roll defaults to `0` (pass `--search-roll` if the subject is tilted), joint sweeps default to `±50°` yaw / `±20°` pitch (`--pose-yaw-range` / `--pose-pitch-range`), and `align-glb` automatically caches the solved `--view ... --fov ... --pose ...` flags to `<model>.pose` (override with `--pose-out`):

```bash
align-glb examples/<name>.glb <ref_image> [--pose-joints <j1,j2>] -o /tmp/<name>_aligned.png
```

  Replay the cached `.pose` directly in `scripts/render-compare.py` via `--pose-file` (which sets `--ref-view`, `--fov`, and `--pose`) without re-running `align-glb` unless the reference or major proportions change:

```bash
python3 scripts/render-compare.py examples/<name>.glb \
  -o /tmp/<name>_detail.png \
  --views "front;25,10;right" \
  --pose-file examples/<name>.pose \
  --ref <ref_image> \
  --ref-crop <x0,y0,x1,y1> --render-crop <x0,y0,x1,y1>
```

- `scripts/render-compare.py` pre-smooths the reference (`--ref-edge-blur`, default `2.0`) before computing Sobel edges so `ref edges` highlights macro contours instead of surface texture noise.
- Use `--no-sheet` when iterating on a single `--ref` comparison to skip rendering the full multi-view contact sheet.
- Use `--prev <old.png>` to report before/after pixel diff (`mean_abs`, `changed%`, `<name>_diff.png`) and flag near-zero changes.
- **Never rationalize an invisible change**: If a texture, alpha mask, material, or shader edit does not produce an obvious visual difference, run `scripts/audit-glb.py` and render a tight close-up before attributing it to resolution, distance, or antialiasing.
- Reference comparisons include an **`overlay (ref=cyan, clay=red)`** contour panel (highlights proportion/silhouette mismatches immediately) and a **`palette`** panel (dark-to-light foreground luminance quantiles for `reference` vs. `lit`).
- Pass `--vision-map` (with `BypassSandbox: true`, since `scripts/vision-map.py` uses `/opt/ml-venv/bin/python` and `/var/cache/huggingface` offline) to generate `DepthPro` `ref depth` and `ref normals` panels on the cropped `--ref` (or pass precomputed `.png`/`.exr` maps via `--ref-depth` / `--ref-normals`). Always crop tightly with `--ref-crop` or `--vision-detect` so background depth does not compress the subject's depth range.

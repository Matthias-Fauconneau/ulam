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
- **When reference angles are missing**:
  - **Side profile**: search `<species/subject> side profile photo` (or `standing side view full body`) to verify snout protrusion, spine/belly curve, and leg stance.
  - **Straight front / close-up face**: search `<species/subject> front view close up portrait` to verify eye spacing, brow width, ear placement, and jaw symmetry.
  - **Rear / dorsal / top-down**: search `<species/subject> back view` or `aerial / overhead view` to check pelvis width, tail root, and shoulder taper.
  - **Consistency rule**: prefer neutral standing poses and even daylight over dramatic wide-angle shots (which distort proportions) or heavy occlusion (tall grass, shadows). Check image dimensions and crop out unrelated scenery before running `marigold-depth.py` / `marigold-normals.py` or `render-compare.rs`.

## 2. Multi-Mode Contact Sheets (`lit` + `normals` + `clay`)
Run `scripts/audit-glb.py` for instant static GLB checks (`alphaMode`, `alphaCutoff`, `TEXCOORD_0`, bound textures — exits non-zero on missing UVs) and `scripts/render-compare.rs` after each meaningful geometry change:

```bash
python3 scripts/audit-glb.py examples/<name>.glb
CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=/tmp/ulam-render-compare-target ./scripts/render-compare.rs examples/<name>.glb \
  -o /tmp/<name>_sheet.png \
  --views "front;25,10;right"
```
(In sandboxed environments where the global cargo target lock is read-only or network is blocked, prefix `render-compare.rs` with `CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=/tmp/ulam-render-compare-target`.)

- **`--mode normals` / `--mode view-normals`**: `--mode normals` maps world-space orientation (`n.x, n.z, n.y` -> RGB); `--mode view-normals` maps camera-space normals (`R=+X right, G=+Y up, B=+Z toward camera`), matching Marigold `ref normals` for direct 1:1 comparison.
- **`--mode clay`**: Neutral matte gray with directional lighting and shadows; use it to read volume, overhangs, and subtle curvature.
- **`--mode depth`**: View-space proximity (`1.0` near, `0.0` far; 16-bit grayscale).
- **`--mode lit`**: Checks final albedo, roughness, and shadow readability.
- **`--ortho`**: Removes perspective foreshortening when checking proportions and profiles.

### Multi-View Reference Contact Sheet (`--ortho` + `--fit-bbox`)
Prefer `scripts/render-compare.rs` over custom Python stitching for multi-view `ref` / `ref-normals` grids. Pass `--ortho` for orthographic alignment and `--fit-bbox` to auto-crop both `--view-ref` and `--view-ref-normals` tightly to the foreground cutout bounding box:

```bash
CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=/tmp/ulam-render-compare-target ./scripts/render-compare.rs examples/<name>.glb \
  -o /tmp/<name>_ortho_sheet.png \
  --ortho --fit-bbox \
  --views "right;28,6;front;30,-10" \
  --columns "ref,lit,ref-normals,view-normals" \
  --view-ref "right=examples/<name>_right_ref.png" \
  --view-ref "28,6=examples/<name>_three_quarter_ref.png" \
  --view-ref "front=examples/<name>_front_ref.png"
```
- **Automatic Marigold cache (`ref-normals` and `ref-depth`)**: **Do not** run `scripts/marigold-normals.py` or `scripts/marigold-depth.py` manually for contact sheets. Whenever `--columns` includes `ref-normals` or `ref-depth` and `--view-ref-normals` / `--view-ref-depth` is omitted for a view, `scripts/render-compare.rs` automatically runs Marigold once and caches the result under `$XDG_CACHE_HOME/ulam/crop-cache/ref-{normals,depth}-<sha256[:24]>.png` (default `~/.cache/ulam/crop-cache/`, keyed by canonical path, file size, and mtime). On a cold cache, run `render-compare.rs` with `BypassSandbox: true` if GPU access is needed; subsequent runs hit the cache directly.
- Each `--view-ref`, `--view-ref-normals`, or `--view-ref-depth` entry is matched to its exact camera view; views without a reference leave the ref columns blank. Pass `--view-ref-crop VIEW=x0,y0,x1,y1` to pre-crop before `--fit-bbox` (the crop bbox scales proportionally onto cached Marigold maps).

## 3. Part Isolation & Reference Comparison
- Inspect submesh names with `glbviewer --list-parts examples/<name>.glb` and skeleton joints with `glbviewer --list-joints examples/<name>.glb`.
- Use `--hide-part <PART,...>` to strip occluding outer layers (shells, foliage, fur, clothing, canopies) and inspect the underlying structure directly.
- Use `--frame-part <PART,...>` to frame sub-assemblies without selection highlighting (or `--part <PART,...>` to frame + highlight), `--pose <JOINT=YAW,PITCH[,ROLL]>` to match a rigged model's head/limb pose to the reference, `--zoom` / `--target X,Y,Z` to zoom in, and `--ref` + `--ref-view` + `--ref-crop` + `--render-crop` for 1:1 scale comparison.
- **Symmetric landmark framing (`--crop-prompt`)**: Run `scripts/crop.rs --union` on **both** the reference photo and the aligned `lit` render so both crops track the same anatomical landmarks automatically (pass `--crop-keep` so a competing whole-body class like `"lion."` absorbs the full-body query without entering the union):

```bash
./scripts/render-compare.rs examples/<name>.glb \
  -o /tmp/<name>_face.png \
  --no-sheet --size 1024x768 \
  --pose-file examples/<name>.pose \
  --ref examples/<name>.jpg \
  --crop-prompt "lion. snout. eyes." \
  --crop-keep snout --crop-keep eyes \
  --crop-pad 0.35 --crop-threshold 0.15
```

- **Quantitative proportion ratios**: When running `scripts/crop.rs --union` directly, stdout prints each kept detection (`x1,y1,x2,y2,score,label`) before the final padded union row. Compute scale-invariant ratios on both the reference photo and the aligned render to catch subtle sculpting drift alongside the visual `overlay`:
  - `eye_spacing / face_height` (center-to-center distance between left/right `eyes` boxes ÷ union height)
  - `snout_width / eye_spacing` (`snout` box width ÷ eye spacing)
  - `eye_to_snout_y / face_height` (vertical drop from eye center line to `snout` center ÷ union height)
  - Compare these ratios before/after geometry edits; pair any front close-up with `--views "front;25,10;right"` in `--mode clay` / `--mode view-normals` and `--hide-part` on occluding fur/mane shells to verify protrusion and underlying skull volume.
- **Automated pose & camera alignment (`align-glb`)**: When matching a reference image, run `align-glb` to solve camera view, FOV, and joint poses rather than guessing them by hand (use `BypassSandbox: true` if CUDA needs `libdevice.10.bc`). Roll defaults to `0` (pass `--search-roll` if the subject is tilted), joint sweeps default to `±50°` yaw / `±20°` pitch (`--pose-yaw-range` / `--pose-pitch-range`), and `align-glb` automatically caches the solved `--view ... --fov ... --pose ...` flags to `<model>.pose` (override with `--pose-out`):

```bash
align-glb examples/<name>.glb <ref_image> [--pose-joints <j1,j2>] -o /tmp/<name>_aligned.png
```

  Replay the cached `.pose` directly in `scripts/render-compare.rs` via `--pose-file` (which sets `--ref-view`, `--fov`, and `--pose`) without re-running `align-glb` unless the reference or major proportions change:

```bash
./scripts/render-compare.rs examples/<name>.glb \
  -o /tmp/<name>_detail.png \
  --views "front;25,10;right" \
  --pose-file examples/<name>.pose \
  --ref <ref_image> \
  --ref-crop <x0,y0,x1,y1> --render-crop <x0,y0,x1,y1>
```

- `scripts/render-compare.rs` pre-smooths the reference (`--ref-edge-blur`, default `2.0`) before computing Sobel edges so `ref edges` highlights macro contours instead of surface texture noise.
- Use `--no-sheet` when iterating on a single `--ref` comparison to skip rendering the full multi-view contact sheet.
- Use `--prev <old.png>` to report before/after pixel diff (`mean_abs`, `changed%`, `<name>_diff.png`) and flag near-zero changes.
- **Never rationalize an invisible change**: If a texture, alpha mask, material, or shader edit does not produce an obvious visual difference, run `scripts/audit-glb.py` and render a tight close-up before attributing it to resolution, distance, or antialiasing.
- **Deterministic contour extraction (prefer over eyeballing PNGs)**: When matching orthographic silhouettes, extract outer boundaries from the reference alpha mask (e.g., via `numpy`/`scipy` extrema or peak detection) and invert pixels back to object-space coordinates before tuning curves manually. Pair with `glbviewer --ortho --ortho-grid` to read world-space coordinates directly, and `scripts/align-renders.py --zones auto --model <GLB>` to score per-zone overhang (`inside_ref%`, `overhang_px`) via `--only-part --keep-full-bounds --no-trim`.
- Reference comparisons include an **`overlay (ref=cyan, clay=red)`** contour panel (highlights proportion/silhouette mismatches immediately) and a **`palette`** panel (dark-to-light foreground luminance quantiles for `reference` vs. `lit`).
- Pass `--vision-map` (with `BypassSandbox: true` when GPU/cache access is needed) to run `scripts/marigold-depth.py` and `scripts/marigold-normals.py` on the cropped `--ref` to generate `ref depth` and `ref normals` panels (or pass precomputed `.png`/`.exr` maps via `--ref-depth` / `--ref-normals`). Always crop tightly with `--ref-crop` or `--crop-prompt` so background depth does not compress the subject's depth range.

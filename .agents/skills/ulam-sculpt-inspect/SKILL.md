---
name: ulam-sculpt-inspect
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
Run `scripts/inspect_model.py` after each meaningful geometry change:

```bash
python3 scripts/inspect_model.py examples/<name>.glb \
  -o /tmp/<name>_sheet.png \
  --views "front;25,10;right"
```

- **`--mode normals`**: Maps surface orientation (`n.x, n.z, n.y` -> RGB) without albedo or lighting bias; use it to judge plane boundaries, bevels, ridges, and unintended puffiness.
- **`--mode clay`**: Neutral matte gray with directional lighting and shadows; use it to read volume, overhangs, and subtle curvature.
- **`--mode lit`**: Checks final albedo, roughness, and shadow readability.
- **`--ortho`**: Removes perspective foreshortening when checking proportions and profiles.

## 3. Part Isolation & Reference Comparison
- Inspect submesh names with `glbviewer --list-parts examples/<name>.glb`.
- Use `--hide-part <PART,...>` to strip occluding outer layers (shells, foliage, fur, clothing, canopies) and inspect the underlying structure directly.
- Use `--part <PART,...>`, `--zoom`, and `--target X,Y,Z` to frame sub-assemblies, and pair `--ref` with `--ref-view`, `--ref-crop`, and `--render-crop` for 1:1 scale comparison:

```bash
python3 scripts/inspect_model.py examples/<name>.glb \
  -o /tmp/<name>_detail.png \
  --views "front;25,10;right" \
  --zoom <ZOOM> --target <X,Y,Z> \
  --ref <ref_image> --ref-view <YAW,PITCH> \
  --ref-crop <x0,y0,x1,y1> --render-crop <x0,y0,x1,y1>
```

- `scripts/inspect_model.py` pre-smooths the reference (`--ref-edge-blur`, default `2.0`) before computing Sobel edges so `ref edges` highlights macro contours instead of surface texture noise.
- Pass `--vision-map` (with `BypassSandbox: true`, since `scripts/vision-map.py` uses `/opt/ml-venv/bin/python` and `/var/cache/huggingface` offline) to generate `DepthPro` `ref depth` and `ref normals` panels on the cropped `--ref` (or pass precomputed `.png`/`.exr` maps via `--ref-depth` / `--ref-normals`). Always crop tightly with `--ref-crop` or `--vision-detect` so background depth does not compress the subject's depth range.

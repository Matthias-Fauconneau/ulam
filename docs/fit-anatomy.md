# 3D Anatomy Fitting (`fit_anatomy`)

`fit_anatomy` is a pure-Rust CLI tool that fits the layered anatomy in `examples/skeleton_flesh.ulam` (`skeleton`, `muscles`, `fascia`, and `morph_wrap_mesh` skin) directly against a 3D OpenUSD target mesh such as `examples/human.usdc`.

Unlike [`scripts/fit-views.py`](fit-views.md) (which fits 2D orthographic silhouettes from reference images), `fit_anatomy` optimizes directly in 3D using:

- **Direct OpenUSD loading** via `openusd` (matching `viewer/`—no Python, `usd-core`, or Blender required).
- **Real `.ulam` layer loading** (`load_baseline_layers`) so baseline evaluation and Stage 3 soft-tissue fitting operate directly on the actual `skeleton`, `muscles`, and `fascia` meshes produced by `examples/skeleton_flesh.ulam`.
- **Exact skin wrapping** via `ulam::morph_wrap::morph_wrap_surface_adaptive` followed by Laplacian smoothing.
- **Bidirectional 3D scoring** via `parry3d` BVH (`skin → target` RMSE/p95, `target → skin` RMSE, surface normal alignment, and per-region signed bias).
- **3-ray majority bone-in-skin clearance** (`+X`, `-X`, `+Z`) to avoid single-ray grazing artifacts around thin creases.

## Build

`fit_anatomy` is gated behind the optional `fit` Cargo feature so normal `ulam` compiler builds stay lean:

```bash
cargo build --release --features fit --bin fit_anatomy --offline
```

## Quickstart

### 1. Measure the current `.ulam` model against `human.usdc`

Evaluates the actual `skeleton_flesh.ulam` layers with no optimization rounds (~6s):

```bash
./target/release/fit_anatomy \
  --target examples/human.usdc \
  --ulam-model examples/skeleton_flesh.ulam \
  --final-res 128 \
  --stage1-rounds 0 --stage2-rounds 0 --stage3-rounds 0 \
  --out-json /tmp/anatomy_baseline.json
```

### 2. Run the zero-drift Stage 3 regional fit (recommended)

Keeps the committed skeleton and muscles intact and optimizes 17 bilaterally symmetric regional soft-tissue + wrap parameters directly on the loaded `.ulam` layers:

```bash
./target/release/fit_anatomy \
  --target examples/human.usdc \
  --ulam-model examples/skeleton_flesh.ulam \
  --skip-stage1 --skip-stage2 \
  --coarse-res 48 --final-res 128 \
  --stage3-rounds 3 \
  --out-json /tmp/anatomy_regional_fit.json \
  --out-glb /tmp/skeleton_flesh_regional_128.glb
```

Inspect `/tmp/skeleton_flesh_regional_128.glb` in `viewer` or run `scripts/audit_anatomy.py` on it.

### 3. Run all three stages

```bash
./target/release/fit_anatomy \
  --target examples/human.usdc \
  --ulam-model examples/skeleton_flesh.ulam \
  --coarse-res 40 --final-res 128 \
  --stage1-rounds 3 --stage2-rounds 3 --stage3-rounds 3 \
  --out-json /tmp/anatomy_fit.json \
  --out-glb /tmp/skeleton_flesh_fitted.glb
```

## Pipeline Overview

1. **Target load & alignment**: Reads all `UsdGeom::Mesh` prims from `--target`. If the stage is Z-up (`span_z > 1.5 * span_y`), it converts `(x, y, z)_usd → (x, z - z_min, -y)` to match `ulam`'s Y-up meters convention, grounds the feet at `y = 0`, and centers the torso (`y ∈ [1.10, 1.45]`, `|x| < 0.17`) on `z = 0`.
2. **Stage 1 — Skeleton (`--stage1-rounds`)**: Fits 13 bilateral regional scales/offsets so bones stay centered inside the target mesh with clearance margin.
3. **Stage 2 — Muscles (`--stage2-rounds`)**: Fits regional muscle belly scales and Z-offsets targeting subcutaneous clearance below the target surface. (Skipped automatically when `--skip-stage2` or `--stage2-rounds 0` is passed, reusing the real loaded `.ulam` muscles.)
4. **Stage 3 — Direct Regional Soft-Tissue + Skin Wrap (`--stage3-rounds`)**: Smoothly deforms the loaded `.ulam` `muscles` and `fascia` layers with bilaterally symmetric regional controls and wraps them with `morph_wrap_surface_adaptive` (coarse resolution during search, `--final-res` for final verification):
   - Proud-region radial controls: `neck_rad_scale`, `neck_z_off`, `upper_arm_rad_scale`, `calf_rad_scale`.
   - Directional cross-section controls: `pelvis/chest/abdomen` (`scale_x`, `front_z`, `back_z`) and `thigh` (`scale_x`, `scale_z`).
   - Wrap parameters: `r_bridge_body`, `t_skin`.

## CLI Options

| Flag | Default | Purpose |
| --- | --- | --- |
| `--target PATH` | `examples/human.usdc` | OpenUSD target mesh (`.usd`/`.usda`/`.usdc`/`.usdz`). |
| `--ulam-model PATH` | `examples/skeleton_flesh.ulam` | Source `.ulam` anatomy model. |
| `--out-json PATH` | `anatomy_fit.json` | Output JSON report (metrics, parameters, per-region RMSE). |
| `--out-glb PATH` | none | Optional fitted `.glb` (`skeleton` + `muscles` + `fascia` + `skin`). |
| `--coarse-res N` | `48` | Base `morph_wrap` grid resolution used during optimization. |
| `--final-res N` | `88` | Base `morph_wrap` grid resolution for `[BEFORE]` / `[AFTER]` verification (`128` matches `skeleton_flesh.ulam`). |
| `--fascia-res N` | `44` | Legacy fascia SDF base resolution (unused when Stage 3 runs directly on loaded `.ulam` layers). |
| `--bone-margin-mm F` | `3.5` | Target minimum bone-in-skin clearance in millimeters. |
| `--muscle-margin-mm F` | `3.0` | Target minimum muscle-below-target clearance in millimeters. |
| `--stage1-rounds N` | `2` | Coordinate-pattern search rounds for skeleton. |
| `--stage2-rounds N` | `2` | Coordinate-pattern search rounds for muscles. |
| `--stage3-rounds N` | `2` | Coordinate-pattern search rounds for regional soft-tissue + wrap. |
| `--skip-stage1/2/3` | off | Skip individual stages (reusing loaded `.ulam` layers). |
| `--apply` | off | Patch matched literal muscle/fascia/wrap constants back into `--ulam-model` (fails safely if a target snippet does not match uniquely). |

## Reading the Output

Each `[BEFORE]` / `[AFTER]` block prints:

```text
[AFTER ] loss=462.23  skin->target=12.12 mm (p95=24.68 mm)  target->skin=12.02 mm  normal_err=0.4534 (dot=+0.093)  bone_viol=0/2327 (max_sd=-1.63 mm)
  regions: head:7.6(+1.2)  neck:15.3(+4.4)  chest:14.9(-0.6)  abdomen:12.2(+1.0)  pelvis:16.5(-0.9)  upper_arm:13.0(+6.1)  forearm:6.8(+1.7)  hand:6.2(+0.5)  thigh:12.0(-0.9)  calf:14.1(+4.6)  foot:9.6(+1.7)
```

- **`skin->target` / `target->skin`**: Bidirectional closest-point RMSE in millimeters (and 95th percentile for `skin->target` to catch localized bumps or dents).
- **`regions: name:rmse(bias)`**: Per-region RMSE with **mean signed bias** along the target normal:
  - `+` bias means the wrapped skin sits **outside** (prouder than) the target.
  - `-` bias means the wrapped skin sits **inside** (sunken relative to) the target.
  - Low bias with high RMSE (e.g. `pelvis`, `chest`) indicates a cross-section shape mismatch rather than uniform scale.
- **`bone_viol` / `max_sd`**: Count of sampled bone vertices closer than `1.5 mm` to the skin surface (`sd < 0` is strictly inside; `0/2327` with `max_sd = -1.63 mm` means every sampled bone vertex is at least `1.63 mm` inside the skin).

## Latest Verified Result (`examples/human.usdc` vs `5ead26f`)

Running the Stage 3 regional fit at `--coarse-res 48 --final-res 128 --stage3-rounds 3` (49.4s):

| Metric | Real `5ead26f` `.ulam` | Regional Fit | Delta |
| --- | ---: | ---: | ---: |
| Total loss | `550.91` | **`462.23`** | **`-88.68` (-16.1%)** |
| `skin → target` RMSE | `13.36 mm` | **`12.12 mm`** | **`-1.24 mm`** |
| `skin → target` p95 | `27.71 mm` | **`24.68 mm`** | **`-3.03 mm`** |
| `target → skin` RMSE | `12.73 mm` | **`12.02 mm`** | **`-0.71 mm`** |
| Bone violations (`sd > -1.5 mm`) | `7 / 2327` (`-0.24 mm`) | **`0 / 2327` (`-1.63 mm`)** | **0 violations** |

Every region improved or held steady (`pelvis`: `19.1 → 16.5 mm`, `abdomen`: `14.6 → 12.2 mm`, `chest`: `16.8 → 14.9 mm`, `thigh`: `13.6 → 12.0 mm`, `neck`: `16.0 (+8.9) → 15.3 (+4.4) mm`).

## Known Limitations

- `--apply` patches the older literal-based fascia/muscle format (`replace_exact_once`) and does not yet translate Stage 3 regional warp parameters back into `.ulam` source code.
- `fit_anatomy.rs` still contains unused SCALIS mirror helper functions (compiler dead-code warnings only) left over from before `load_baseline_layers` was added.
- Shrinking `r_bridge` specifically around the neck (e.g. `0.012 m`) lowers mean neck bias but carves inter-muscle grooves between `scm_stern` and `neck_platysma`/`neck_trap_fill`, worsening neck RMSE—prefer uniform `r_bridge_body` and adjust neck soft-tissue radii instead.

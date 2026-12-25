# Silhouette Fitting (`scripts/fit-silhouette.py`)

`scripts/fit-silhouette.py` automates numeric parameter tuning for `.ulam` models against one or more orthographic reference silhouettes. For each candidate parameter vector it:

1. Compiles the `.ulam` model once via `ulam` (patching temporary copies for `--let-field` / `--patch` parameters, or passing `--NAME <val>` for `--param`).
2. Renders **all** requested views in a single batched `glbviewer` call (repeatable `--view` / `--output`).
3. Extracts and hole-fills the reference masks (optionally stripping thin construction lines first with `--clean-ref`).
4. Aligns renders to references via `scripts/align-renders.py` (FFT cross-correlation translation + shared or per-view scale).
5. Minimizes a composite silhouette loss combining IoU error, bounding-box-normalized mean and p95 Chamfer distance, 2D contour normal alignment error, optional worst-view (minimax) blending, and optional parameter regularization/smoothness.

Original `.ulam` files are never modified unless you pass `--apply`.

## Requirements & Reference Preparation

- `ulam` binary (auto-detected at `target/release/ulam` or on `PATH`; override with `--ulam`).
- `glbviewer` binary on `PATH` (override with `--glbviewer`).
- **Cut single-view reference images**: each `--view-ref VIEW=PATH` must contain a single view matching that camera orientation (not a full multi-angle turnaround sheet).
- Use `--clean-ref` whenever a reference image contains thin horizontal/vertical construction or grid lines (like `examples/head_front_ref.jpeg` and `examples/head_right_ref.jpeg`). It strips thin lines via `scripts/extract-profile.py` **before** filling interior mask holes, preventing enclosed white background rectangles from turning into solid foreground.

## Multi-View Head Example (`examples/head.ulam`)

`examples/head.ulam` exposes decoupled parameter records so width, cranial envelope, and sagittal midline features can be fitted against both `front` and `right` views simultaneously without fighting each other.

### 1. Dry-run baseline check

Verify parameter regex matches, reference masks, scale alignment, and baseline per-view metrics before spending evaluations:

```bash
scripts/fit-silhouette.py examples/head.ulam \
  --view-ref front=examples/head_front_ref.jpeg \
  --view-ref right=examples/head_right_ref.jpeg \
  --let-field scale_width=examples/head.ulam:scale_width:0.95:1.05 \
  --glbviewer-args "--ortho --mode clay" \
  --scale-mode per-view \
  --clean-ref \
  --save-diffs /tmp/head_baseline_diffs \
  --dry-run
```

Example output:

```text
[eval 001] loss=0.22063 mean_iou=0.8775 (front: loss=0.2937 IoU=0.8277 chamfer=6.1px, right: loss=0.1475 IoU=0.9273 chamfer=2.7px) 2.20s *BEST*

=== Fit Summary ===
Evaluations: 1 | loss: 0.22063 -> 0.22063 | mean IoU: 0.8775 -> 0.8775 | mean Chamfer: 0.02245 -> 0.02245 | worst view: front (0.29374)
  view=front (w=1): loss=0.2937 IoU=0.8277 chamfer=6.09px p95=15.41px normal=0.0711 scale=3.2896 tx=315 ty=369 (IoU 0.8277->0.8277, loss 0.2937->0.2937)
  view=right (w=1): loss=0.1475 IoU=0.9273 chamfer=2.73px p95=14.41px normal=0.0349 scale=3.0139 tx=189 ty=342 (IoU 0.9273->0.9273, loss 0.1475->0.1475)
```

### 2. Fit `front` and `right` simultaneously (full head envelope + ears)

Standalone `examples/head.ulam` `main()` includes bilateral ears (`head_ear_params`) alongside the cranial/width/squareness envelope (`head_cranium_params`). With ears present, both views align cleanly under `--scale-mode shared --lock-scale`:

```bash
scripts/fit-silhouette.py examples/head.ulam \
  --view-ref front=examples/head_front_ref.jpeg \
  --view-ref right=examples/head_right_ref.jpeg \
  --let-field width_neck_offset=examples/head.ulam:width_neck_offset:-0.015:0.022 \
  --let-field width_chin_offset=examples/head.ulam:width_chin_offset:-0.015:0.025 \
  --let-field width_jaw_offset=examples/head.ulam:width_jaw_offset:-0.025:0.010 \
  --let-field width_cheek_offset=examples/head.ulam:width_cheek_offset:-0.020:0.010 \
  --let-field width_brow_offset=examples/head.ulam:width_brow_offset:-0.015:0.010 \
  --let-field width_cranium_offset=examples/head.ulam:width_cranium_offset:-0.015:0.010 \
  --let-field width_crown_shoulder_offset=examples/head.ulam:width_crown_shoulder_offset:-0.015:0.012 \
  --let-field jaw_squareness_offset=examples/head.ulam:jaw_squareness_offset:-0.12:0.12 \
  --let-field cranium_squareness_offset=examples/head.ulam:cranium_squareness_offset:-0.12:0.12 \
  --let-field ear_x_offset=examples/head.ulam:ear_x_offset:-0.010:0.010 \
  --let-field ear_y_offset=examples/head.ulam:ear_y_offset:-0.015:0.025 \
  --let-field ear_scale=examples/head.ulam:ear_scale:0.75:1.30 \
  --let-field crown_lift=examples/head.ulam:crown_lift:-0.005:0.015 \
  --ignore-box "front=0,0.82,1,1" \
  --ignore-box "right=0,0.82,1,1" \
  --glbviewer-args "--ortho --mode clay" \
  --clean-ref \
  --scale-mode shared \
  --lock-scale \
  --worst-view-weight 0.25 \
  --method cma-es \
  --sigma 0.20 \
  --max-evals 100 \
  --save-diffs /tmp/head_full_fit_diffs \
  --report /tmp/head_full_fit_report.json
```

This achieved **mean IoU `0.9606`** (`front`: IoU `0.9574`, chamfer `1.24px`; `right`: IoU `0.9637`, chamfer `1.26px`; shared scale `3.0235`) with zero bound hits. Inspect the diff PNGs, then re-run with `--apply` to write winning values back into `examples/head.ulam`.

### 3. Refine sagittal midline features (profile-dominant)

When tuning nose, lip, and chin projection, keep `front` active with a smaller weight (or `--worst-view-weight`) to ensure width/silhouette sanity while letting `right` dominate:

```bash
scripts/fit-silhouette.py examples/head.ulam \
  --view-ref front=examples/head_front_ref.jpeg \
  --view-ref right=examples/head_right_ref.jpeg \
  --view-weight front=0.25 \
  --view-weight right=1.0 \
  --let-field nose_tip_projection=examples/head.ulam:nose_tip_projection:-0.015:0.015 \
  --let-field lip_upper_projection=examples/head.ulam:lip_upper_projection:-0.010:0.015 \
  --let-field lip_lower_projection=examples/head.ulam:lip_lower_projection:-0.010:0.015 \
  --let-field chin_projection=examples/head.ulam:chin_projection:-0.015:0.015 \
  --let-field brow_projection=examples/head.ulam:brow_projection:-0.015:0.015 \
  --glbviewer-args "--ortho --mode clay" \
  --clean-ref \
  --scale-mode per-view \
  --lock-scale \
  --method cma-es \
  --max-evals 50 \
  --save-diffs /tmp/head_profile_diffs
```

## Specifying Parameters

All three parameter flags are repeatable and can be mixed:

- **`--param NAME=MIN:MAX`** (or `NAME=INIT:MIN:MAX`): passes `--NAME <value>` to `ulam` for scripts whose `main(...)` declares float parameters.
- **`--let-field NAME=FILE:FIELD:MIN:MAX[:OCC]`**: patches a record field (`field: 0.123`) or top-level binding (`let field = 0.123`) in temporary copies of `FILE`.
- **`--patch NAME=FILE:REGEX:MIN:MAX[:OCC]`**: patches capture group 1 of the `OCC`-th (0-based) regex match in `FILE`.

Use `--precision N` (default `5`) to control decimal formatting, and `--apply` to write winning patch parameters back to their source files.

## Multi-View Alignment & Loss Options

| Flag | Default | Purpose |
| --- | --- | --- |
| `--view-ref VIEW=PATH` | required | Repeatable camera view (`front`, `right`, `back`, `left`, etc.) and cut reference image path. |
| `--clean-ref` | off | Strip thin construction/grid lines via `scripts/extract-profile.py` before filling holes. |
| `--ignore-box VIEW=X0,Y0,X1,Y1` | none | Exclude a normalized `[0..1]` box in `VIEW` (or `*`) from scoring (e.g. far-limb or neck cutoff). |
| `--scale-mode shared\|per-view` | `shared` | Use one uniform scale across all views (`shared`), or solve an independent scale for each view (`per-view`) when crops/framings differ. |
| `--lock-scale` | off | Solve scale (shared or per-view) once on eval 1 and lock it for all subsequent evaluations (faster and prevents scale drift). |
| `--scale FLOAT` | auto | Force a fixed uniform scale factor. |
| `--view-weight VIEW=WEIGHT` | `1.0` per view | Relative positive weight for `VIEW` in the weighted mean metrics and loss. Errors on unknown view names. |
| `--worst-view-weight FLOAT` | `0.0` | Blends `worst_view_loss - mean_silhouette_loss` into the objective (`0.0` = weighted mean only, `1.0` = pure minimax). |
| `--chamfer-weight FLOAT` | `1.5` | Weight on bounding-box-normalized mean Chamfer distance. |
| `--chamfer-p95-weight FLOAT` | `0.5` | Weight on normalized p95 Chamfer distance to catch localized notches/overhangs. |
| `--protrusion-weight FLOAT` | `1.0` | Asymmetry weight on outside-mask protrusions (`render -> ref`) relative to deficits. |
| `--normal-weight FLOAT` | `0.5` | Weight on smoothed 2D contour normal alignment error (`(1 - dot) / 2`) to penalize spikes on curved silhouettes. |
| `--regularization FLOAT` | `0.0` | L2 penalty pulling normalized parameters toward their initial values. |
| `--smoothness-weight FLOAT` | `0.0` | 1D second-difference penalty across ordered parameters to avoid jagged oscillations. |

### How the combined loss is computed

For each view, its silhouette loss is:

```text
view_loss = (1 - iou)
          + chamfer_weight * chamfer_norm
          + chamfer_p95_weight * chamfer_p95_norm
          + normal_weight * normal_error
```

Across views (using normalized `--view-weight` values):

```text
mean_silhouette_loss = weighted_mean(view_loss)
worst_view_loss      = max(view_loss)
silhouette_loss      = mean_silhouette_loss + worst_view_weight * (worst_view_loss - mean_silhouette_loss)
total_loss           = silhouette_loss + regularization_penalty + smoothness_penalty
```

## Optimizer Methods & Performance

- **`--method coord`** (default): alternating bounded 1D Brent searches. Great for 1–4 mostly decoupled parameters.
- **`--method cma-es`**: pure-NumPy Hansen (2016) CMA-ES in normalized `[0, 1]^n` space. Best for 4+ coupled parameters. Tune initial step size with `--sigma` (default `0.2`) and batch parallelism with `--jobs N` (default `min(8, cpu_count)`).
- **`--method powell` / `nelder-mead` / `de`**: SciPy optimizers for comparison or low-budget exploration.
- **`--coarse-override FILE:REGEX:VALUE`**: temporarily lowers expensive resolution literals during optimization only. When `--save-best-glb` or `--save-diffs` is set, the winner is automatically re-compiled and re-rendered at full resolution without overrides; `--apply` never writes overrides.

## Outputs & Reports

- **Console output**: Prints every new best improvement (or every evaluation with `--verbose`), showing overall `loss`, weighted `mean_iou`, and per-view `loss`, `IoU`, and `chamfer` distance in pixels. The final summary also includes per-view `p95`, `normal`, `scale`, `tx`, `ty`, baseline→best deltas, and warnings for any parameter whose winning value lands within 1% of its `min`/`max` bound.
- **`--save-diffs DIR`**: Writes side-by-side overlay + silhouette diff PNGs via `scripts/align-renders.py` using the exact cleaned, hole-filled reference masks and solved scales from scoring.
- **`--save-best-glb PATH`**: Copies the best compiled `.glb`.
- **`--report PATH`**: Writes a JSON report containing:
  - `model`, `method`, `evaluations`, `applied_files`, `bound_hits`
  - `baseline` and `best` (including `worst_view`, `worst_view_loss`, `scale_mode`, `parameters`, and per-view `views` entries)
  - `history`: every evaluation with overall metrics, `worst_view`, `parameters`, elapsed time, and full per-view `views` breakdown.

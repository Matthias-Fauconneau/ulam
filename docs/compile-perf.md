# `ulam` Compile Performance Notes

Target workload: `examples/armored_figure.ulam`.

## Commands
- Build (system rustc; run unsandboxed if `/opt/rust-bin-*` is not mounted):
  ```bash
  RUSTC=/usr/bin/rustc RUSTUP_TOOLCHAIN=gentoo cargo build --release --offline --bin ulam
  ```
- Install:
  ```bash
  cp -f target/release/ulam ~/.cargo/bin/ulam
  ```
- Profile / benchmark:
  ```bash
  cd examples && /usr/bin/time -f "wall=%es user=%Us sys=%Ss maxrss=%MKB" ../target/release/ulam -v common.ulam loft.ulam armor.ulam leg_armor.ulam aquarius_helmet.ulam arm_armor.ulam skeleton.ulam skull.ulam scalis.ulam cage.ulam human.ulam head_cage.ulam head.ulam skeleton_flesh.ulam gloves.ulam armored_figure.ulam -o /tmp/prof.glb && rm -f /tmp/prof.glb
  ```
- Symbolized CPU profile:
  `samply record --save-only -o /tmp/ulam_prof.json ...` and symbolize raw hex addresses with `nm -C -n target/release/ulam`.
- JIT compile count/time:
  prefix the command with `ULAM_TRACE_JIT=1` and grep `compile_module`.

## Current State (commit `d88658f`, unthrottled)
- **Original baseline:** `45.80s` wall / `1.48 GiB` peak RSS
- **Session start (`78a4611`):** `12.81s` wall / `48.72s` user / `626 MB` peak RSS
- **Current (`d88658f`):** **`9.24s` wall** (`eval` `8.80s`, `glb_export` `0.13s`) / **`40.85s` user** / **`548 MB` peak RSS** (`291,353` verts, `441,966` tris)

Stage breakdown:
- `morph_wrap_mesh`: `1.36s` (`rasterize` `0.68s`, `flood_fill` `0.21s`, `extract` `0.15s`, `r_local` `0.07s`, `edt_out` `0.07s`, `seed_boundary` `0.06s`, `edt_in` `0.06s`)
- `4×` armor `bake`: `1.23s` (`0.30 + 0.32 + 0.28 + 0.33`)
- `6× smooth_union`: `0.88s` (`0.06 + 0.19 + 0.22 + 0.08 + 0.08 + 0.25`)
- `4× sdf_mesh`: `0.70s` (`0.37 + 0.05 + 0.08 + 0.20`)
- `4× unwrap`: `0.66s` (`armor` `0.54s`, `Packing` `0.44s` for `3,325` charts)
- `remesh_isotropic`: `0.40s`
- `3× skin_weights`: `0.31s` (`0.08 + 0.18 + 0.05`)
- `texture` (logged `>= 50ms`): `0.22s`
- `glb_export`: `0.13s`
- Remaining untracked (`.ulam` eval, `bandmesh` JIT, `smooth_mesh`, etc.): `~2.9s`

## Completed Commits (recent)
- `2a421d7`: BVH-cached `Surface::raycast_rc_filtered` (`src/surface/spatial.rs`, `src/builtins/io.rs`; was `11.0%` main thread), flat sorted `Vec<EdgeInc>` + `Vec<bool>` boundary masks + inline `FxHashSet<u64>` in `src/remesh.rs` (`1.53s` → `0.40s`), `extract_sdf_mesh_from_grid` in `src/sdf.rs` + `src/morph_wrap.rs` (`0.50s` → `0.15s`), `[u16; 3]` BFS queue & parallel cavity seal in `src/morph_wrap.rs`, cache-first `try_invoke` in `src/eval/jit/invoke.rs`, release verifier off in `src/eval/jit/module.rs`.
- `ee92e0f`: Skip unused `SurfaceNets` vertex gradients in `extract_sdf_mesh_from_grid` when `compute_normals == false`; fold constant `(y=0, z=0)` jitter hashes, use `f32` precision, and add `dx2`/`dxy2 >= d2_sq` early-outs in `worley_core` (`src/builtins/noise.rs`).
- `ac392d6`: Direct packed-word cursor `OwnedJType::build_from_words` in `src/eval/jit/types.rs`; cached `opt_level = "none"` baseline ISA for single-closure `compile_closures_checked` (`bandmesh`) calls in `src/eval/jit/module.rs` and `src/eval/jit/invoke.rs`.
- `d88658f`: Compact `u32` `MeshSdfNode` indices, cached `(u32, f32)` child distances on traversal stack, direct `point_tri_dist_sq` (no 3D closest-point reconstruction), and deferred `1.0 / a` division in `count_ray_hits` (`src/surface/mesh_sdf.rs`).

## Remaining Larger Structural Targets
1. **`bandmesh` single-closure JIT compiles (`~1,540` calls via `compile_closures_checked`):**
   `Expr::Closure` in `src/eval.rs` clones the AST body on every evaluation, and Cranelift bakes captured scalar constants into IR. Parameterizing captured scalars as runtime arguments would let one compiled module serve every band instead of creating `1,540` separate `JITModule`s.
2. **`morph_wrap::rasterize` (`0.68s`):**
   Algorithmic narrowing (e.g., tighter band-only updates or coarser-to-finer pass). Note `r_local` varies per voxel, so any skip must respect `rl[lidx]`.
3. **`armor` `unwrap::Packing` (`0.44s`, `3,325` charts):**
   Reduce chart count upstream or optimize packing in `uvunwrap`.
4. **`4×` armor `bake` (`1.23s`):**
   Already parallelized (JIT arity `2..=7`); check `src/surface/texture_bake.rs` (`bake::{closure#23}` / `{closure#24}`) for remaining per-texel overhead or caching.

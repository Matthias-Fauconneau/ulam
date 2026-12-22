## `.ulam` Authoring & Module Rules
- **Creating new examples**: Add new files in `examples/` reusing `examples/common.ulam` without redeclaring its shared `type` aliases or helpers. Leave unrelated examples untouched unless refactoring is requested.
- **Improve `examples/common.ulam` upstream**: If a shared helper in `examples/common.ulam` has a bug or limitation, stop and suggest fixing it rather than working around it locally.
- **Multi-module composition**: When layering modules (`common.ulam`, `<base>.ulam`, `<composite>.ulam`), never redeclare `type` aliases from earlier modules, and define a new `fn main` in `<composite>.ulam` to shadow the base `main`.
- **Canonical object-space coordinates**: Keep models in clean canonical object-space coordinates. Never tilt/rotate just for framing. Pose via the viewer instead.
- **Linear RGB albedo vertex colors**: `Vertex.color` (`rgb(r, g, b)` / glTF `COLOR_0`) is **linear-RGB PBR albedo**, not sRGB (sRGB values render washed-out).

## Language & Builtin Gotchas
- **Source-of-truth files**: `docs/builtins.md` (or `ulam --builtins`) for builtin signatures, `src/parser.rs` (grammar), `src/glb.rs` (glTF export), and `examples/common.ulam` (shared types & helpers).
- **Syntax**: `let` is top-level only (inside `{ ... }`, omit `let`: `x = expr;`, immutable shadowing allowed, and blocks end with a tail expression). Records use `(...)`, closures require `-> Type`, `if` requires `else`, `/` always returns `float`, `x |> f(b)` passes `x` as first arg, and `xs |>> f` maps `f`.
- **`bandmesh` / `gridmesh` callback**: `field` is invoked positionally with `(u, t)` and warns on stderr if a named declaration does not use `(u, t)`.
- **`place` axis convention**: `place(model, on: frame)` maps `right` → `+X`, `up` → `+Y`, `forward` → `+Z`. (`eval_frame` is twist-free RMF; `eval_tangent_frame` is stateless.)
- **Instancing & textures**: `instance()` accepts optional `normals: [vec3] = []`, and `transfer_attributes()` supports instanced surfaces directly via `_NORMAL_0` (and optional `color_weight`). `texture()` accepts optional `color`, `alpha`, `normal`, `roughness`, and `metallic`; `with_texture()` merges only `Some(...)` channels (`rgb`, `alpha`, `normal_rgb`, `metallic_roughness_rgb`, `biome_mask`, `occlusion`) when dimensions match.
- **`extrude_shells` ordering**: Always call `material(...)` **before** `extrude_shells(...)` (calling `material(...)` afterward overwrites the per-layer `name`, `alpha_mode`, and `alpha_cutoff`). When using `thickness_map`, triangles are culled per layer once local height is reached and unreferenced vertices are compacted.

## Building & Rendering Workflow
- **Compile via shebang with `target/release` on `PATH`**: Each `.ulam` script declares its dependencies on line 1 (`#!/usr/bin/env ulam ...`). Make new scripts executable (`chmod +x`) and run `./<name>.ulam` directly from `examples/` with `PATH="$PWD/../target/release:$PATH"` (or `PATH="$PWD/target/release:$PATH"` from repo root) so the freshly built compiler is used rather than an older `~/.cargo/bin/ulam`.
- **Fetch reference images**: When modeling from real-world subjects (animals, architecture, props), fetch multi-angle references (front, 3/4, profile) to the scratch directory via `search_web` + `curl` (unsandboxed) and inspect them with `read_file`.
- **Render & inspect in `examples/`**: Save compiled `.glb` models and contact sheets in `examples/`. Use the `visual-inspect` skill for `scripts/audit-glb.py`, `scripts/render-compare.rs`, `align-glb` (`.pose` cache), and multi-angle/reference comparison flags.
- **Never rationalize an invisible change**: If a texture, alpha mask, material, or shader edit does not produce an obvious visual difference, inspect the exported `.glb` (`scripts/audit-glb.py`) and render a tight close-up before attributing it to resolution, distance, or antialiasing.
- **Iteration scratchpad (`examples/TODO.md`)**: Maintain a brief `examples/TODO.md` tracking the active target, latest `glbviewer` critique, and next change so work can resume cleanly in a fresh thread.

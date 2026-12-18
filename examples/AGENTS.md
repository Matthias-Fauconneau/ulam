## `.ulam` Authoring & Module Rules
- **Creating new examples**: Add new files in `examples/` reusing `examples/common.ulam` without redeclaring its shared `type` aliases or helpers. Leave unrelated examples untouched unless refactoring is requested.
- **Improve `examples/common.ulam` upstream**: If a shared helper in `examples/common.ulam` has a bug or limitation, stop and suggest fixing it rather than working around it locally.
- **Multi-module composition**: When layering modules (`common.ulam`, `<base>.ulam`, `<composite>.ulam`), never redeclare `type` aliases from earlier modules, and define a new `fn main` in `<composite>.ulam` to shadow the base `main`.
- **Canonical object-space coordinates**: Keep models in clean canonical object-space coordinates. Never tilt/rotate just for framing. Pose via the viewer instead.
- **Linear RGB albedo vertex colors**: `Vertex.color` (`rgb(r, g, b)` / glTF `COLOR_0`) is **linear-RGB PBR albedo**, not sRGB (sRGB values render washed-out).

## Language & Builtin Gotchas
- **Source-of-truth files**: `docs/builtins.md` (or `ulam --builtins`) for builtin signatures, `src/parser.rs` (grammar), `src/glb.rs` (glTF export), and `examples/common.ulam` (shared types & helpers).
- **Syntax**: `let` is top-level only (inside `{ ... }`, omit `let`: `x = expr;`, immutable shadowing allowed, and blocks end with a tail expression). Records use `(...)`, closures require `-> Type`, `if` requires `else`, `/` always returns `float`, `x |> f(b)` passes `x` as first arg, and `xs |>> f` maps `f`.
- **`gridmesh` callback**: `eval_point` is invoked with **named** arguments `u` and `v`, so its parameters must be named `u` and `v`.
- **`place` axis convention**: `place(model, on: frame)` maps `normal` → `+X`, `tangent` → `+Y`, `binormal` → `+Z`. (`eval_frame` is twist-free RMF; `eval_tangent_frame` is stateless.)

## Building & Rendering Workflow
- **Compile via shebang with `target/release` on `PATH`**: Each `.ulam` script declares its dependencies on line 1 (`#!/usr/bin/env ulam ...`). Make new scripts executable (`chmod +x`) and run `./<name>.ulam` directly from `examples/` with `PATH="$PWD/../target/release:$PATH"` (or `PATH="$PWD/target/release:$PATH"` from repo root) so the freshly built compiler is used rather than an older `~/.cargo/bin/ulam`.
- **Fetch reference images**: When modeling from real-world subjects (animals, architecture, props), fetch multi-angle references (front, 3/4, profile) to the scratch directory via `search_web` + `curl` (unsandboxed) and inspect them with `read_file`.
- **Render & inspect in `examples/`**: Save compiled `.glb` models and multi-angle contact sheets (`glbviewer --sheet --output examples/<name>.png examples/<name>.glb`, or `python3 scripts/inspect_model.py examples/<name>.glb -o examples/<name>.png` for `lit` + `normals` + `clay` sheets and reference comparisons). Follow the `ulam-sculpt-inspect` skill for 3D form, part-isolation, and reference-matching checks; when matching a reference image, run `align-glb` (which caches `--view`/`--fov`/`--pose` to `examples/<name>.pose`) and replay it via `scripts/inspect_model.py --pose-file examples/<name>.pose`.
- **Iteration scratchpad (`examples/TODO.md`)**: Maintain a brief `examples/TODO.md` tracking the active target, latest `glbviewer` critique, and next change so work can resume cleanly in a fresh thread.

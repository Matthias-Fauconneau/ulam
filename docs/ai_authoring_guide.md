# `.ulam` Authoring Notes (LLM Reference)

Concise reference for writing `.ulam` scripts in this repo. Explore the source directly when you need exact details:

- **Grammar**: [`src/parser.rs`](../src/parser.rs)
- **Builtins & signatures**: [`src/builtins.rs`](../src/builtins.rs) (geometry, PRNG, noise) and [`src/eval/builtins.rs`](../src/eval/builtins.rs) (math, collections)
- **GLB export & PBR**: [`src/glb.rs`](../src/glb.rs)
- **Shared helpers & types**: [`examples/common.ulam`](../examples/common.ulam) (human index in [`docs/common_helpers.md`](common_helpers.md)) and [`examples/`](../examples) for idiomatic patterns

## Language Gotchas

- **`let` is top-level only**: Top-level constants use `let name = expr;`. Inside `{ ... }`, omit `let` (`x = expr;`). Bindings are immutable; rebinding shadows in scope. Every block must end with a tail expression (no trailing `;`).
- **Records use `(...)`**: `(x: 1.0, y: 2.0, z: 3.0)`, structurally typed regardless of field order.
- **Explicit return types**: Both top-level `fn` and inline closures require `-> Type` (e.g. `fn(u: float, v: float) -> Vertex { ... }`).
- **`if` requires `else`**: `if cond { a } else { b }`.
- **Numeric ops**: `+`, `-`, `*` preserve `int` only if both operands are `int`; `/` always returns `float`; `%` is `int % int -> int`.
- **Pipelines**: `x |> f(b)` passes `x` as the first arg (`f(x, b)`); `xs |>> f` maps `f` over list `xs`. Negative list indexing (`xs[-1]`) is supported.
- **Multi-module concatenation**: Input files are concatenated in order. `type` aliases are global and unique (never redeclare shared aliases like `Vec3`), while `let` and `fn` shadow earlier definitions.

## Geometry & GLB Contracts

- **Entry point**: `fn main(seed: int) -> Surface`. The CLI passes `seed: 47` by default if `seed` has no default value, and forwards `--<param>[=<value>]` overrides.
- **`gridmesh` callback**: Invoked with **named** arguments `u` and `v`, so parameters must be named `u` and `v`. Identical vertices across a `u`-row (poles/tips) auto-deduplicate into triangle fans. Setting `tex_res > 0` bakes `color` (and optional `bump`, `roughness`, `metallic`, `alpha`) into textures instead of `COLOR_0`.
- **`sdf_mesh`**: Dual Contouring over `[min, max]`. `shade(pos, normal)` returns `Color` or a record with `color` and optional `position`, `normal`, `roughness`, `metallic`, `joint`, or `joints` + `weights`.
- **`place(model, on: frame)`**: Maps `p' = position + normal * (scale.x * p.x) + tangent * (scale.y * p.y) + binormal * (scale.z * p.z)` (`normal` = `+X`, `tangent` = `+Y`, `binormal` = `+Z`). Prefer `eval_rmf` over `eval_frame` for twist-free spline sweeps.
- **Linear RGB**: `Vertex.color` (`COLOR_0`) is **linear RGB**, not sRGB. use lower mid-tone values to avoid washed-out renders.

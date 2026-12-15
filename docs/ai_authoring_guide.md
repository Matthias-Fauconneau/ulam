# Authoring Procedural `.ulam` Scripts with AI

This guide is the authoritative reference for authoring declarative 3D modeling scripts in `.ulam` — both for humans and for LLMs / Vision-Language Models (VLMs) aiming for valid, executable models on the first pass.

`.ulam` compiles directly to binary glTF 2.0 (`.glb`) assets using pure structural typing, strict lexical scoping, and deterministic procedural math.

---

## Quick System Prompt Reference

When collaborating with an LLM, include this concise specification in the prompt:

```markdown
You are an expert procedural 3D modeling engineer writing declarative `.ulam` scripts.
Follow the exact language specification:

- Structural types & aliases:
  - Primitives: `bool`, `int`, `float`, `Spline`, `Surface`
  - Lists: `[T]`
  - Records: `( field: Type, ... )`
  - Functions: `fn(T1, T2) -> Ret`
  - Transparent aliases: `type Vec3 = (x: float, y: float, z: float);`
  - Standard vertex for `gridmesh`: `(position: (x: float, y: float, z: float), color: (r: float, g: float, b: float))`

- Top-level items:
  - `type Name = Type;`
  - `let name = expr;` (`let` is ONLY used at top level)
  - `fn name(a: Type, b: Type = default) -> ReturnType { ... }`
  - `fn name(a: Type) -> ReturnType = expr;`

- Blocks & local bindings:
  - Inside `{ ... }`, local bindings omit `let` and MUST end with `;`: `x = 1.0;`
  - Bindings are immutable; rebinding shadows the previous binding in scope: `x = x * 2.0;`
  - Every `{ ... }` block MUST end with a tail expression (no trailing `;`).

- Expressions & control flow:
  - Records use parentheses: `(x: 1.0, y: 2.0, z: 3.0)`
  - Closures require an explicit return type: `fn(u: float, v: float) -> Vertex { ... }`
  - Conditionals require `else` and block branches: `if cond { a } else { b }`
  - Pipelines: `x |> f(a)` passes `x` as the first argument to `f`; `xs |>> f` maps `f` over list `xs`.

- Builtins:
  - Math: `sin(x)`, `cos(x)`, `tan(x)`, `asin(x)`, `acos(x)`, `atan2(y, x)`, `sqrt(x)`, `abs(x)`, `exp(x)`, `ln(x)`, `floor(x)`, `ceil(x)`, `round(x)`, `fract(x)`, `int(x)`
  - PRNG & Noise: `rand(seed, x, y, z)` -> `float` in `[0.0, 1.0)`; `noise(seed, x, y, z?)` -> `float` in `[-1.0, 1.0]`; `worley(seed, x, y, z?)` -> `(d1, d2, edge, hash, id)`
  - Collections: `range(start, stop)` -> `[int]`, `len(list)` -> `int`
  - Geometry: `gridmesh(res_u, res_v, eval_point, tex_res?)`, `sdf_mesh(min, max, res?, eval_sdf, shade, res_x?, res_y?, res_z?, refine?)`, `combine(surfaces)`, `material(surface, roughness?, metallic?)`, `spline(points)`, `eval_frame(spline, t)`, `place(model, on)`
  - Note: `gridmesh` invokes `eval_point` with named arguments `u` and `v`, so its parameters MUST be named `u` and `v`.

- Entry point:
  - `fn main(seed: int) -> Surface { ... }`
```

## Language Grammar

Comments begin with `//` or `--` and extend to the end of the line.

### Formal Grammar (EBNF)

```ebnf
program        ::= item* EOF

item           ::= type_alias
                 | const_binding
                 | fn_def

type_alias     ::= "type" IDENT "=" type ";"
const_binding  ::= "let" IDENT (":" type)? "=" expr ";"?
fn_def         ::= "fn" IDENT "(" param_list? ")" "->" type ( "=" expr ";"? | block )

param_list     ::= param ("," param)* ","?
param          ::= IDENT ":" type ("=" expr)?

type           ::= "bool" | "int" | "float" | "Spline" | "Surface"
                 | "[" type "]"
                 | "(" (field_type ("," field_type)* ","?)? ")"
                 | "fn" "(" (type ("," type)* ","?)? ")" "->" type
                 | IDENT
field_type     ::= IDENT ":" type

block          ::= "{" stmt* expr "}"
stmt           ::= IDENT "=" expr ";"
                 | expr ";"

expr           ::= pipe_expr
pipe_expr      ::= or_expr ( ("|>" | "|>>") or_expr )*
or_expr        ::= and_expr ( "||" and_expr )*
and_expr       ::= eq_expr ( "&&" eq_expr )*
eq_expr        ::= rel_expr ( ("==" | "!=") rel_expr )*
rel_expr       ::= add_expr ( ("<" | "<=" | ">" | ">=") add_expr )*
add_expr       ::= mul_expr ( ("+" | "-") mul_expr )*
mul_expr       ::= unary_expr ( ("*" | "/" | "%") unary_expr )*
unary_expr     ::= ("-" | "!")* postfix_expr

postfix_expr   ::= atom ( call_args | "." IDENT | "[" expr "]" )*
call_args      ::= "(" (call_arg ("," call_arg)* ","?)? ")"
call_arg       ::= IDENT ":" expr | expr

atom           ::= "true" | "false"
                 | FLOAT | INT
                 | "(" (record_field ("," record_field)* ","?)? ")"
                 | "[" (expr ("," expr)* ","?)? "]"
                 | "fn" "(" param_list? ")" "->" type expr
                 | if_expr
                 | IDENT
                 | "(" expr ")"
                 | block

record_field   ::= IDENT ":" expr
if_expr        ::= "if" expr block "else" ( block | if_expr )
```

### Key Syntax & Semantics Rules

- **Records use `(...)`:** A record literal is `(x: 1.0, y: 2.0, z: 3.0)`. Record fields are structurally matched regardless of declaration order.
- **`let` is top-level only:** Top-level constants use `let name [: Type] = expr;`. Inside `{ ... }` blocks, local bindings write `name = expr;` (without `let`) and always terminate with `;`.
- **Immutable shadow rebinding:** Variables cannot be mutated, but you can rebind the same name sequentially inside a block:
  ```ulam
  r = base_r * (1.0 - 0.15 * v * v);
  r = r + sin(theta * 16.0) * 0.12;
  ```
- **Explicit return types:** Both top-level `fn` definitions and inline `fn(...) -> Type ...` closures require `-> Type`.
- **Numeric operators:**
  - `+`, `-`, `*` preserve `int` when both operands are `int`, and promote to `float` when either operand is `float`.
  - `/` always returns `float`.
  - `%` operates on `int % int -> int`.
- **Indexing:** Lists support `xs[i]` with `int` indices, including negative indices (`xs[-1]` is the last element).
- **Pipelines:**
  - **Scalar pipe (`|>`):** `lhs |> f(b, c)` evaluates as `f(lhs, b, c)`; `lhs |> f` evaluates as `f(lhs)`.
  - **Pipe map (`|>>`):** `list |>> f` invokes `f(item)` for each element of `list` and returns the resulting list.
- **Strict lexical scoping:** Functions and closures capture their enclosing lexical environment cleanly without leaking inner bindings.

## Builtins Reference

### Standard Structural Record Types

Geometry builtins expect structurally compatible records (you may alias these under any name):

```ulam
type Vec3   = (x: float, y: float, z: float);
type Color  = (r: float, g: float, b: float); // Linear RGB components in [0.0, 1.0] (glTF COLOR_0)
type Vertex = (position: Vec3, color: Color);
type Frame  = (
    position: Vec3, // World-space origin
    tangent: Vec3,  // Local +Y axis
    normal: Vec3,   // Local +X axis
    binormal: Vec3, // Local +Z axis
    scale: Vec3,    // Local axis scale factors (x, y, z)
);
```

### Math & Conversions

These functions take positional arguments:

| Function | Signature | Description |
| --- | --- | --- |
| `sin` | `sin(x: float) -> float` | Sine of `x` (radians) |
| `cos` | `cos(x: float) -> float` | Cosine of `x` (radians) |
| `tan` | `tan(x: float) -> float` | Tangent of `x` (radians) |
| `asin` | `asin(x: float) -> float` | Arcsine of `x` (radians) |
| `acos` | `acos(x: float) -> float` | Arccosine of `x` (radians) |
| `atan2` | `atan2(y: float, x: float) -> float` | Four-quadrant arctangent $\operatorname{atan2}(y, x)$ (radians) |
| `sqrt` | `sqrt(x: float) -> float` | Square root of `x` |
| `abs` | `abs(x: float) -> float` | Absolute value of `x` |
| `exp` | `exp(x: float) -> float` | Natural exponential $e^x$ |
| `ln` | `ln(x: float) -> float` | Natural logarithm $\ln(x)$ |
| `floor` | `floor(x: float) -> float` | Largest integer $\le x$ as `float` |
| `ceil` | `ceil(x: float) -> float` | Smallest integer $\ge x$ as `float` |
| `round` | `round(x: float) -> float` | Nearest integer to `x` as `float` |
| `fract` | `fract(x: float) -> float` | Fractional part `x - trunc(x)` |
| `int` | `int(x: float) -> int` | Truncates `float` to `int` |

> [!TIP]
> Helpers like `clamp`, `lerp`, `smoothstep`, `min`, `max`, or `pow` (via `exp` or repeated multiplication) are not built in — define them as small pure functions in your script.

### Deterministic PRNG & Cellular Noise

| Function | Signature | Description |
| --- | --- | --- |
| `rand` | `rand(seed: int, x: int, y: int, z: int) -> float` | Stateless 64-bit spatial hash returning a deterministic value in `[0.0, 1.0)` |
| `noise` | `noise(seed: int, x: float, y: float, z: float?) -> float` | Continuous 2D (when `z` is omitted) or 3D Perlin gradient noise in `[-1.0, 1.0]` |
| `worley` | `worley(seed: int, x: float, y: float, z: float?) -> (d1: float, d2: float, edge: float, hash: float, id: int)` | Deterministic 2D (when `z` is omitted) or 3D Worley/Voronoi cellular noise: nearest (`d1`) and second-nearest (`d2`) feature distances, border distance `edge = d2 - d1`, per-cell `hash` in `[0.0, 1.0)`, and integer `id`. |

All procedural randomness is pure and reproducible across runs and platforms. Vary `(x, y, z)` (e.g. item index, parameter channel, branch level) to obtain independent random values from the same `seed`.

### Collections

| Function | Signature | Description |
| --- | --- | --- |
| `range` | `range(start: int, stop: int) -> [int]` | Returns integers `[start, start + 1, ..., stop - 1]` |
| `len` | `len(list: [any]) -> int` | Returns the number of elements in `list` |

### Geometry & Surfaces

These functions support both positional and named arguments:

| Function | Signature | Description |
| --- | --- | --- |
| `gridmesh` | `gridmesh(res_u: int, res_v: int, eval_point: fn(u: float, v: float) -> Vertex, tex_res: int = 0) -> Surface` | Evaluates `eval_point` on a `(res_u + 1) × (res_v + 1)` grid for `u, v ∈ [0.0, 1.0]` and triangulates it into a `Surface`. Optional `Vertex` field `normal: Vec3` overrides exported vertex normals. When `tex_res > 0`, bakes `eval_point(u, v).color` into a `tex_res × tex_res` sRGB PNG `baseColorTexture` with `TEXCOORD_0` instead of per-vertex `COLOR_0`; optional `Vertex` fields `bump: float`, `roughness: float`, `metallic: float`, and `alpha: float` bake `normalTexture`, `metallicRoughnessTexture`, and RGBA8 alpha-cutout masks. |
| `combine` | `combine(surfaces: [Surface]) -> Surface` | Merges a list of `Surface` meshes into a single `Surface`, grouping sub-meshes by material. |
| `material` | `material(surface: Surface, roughness: float = 0.6, metallic: float = 0.0, name: string = "", alpha_cutoff: float = -1.0, alpha_mode: string = "") -> Surface` | Sets PBR `roughness` and `metallic` factors (clamped to `[0.0, 1.0]`), optional material `name`, optional `alpha_cutoff` in `[0.0, 1.0]`, and optional `alpha_mode` (`"opaque"`, `"mask"`, or `"blend"`). |
| `spline` | `spline(points: [Vec3]) -> Spline` | Builds a $C^1$-continuous centripetal Catmull-Rom spline through `points`. |
| `eval_frame` | `eval_frame(spline: Spline, t: float) -> Frame` | Evaluates `spline` at `t ∈ [0.0, 1.0]`, returning a `Frame` with `position`, unit `tangent`, orthonormal `normal` and `binormal`, and `scale = (x: 1.0, y: 1.0, z: 1.0)`. |
| `eval_rmf` | `eval_rmf(spline: Spline, t: float) -> Frame` | Evaluates a twist-free Bishop / rotation-minimizing `Frame` along `spline` at `t ∈ [0.0, 1.0]` using double-reflection parallel transport. |
| `place` | `place(model: Surface, on: Frame) -> Surface` | Transforms `model` into `Frame`'s coordinate system: `p' = position + normal * (scale.x * p.x) + tangent * (scale.y * p.y) + binormal * (scale.z * p.z)`. |
| `bounds` | `bounds(surface: Surface) -> (min: Vec3, max: Vec3, center: Vec3, size: Vec3)` | Computes the axis-aligned bounding box of `surface`. |
| `snap_to` | `snap_to(surface: Surface, point: Vec3) -> Frame` | Finds the closest point on `surface` to `point` and returns a `Frame` there with `tangent` aligned to the surface's outward normal. |
| `blend_seam` | `blend_seam(surface: Surface, base: Surface, radius: float = 0.08, flare: float = 0.025) -> Surface` | Smoothly flares vertices of `surface` within `radius` of `base` along `base`'s tangent plane (by `flare`) and blends their vertex colors toward `base` to soften intersection seams. |
| `transfer_normals` | `transfer_normals(surface: Surface, base: Surface, weight: float = 1.0) -> Surface` | Blends each vertex normal of `surface` toward the closest interpolated smooth normal on `base` by `weight ∈ [0.0, 1.0]` (useful for softening layered fur/hair cards or foliage). |
| `skin` | `skin(surface: Surface, joints: [(name: string, parent: int, position: Vec3, radius: float)], sharpness: float = 4.0) -> Surface` | Binds a joint hierarchy (`parent: -1` for root) to `surface` for glTF 2.0 skinning (`JOINTS_0`, `WEIGHTS_0`, `skins`). Preserves explicit per-vertex `joint: int` or `joints: (j0, j1, j2, j3)` + `weights: (w0, w1, w2, w3)` from `gridmesh`/`sdf_mesh`, and auto-skins any unskinned vertices by bone-segment distance. |
| `sdf_mesh` | `sdf_mesh(min: Vec3, max: Vec3, res: int \| (x, y, z) = 64, eval_sdf: fn(Vec3) -> float, shade: fn(Vec3, Vec3) -> Color \| Vertex, res_x?: int, res_y?: int, res_z?: int, refine?: [(min: Vec3, max: Vec3, scale: int)]) -> Surface` | Extracts a watertight triangle mesh from an implicit SDF inside `[min, max]` via Dual Contouring and shades vertices with `shade(pos, normal)`. `shade` may return a `Color` or a record with `color` and optional `position`, `normal`, `roughness`, `metallic`, `joint`, or `joints`+`weights` (baked into `metallicRoughnessTexture` / `JOINTS_0`+`WEIGHTS_0`). `res` accepts a scalar `int` or `(x, y, z)` cell counts; `refine` subdivides grid intervals overlapping each box by `scale` (up to `16`). |

> [!IMPORTANT]
> **`gridmesh` callback parameter names:** `gridmesh` invokes `eval_point` using named arguments `u` and `v`. Your callback parameters **must** be named `u` and `v` (e.g. `fn(u: float, v: float) -> Vertex { ... }`).
>
> **Collapsed poles:** If every vertex in a `u`-row evaluates to the same 3D point (e.g. `u = 0.0` or `u = 1.0` for a cone/leaf tip or sphere pole), `gridmesh` automatically deduplicates that row into a single apex vertex and builds clean triangle fans.

---

## 4. Entry Point, CLI & GLB Export

### Entry Point

A script's entry point is `main` returning a `Surface`. Both forms are valid:

- **Parameterized function (recommended):**
  ```ulam
  fn main(seed: int) -> Surface {
      ...
  }
  ```
  The CLI passes `seed: 47` by default if `main` declares `seed: int` without a default value, and forwards any matching `--<param>` CLI options.

### CLI Usage

Pass one or more `.ulam` module files followed by an optional `.glb` output path (or specify `-o <output.glb>` / `--output <output.glb>`), plus any `--<param>[=<value>]` overrides for `main`:

```fish
cargo run --release -- [--no-metadata] <input.ulam>... [output.glb] [--<param>[=<value>]]...
cargo run --release -- -o <output.glb> <input.ulam>... [--<param>[=<value>]]...
```

By default, `ulam` embeds `extras.ulam` metadata on the root glTF node (inputs, entry point, coordinate system, overall bounds, stats, `main` parameters, and per-submesh names, bounds, materials, textures, and SDF grid info) without altering the mesh geometry or primitive layout. Pass `--no-metadata` to omit `extras.ulam`.

Multiple input modules are concatenated in order before parsing, while diagnostics still report each original file name and line/column numbers. If no output path is specified, the compiler writes to `<last-input>.glb` alongside the last input file.

#### Multi-Module Composition Rules
- **Type aliases are global and unique:** All `type` aliases are hoisted into a single `TypeRegistry`; redeclaring a `type` name (e.g. `Vec3`) in a later module produces a duplicate type error. Dependent modules should omit shared `type` declarations defined in earlier modules.
- **Top-level `let` and `fn` bindings shadow earlier ones:** Later modules can reuse helper functions and geometry builders from earlier modules while overriding `fn main(...) -> Surface` (and any other `let`/`fn` binding) in order. For example, all `examples/*.ulam` share `examples/common.ulam` for common types and math/mesh helpers, and `examples/steinway_piano.ulam` extends `examples/steinway_harp.ulam` via `cargo run --release -- examples/common.ulam examples/steinway_harp.ulam examples/steinway_piano.ulam`.

Matching `main` parameters of type `int`, `float`, or `bool` can be set via `--<name> <value>` or `--<name>=<value>`. Valueless `--<name>` sets a `bool` parameter to `true`; omitted `bool` (and other) parameters have no CLI default and either use their script default (e.g. `hollow: bool = false`) or are required.

### GLB Output Conventions

- **Format:** glTF 2.0 binary (`.glb`) containing `POSITION`, smooth area-weighted `NORMAL`, `COLOR_0` (or `TEXCOORD_0` + embedded PNG `baseColorTexture`, plus optional `normalTexture` from `bump`, `metallicRoughnessTexture` from `roughness`/`metallic`, and RGBA8 `alpha` cutout when `tex_res > 0`), and triangle `indices`.
- **Vertex colors (Linear RGB):** Driven directly by the `color: (r, g, b)` field of the `Vertex` records returned to `gridmesh` and written raw as `VEC3` `f32` into `COLOR_0`. Per the glTF 2.0 specification, `COLOR_0` is **linear RGB**, not sRGB — so mid-tones around `0.5` appear much brighter (`~0.73` in sRGB) than sRGB hex/0–255 values. For rich darks and saturated tones, use lower linear values (e.g. `0.02–0.08` for deep browns/blacks, `0.15–0.45` for saturated mid-tones) or convert sRGB components via `c * c` (approximate gamma `2.0`).
- **Material:** Double-sided PBR materials (`doubleSided: true`), defaulting to `roughnessFactor: 0.6`, `metallicFactor: 0.0`. Use `material(surface, roughness, metallic, name, alpha_cutoff, alpha_mode)` to assign per-part PBR factors or set `alpha_mode` to `"mask"` or `"blend"` (meshes with per-texel `alpha` default to `alphaMode: "MASK"` with `alphaCutoff: 0.5` if `alpha_mode` and `alpha_cutoff` are omitted).

## Idiomatic Script Anatomy

Every `.ulam` script follows a clean declarative layout: type aliases, constants, math helpers, parametric surface generators, and `main` assembly.

```ulam
// --- Type Aliases ---
type Vec3   = (x: float, y: float, z: float);
type Color  = (r: float, g: float, b: float);
type Vertex = (position: Vec3, color: Color);
type Frame  = (
    position: Vec3,
    tangent: Vec3,
    normal: Vec3,
    binormal: Vec3,
    scale: Vec3,
);

let pi: float = 3.14159265359;

// --- Math Helpers ---
fn clamp(x: float, lo: float, hi: float) -> float {
    if x < lo { lo } else if x > hi { hi } else { x }
}

fn lerp(a: float, b: float, t: float) -> float = a + (b - a) * t;

fn smoothstep(edge0: float, edge1: float, x: float) -> float {
    t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
    t * t * (3 - 2 * t)
}

// --- Parametric Surface Generator ---
fn leaf_lamina(length: float = 6, half_width: float = 1.6) -> Surface {
    gridmesh(res_u: 32, res_v: 16, eval_point: fn(u: float, v: float) -> Vertex {
        // Normalized [u,v] domain in [0, 1]
        s = (v - 0.5) * 2.0;
        width_profile = sin(u * pi);

        x = s * half_width * width_profile;
        y = u * length;

        // Subtle midrib ridge and gentle upward cup
        rib = (1.0 - u) * exp(-25.0 * s * s);
        arch = -0.35 * u * u * length;
        z = arch + rib * 0.25 + (s * s) * 0.35 * width_profile;

        (
            position: (x: x, y: y, z: z),
            color: (
                r: 0.22 + rib * 0.25 + u * 0.08,
                g: 0.52 + rib * 0.18,
                b: 0.20 + rib * 0.06,
            ),
        )
    })
}

// --- Assembly along a Spline ---
fn main(seed: int) -> Surface {
    stem_curve = spline([
        (x: 0.0, y: 0.0, z: 0.0),
        (x: 0.4, y: 4.0, z: 0.2),
        (x: -0.3, y: 8.5, z: -0.1),
        (x: 0.2, y: 12.0, z: 0.3),
    ]);

    base_leaf = leaf_lamina(length: 4.5, half_width: 1.2);

    leaves = range(0, 6) |>> fn(i: int) -> Surface {
        t = 0.2 + (i / 6.0) * 0.75;
        f = eval_frame(stem_curve, t);
        jitter = 0.85 + rand(seed, i, 0, 0) * 0.3;
        scaled_frame = (
            position: f.position,
            tangent: f.tangent,
            normal: f.normal,
            binormal: f.binormal,
            scale: (x: jitter, y: jitter, z: jitter),
        );
        place(model: base_leaf, on: scaled_frame)
    };

    combine(leaves)
}
```

## Common Pitfalls & Automated Critique Loop

### Checklist to Avoid First-Pass Errors

- Use `let` only at top level; omit `let` inside `{ ... }` blocks and end every binding with `;`.
- Always annotate `-> ReturnType` on both `fn` declarations and inline `fn(...) -> Type` closures.
- Name `gridmesh` callback parameters `u` and `v`, and return `(position: (x, y, z), color: (r, g, b))`.
- Always include an `else { ... }` branch on `if` expressions.
- Do not call non-existent builtins like `clamp`, `pow`, `translate`, or `rotate_z` — write small helper functions or use `place(model, on: frame)`.
- Omit trailing commas on multi-line `fn(...)` parameter lists (e.g. write `b: int\n)` rather than `b: int,\n)`).
- Remember `color: (r, g, b)` is **linear RGB** (glTF `COLOR_0`); if colors look washed out or pastel, square sRGB values (`c * c`) or lower mid-tone values.

### Visual Inspection & Feedback Loop

Render exported `.glb` models directly with `glbviewer` to inspect geometry, proportions, and vertex colors from multiple angles:

```fish
glbviewer --output preview.png --size 1280x960 --view iso model.glb
```

`glbviewer` supports multiple visualization modes (`--mode`, repeatable with `--output`), wireframe overlay (`--wireframe`, or `W` interactively), overwriting existing renders (`--overwrite` / `-f`), and contact-sheet rendering (`--sheet`) for multi-angle inspection in a single image:

- `--mode lit` (default): Standard lit PBR rendering
- `--mode albedo`: Unlit flat base-color albedo
- `--mode normals`: World-space surface normals (spot flipped/inverted normals or creases)
- `--mode uv-grid`: Procedural UV test grid (spot UV stretching, pole pinches, or wrap seams)
- `--mode world-y`: World-space Y height
- `--mode shadow`: Directional sun shadow-map visibility
- `--wireframe`: Overlay triangle wireframe (press `W` in interactive mode)
- `--sheet`: Composite multiple `--view` / `--mode` passes into one contact-sheet PNG

```fish
glbviewer --sheet --output sheet.png --size 640x480 --view front --view right --view iso --view top model.glb
glbviewer --wireframe --mode normals --output debug.png --size 1280x960 --view iso model.glb
```

When running the compiler in an automated generation or VLM critique loop:
1. Pipe Ariadne compiler diagnostics back to the model — errors provide dual-span annotations pointing to both the expected type site and the offending expression, plus typo suggestions for identifiers and named arguments.
2. Render the resulting `.glb` with `glbviewer --output ... --view ...` and feed the image to a VLM to catch geometric artifacts (kinks, pinched poles, intersecting parts, or scale imbalances).

- **Structural search & symbol lookup**: Use `sg` (`ast-grep`) for structural Rust searches or batch AST rewrites, and `editors/tree-sitter-ulam/ulam-sym.fish <symbol>...` for `.ulam` symbol bodies when helpful.
- **Document and commit after features**: Always update relevant documentation (e.g. `examples/AGENTS.md` for language/builtin gotchas or `README.md`) and commit your changes after implementing and verifying features.
- **Document builtins and regenerate `docs/builtins.md`**: Whenever adding or changing a builtin in `src/builtins.rs`, add or update its `///` doc comment directly above `register(...)` (extracted by `ulam --builtins`) and regenerate `docs/builtins.md`.

# Compiler File Map
- **Parser & AST** (`chumsky` direct-from-source, no separate lexer): `src/ast.rs` (`TypeKind`, `Expr`), `src/parser.rs`
- **Evaluator & values**: `src/eval.rs`, `src/eval/value.rs` (`bool`, `int`, `float`, `string`, `CubicPath`, `Surface`, lists, records), `src/eval/args.rs`, `src/eval/call.rs`, `src/eval/interval.rs` (`affine`, `pruner`, `regions`), `src/eval/jit.rs` (`types`, `collect`, `module`, `codegen`, `invoke`, `bounds`, `tests` — Cranelift JIT for pure scalar/record functions; `ULAM_NO_JIT=1` to disable), `src/eval/trace.rs` (`ULAM_TRACE=1`)
- **Builtins & geometry**: `src/builtins.rs` (dispatcher; submodules: `curves`, `material_texture`, `surface_ops`, `regions`, `skinning`, `sweep`, `quad_mesh`, `bandmesh`, `noise`, `io`, `sweep_rail`, `docs`, `sdf/{uv_unwrap,primitives,sculpt}`, `tests`), `src/surface.rs` (`PbrMaterial`, `SubMesh`, `Surface`; submodules: `texture_bake`, `regions`, `spatial`, `shells`, `skin`, `mesh_sdf`)
- **Static analysis & stripping**: `src/analysis.rs` (`strip`, `checks`, `tests` — `find_used_items`, `strip_program`, `find_unused_locals`, `find_unresolved_idents`, `find_call_errors` for `--strip` / `--check`)
- **glTF 2.0 export & CLI**: `src/glb.rs` (`png`, `geometry`, `metadata`, `export`, `tests` — `export_surface_glb`, `export_surface_glb_with_metadata`), `src/main.rs`, `src/cli.rs`, `src/main_tests.rs` (`--highlight`, `--metadata`, `--check`, `--strip`)

# Renderer (`glbviewer/`)
- **Stack**: **Vulkano + WGSL** (compiled to SPIR-V via `glbviewer-shaders`), not `wgpu`.
- **Extensions & instancing**: `glbviewer/src/model.rs` parses `EXT_mesh_gpu_instancing` (including optional `_NORMAL_0` `VEC3` `FLOAT`) and material extensions (`KHR_materials_sheen`, `KHR_materials_anisotropy`) directly from the GLB JSON chunk; GPU instancing is expanded on the CPU in `collect_primitives`.
- **Shaders**: `glbviewer/shaders/mesh.wgsl` gates sheen (Charlie + Ashikhmin + wrap/backlit scattering) and anisotropic GGX strictly to `Lit` mode (`mode == 0u`), leaving `clay`, `normals`, `view-normals`, `depth`, and other debug modes unaffected.
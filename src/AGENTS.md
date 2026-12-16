- **Structural search & symbol lookup**: Use `sg` (`ast-grep`) for structural Rust searches or batch AST rewrites, and `editors/tree-sitter-ulam/ulam-sym.fish <symbol>...` for `.ulam` symbol bodies when helpful.
- **Document and commit after features**: Always update relevant documentation (e.g. `examples/AGENTS.md` for language/builtin gotchas or `README.md`) and commit your changes after implementing and verifying features.

# Compiler File Map
- **Parser & AST** (`chumsky` direct-from-source, no separate lexer): `src/ast.rs` (`TypeKind`, `Expr`), `src/parser.rs`
- **Evaluator & values**: `src/eval.rs`, `src/eval/value.rs` (`bool`, `int`, `float`, `string`, `Spline`, `Surface`, lists, records), `src/eval/args.rs`, `src/eval/call.rs`, `src/eval/jit.rs` (Cranelift JIT for pure scalar/record functions; `ULAM_NO_JIT=1` to disable), `src/eval/trace.rs` (`ULAM_TRACE=1`)
- **Builtins & geometry**: `src/builtins.rs` (`material(..., name: string)`, `gridmesh`, `combine`, `snap_to`, `blend_seam`, etc.), `src/surface.rs` (`PbrMaterial`, `SubMesh`, `Surface`)
- **Static analysis & stripping**: `src/analysis.rs` (`find_used_items`, `strip_program`, `find_unused_locals`, `find_unresolved_idents` for `--strip` / `--check`)
- **glTF 2.0 export & CLI**: `src/glb.rs` (`export_surface_glb`, `export_surface_glb_with_metadata`), `src/main.rs` (`--highlight`, `--metadata`, `--check`, `--strip`)
- **Viewer (`glbviewer/`)**: Never build debug Bevy; always build/test with `--release` (e.g. `RUSTUP_TOOLCHAIN=nightly cargo test --release --manifest-path glbviewer/Cargo.toml`).
pub mod text;
pub mod ast;
pub mod parser;
pub mod eval;
pub mod builtins;
pub mod cubic_path;
pub mod surface;
pub mod subdivide;
pub mod remesh;
pub mod arap;
pub mod sculpt;
#[cfg(feature = "full")]
pub mod sdf;
#[cfg(feature = "full")]
pub mod morph_wrap;
pub mod mat4;
pub mod frame;
#[cfg(feature = "full")]
pub mod glb;
#[cfg(feature = "full")]
pub mod highlight;
pub mod analysis;
pub(crate) mod signature;

pub use ast::*;
pub use parser::parser;
pub use text::{expand_shebang_dependencies, load_modules, rename_shebang_module_reference, resolve_input_paths};
pub use cubic_path::CubicPath;
pub use surface::Surface;

use std::path::PathBuf;
use parser::EmitParseError as _;
use text::SourceMap;

/// Scalar argument/result for [`Program::call`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scalar {
	Int(i64),
	Float(f32),
	Bool(bool),
}

impl Scalar {
	fn to_value<'t>(self) -> eval::Value<'t> {
		match self {
			Scalar::Int(i) => eval::Value::Integer(i),
			Scalar::Float(f) => eval::Value::Float(f),
			Scalar::Bool(b) => eval::Value::Bool(b),
		}
	}

	fn from_value(value: &eval::Value) -> Option<Scalar> {
		match value {
			eval::Value::Integer(i) => Some(Scalar::Int(*i)),
			eval::Value::Float(f) => Some(Scalar::Float(*f)),
			eval::Value::Bool(b) => Some(Scalar::Bool(*b)),
			_ => None,
		}
	}

	pub fn as_f32(self) -> f32 {
		match self {
			Scalar::Float(f) => f,
			Scalar::Int(i) => i as f32,
			other => panic!("expected number, got {other:?}"),
		}
	}

	pub fn as_i64(self) -> i64 {
		match self {
			Scalar::Int(i) => i,
			other => panic!("expected int, got {other:?}"),
		}
	}
}

/// A loaded ulam program whose named functions can be invoked directly
/// from Rust (with the JIT accelerating hot calls). Loading resolves
/// shebang module lists like the CLI driver. The combined source, AST,
/// and environment borrow from each other in that order and are owned
/// by one self-referential struct (ouroboros).
#[ouroboros::self_referencing]
struct ProgramInner {
	combined: String,
	#[borrows(combined)]
	#[covariant]
	ast: ast::Program<'this>,
	#[borrows(ast)]
	#[not_covariant]
	env: eval::Environment<'this>,
}

pub struct Program {
	inner: ProgramInner,
	#[allow(dead_code)]
	source_map: SourceMap,
}

impl Program {
	pub fn load(paths: &[PathBuf]) -> Result<Program, String> {
		let resolved = text::resolve_input_paths(paths)?;
		let source_map = text::load_modules(&resolved)?;
		let combined = source_map.combined().to_string();
		// Validate parse + load_program up front so the builder closures below (which re-run the identical steps on the moved string) cannot fail.
		let (program, parse_errors, parse_warnings) = parser::parse(&combined);
		for warning in &parse_warnings {
			warning.emit(&source_map);
		}
		if !parse_errors.is_empty() {
			for err in &parse_errors {
				err.emit(&source_map);
			}
			return Err("parse failed".to_string());
		}
		let Some(program) = program else {
			return Err("parse failed".to_string());
		};
		{
			let mut env = eval::Environment::new_root();
			env.load_program(&program).map_err(|err| {
				err.emit(&source_map);
				"load_program failed".to_string()
			})?;
		}
		let inner = ProgramInnerBuilder {
			combined,
			ast_builder: |combined: &String| {
				parser::parse(combined)
					.0
					.expect("parse validated above")
			},
			env_builder: |ast: &ast::Program<'_>| {
				let mut env = eval::Environment::new_root();
				env.load_program(ast).expect("load validated above");
				env
			},
		}
		.build();
		Ok(Program { inner, source_map })
	}

	pub fn call(&mut self, name: &'static str, args: &[Scalar]) -> Result<Scalar, String> {
		let source_map = &self.source_map;
		self.inner.with_env_mut(|env| {
			let span = ast::span::Span { start: 0, end: 0, context: () };
			let evaluated: Vec<eval::EvaluatedArg<'_>> = args
				.iter()
				.map(|arg| eval::EvaluatedArg {
					name: None,
					value: ast::span::nospan(arg.to_value()),
					span,
				})
				.collect();
			env.invoke_entry(name, span, &evaluated)
				.map_err(|err| {
					err.emit(source_map);
					format!("call to {name} failed")
				})
				.and_then(|v| Scalar::from_value(&v).ok_or_else(|| format!("non-scalar result from {name}")))
		})
	}
}

/// Evaluates a root `.ulam` scene file in lightweight scene-resolver mode:
/// `@asset` function bodies are NOT executed; instead each call yields an
/// [`surface::AssetPlacement`] pointing to `<assets_dir>/<asset_key>.glb`
/// with accumulated `place(...)` transforms and `pose(...)` joint overrides.
pub fn resolve_scene(
	path: &std::path::Path,
	assets_dir: Option<&std::path::Path>,
) -> Result<Vec<surface::AssetPlacement>, String> {
	let output_dir = assets_dir.map(PathBuf::from).unwrap_or_else(|| {
		let stem = path
			.file_stem()
			.map(|s| s.to_string_lossy().into_owned())
			.unwrap_or_else(|| "scene".to_string());
		let parent = path.parent().unwrap_or_else(|| std::path::Path::new("."));
		parent.join(format!("{stem}_assets"))
	});
	let input_paths = vec![path.to_path_buf()];
	let resolved = text::resolve_input_paths(&input_paths)?;
	let source_map = text::load_modules(&resolved)?;
	let combined = source_map.combined().to_string();
	let (program, parse_errors, parse_warnings) = parser::parse(&combined);
	for warning in &parse_warnings {
		warning.emit(&source_map);
	}
	if !parse_errors.is_empty() {
		for err in &parse_errors {
			err.emit(&source_map);
		}
		return Err("parse failed".to_string());
	}
	let Some(program) = program else {
		return Err("parse failed".to_string());
	};
	let mut env = eval::Environment::new_root();
	*env.asset_mode.borrow_mut() = eval::env::AssetMode::Resolve { output_dir };
	env.load_program(&program).map_err(|err| {
		err.emit(&source_map);
		"load_program failed".to_string()
	})?;
	builtins::register_std_builtins(&mut env);
	let result = env
		.invoke_entry("main", program.span, &[])
		.map_err(|err| {
			err.emit(&source_map);
			"failed to evaluate scene `main()`".to_string()
		})?;
	match result {
		eval::Value::Surface(surface) => Ok(surface.placements.clone()),
		other => Err(format!("expected `main()` to return Surface, got {}", other.type_name())),
	}
}

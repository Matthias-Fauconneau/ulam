mod text;
mod ast;
mod parser;
mod eval;
mod frame;
mod mat4; // glam?
mod spline;
mod surface;
mod builtins;
mod glb;
mod highlight;

use std::{
	collections::HashSet,
	env,
	fs::read_to_string,
	path::{Path, PathBuf},
	process::ExitCode,
};
use text::{is_text_file, SourceMap};
use parser::{Parser, EmitParseError};
use ast::{Type, TypeKind, span::{Span, Spanned}};
use eval::{Value, Environment, EvaluatedArg};
use spline::Spline;
use surface::Surface;
use builtins::register_std_builtins;

fn print_usage(program: &str) {
	eprintln!(
		"Usage: {} [--highlight] <input.ulam>... [output.glb] [-o <output.glb>] [--<param>[=<value>]]...",
		program
	);
}

#[derive(Debug, PartialEq, Eq)]
struct CliParam {
	name: String,
	value: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
struct CliArgs {
	input_paths: Vec<PathBuf>,
	output_path: PathBuf,
	script_params: Vec<CliParam>,
	highlight: bool,
}

fn is_script_or_output_path(arg: &str) -> bool {
	Path::new(arg)
		.extension()
		.is_some_and(|ext| ext.eq_ignore_ascii_case("ulam") || ext.eq_ignore_ascii_case("glb"))
}

fn should_consume_param_value(next: &str) -> bool {
	if next == "-o" || next == "--" || next.starts_with("--") {
		return false;
	}
	if next.starts_with('-') {
		return next.parse::<i64>().is_ok() || next.parse::<f32>().is_ok();
	}
	!is_script_or_output_path(next)
}

fn parse_args<I>(args: I) -> Result<CliArgs, String>
where
	I: IntoIterator<Item = String>,
{
	let mut iter = args.into_iter().peekable();
	let _program = iter.next();

	let mut positional: Vec<PathBuf> = Vec::new();
	let mut explicit_output: Option<PathBuf> = None;
	let mut script_params: Vec<CliParam> = Vec::new();
	let mut highlight = false;

	while let Some(arg) = iter.next() {
		if arg == "--" {
			positional.extend(iter.map(PathBuf::from));
			break;
		} else if arg == "--highlight" {
			highlight = true;
		} else if arg == "-o" || arg == "--output" {
			let out = iter
				.next()
				.ok_or_else(|| format!("Error: '{}' requires an output file path.", arg))?;
			explicit_output = Some(PathBuf::from(out));
		} else if let Some(out) = arg.strip_prefix("--output=") {
			if out.is_empty() {
				return Err("Error: '--output=' requires an output file path.".to_string());
			}
			explicit_output = Some(PathBuf::from(out));
		} else if let Some(rest) = arg.strip_prefix("--") {
			if let Some((name, val)) = rest.split_once('=') {
				if name.is_empty() {
					return Err("Error: '--=...' requires a parameter name.".to_string());
				}
				script_params.push(CliParam {
					name: name.to_string(),
					value: Some(val.to_string()),
				});
			} else {
				let value = match iter.peek() {
					Some(next) if should_consume_param_value(next) => iter.next(),
					_ => None,
				};
				script_params.push(CliParam {
					name: rest.to_string(),
					value,
				});
			}
		} else {
			positional.push(PathBuf::from(arg));
		}
	}

	let output_path = if let Some(out) = explicit_output {
		out
	} else if positional.len() >= 2
		&& positional
			.last()
			.and_then(|p| p.extension())
			.is_some_and(|ext| ext.eq_ignore_ascii_case("glb"))
	{
		positional.pop().expect("checked len >= 2")
	} else if let Some(last_input) = positional.last() {
		last_input.with_extension("glb").file_name().map(PathBuf::from).unwrap()
	} else {
		return Err("Error: No input files specified.".to_string());
	};

	if positional.is_empty() {
		return Err("Error: No input files specified.".to_string());
	}

	Ok(CliArgs {
		input_paths: positional,
		output_path,
		script_params,
		highlight,
	})
}

fn parse_cli_value<'t>(name: &str, raw: Option<&str>, ty: &Type<'t>) -> Result<Value<'t>, String> {
	match &ty.kind {
		TypeKind::Integer => {
			let s = raw.ok_or_else(|| format!("Error: '--{}' requires an integer value.", name))?;
			s.parse::<i64>()
				.map(Value::Integer)
				.map_err(|_| format!("Error: Invalid integer value '{}' for '--{}'.", s, name))
		},
		TypeKind::Float => {
			let s = raw.ok_or_else(|| format!("Error: '--{}' requires a float value.", name))?;
			s.parse::<f32>()
				.map(Value::Float)
				.map_err(|_| format!("Error: Invalid float value '{}' for '--{}'.", s, name))
		},
		TypeKind::Bool => match raw {
			None => Ok(Value::Bool(true)),
			Some(s) if s.eq_ignore_ascii_case("true") => Ok(Value::Bool(true)),
			Some(s) if s.eq_ignore_ascii_case("false") => Ok(Value::Bool(false)),
			Some(s) => Err(format!(
				"Error: Invalid boolean value '{}' for '--{}' (expected 'true' or 'false').",
				s, name
			)),
		},
		TypeKind::String => {
			let s = raw.ok_or_else(|| format!("Error: '--{}' requires a string value.", name))?;
			Ok(Value::String(s.to_string()))
		},
		other => Err(format!(
			"Error: Parameter '--{}' has unsupported CLI type '{}'.",
			name, other
		)),
	}
}

fn build_main_args<'t>(
	env: &Environment<'t>,
	cli_params: &[CliParam],
	span: Span,
) -> Result<Vec<EvaluatedArg<'t>>, String> {
	let Some(Spanned {
		inner: Value::Function { parameters, .. },
		..
	}) = env.get("main")
	else {
		return Ok(Vec::new());
	};

	let mut seen = HashSet::new();
	let mut eval_args = Vec::with_capacity(cli_params.len() + 1);

	for cli_param in cli_params {
		if !seen.insert(cli_param.name.as_str()) {
			return Err(format!("Error: Duplicate CLI parameter '--{}'.", cli_param.name));
		}

		let Some(param) = parameters.iter().find(|p| p.name.inner == cli_param.name) else {
			let available: Vec<&str> = parameters.iter().map(|p| p.name.inner).collect();
			let suggestion = available
				.iter()
				.filter_map(|&cand| {
					let dist = strsim::damerau_levenshtein(&cli_param.name, cand);
					(dist <= 2).then_some((dist, cand))
				})
				.min_by_key(|(dist, _)| *dist)
				.map(|(_, cand)| format!(" Did you mean '--{}'?", cand))
				.unwrap_or_default();
			let avail_msg = if available.is_empty() {
				"'main' takes no parameters.".to_string()
			} else {
				format!("Available 'main' parameters: {}.", available.join(", "))
			};
			return Err(format!(
				"Error: Unknown parameter '--{}' for 'main'.{} {}",
				cli_param.name, suggestion, avail_msg
			));
		};

		let resolved_ty = env
			.type_registry
			.borrow()
			.resolve_type(&param.ty)
			.map_err(|err| format!("Error: Failed to resolve type for '--{}': {:?}", cli_param.name, err))?;
		let value = parse_cli_value(param.name.inner, cli_param.value.as_deref(), &resolved_ty)?;
		eval_args.push(EvaluatedArg {
			name: Some(Spanned::new(param.name.inner, param.name.span)),
			value: Spanned::new(value, span),
			span,
		});
	}

	if !seen.contains("seed") {
		if let Some(seed_param) = parameters.iter().find(|p| p.name.inner == "seed" && p.default.is_none()) {
			if let Ok(resolved_ty) = env.type_registry.borrow().resolve_type(&seed_param.ty) {
				if resolved_ty.kind == TypeKind::Integer {
					eval_args.push(EvaluatedArg {
						name: Some(Spanned::new(seed_param.name.inner, seed_param.name.span)),
						value: Spanned::new(Value::Integer(47), span),
						span,
					});
				}
			}
		}
	}

	Ok(eval_args)
}

fn parse_shebang_modules(first_line: &str) -> Option<Vec<&str>> {
	let rest = first_line.strip_prefix("#!")?.trim();
	let mut tokens = rest.split_whitespace();
	let first = tokens.next()?;
	let after_env = if Path::new(first).file_name().is_some_and(|name| name == "env") {
		let next = tokens.next()?;
		if next == "-S" { tokens.next()? } else { next }
	} else {
		first
	};
	if !Path::new(after_env).file_name().is_some_and(|name| name == "ulam") {
		return None;
	}
	let modules: Vec<&str> = tokens.collect();
	if modules.is_empty() { None } else { Some(modules) }
}

fn expand_shebang_dependencies(path: &Path) -> Result<Vec<PathBuf>, String> {
	let display = path.to_string_lossy();
	match is_text_file(path) {
		Ok(true) => {},
		Ok(false) => {
			return Err(format!(
				"Error: '{}' appears to be a binary file, expected UTF-8 text source.",
				display
			));
		},
		Err(err) => {
			return Err(format!("Error: Failed to read '{}': {}", display, err));
		},
	}

	let code = read_to_string(path)
		.map_err(|err| format!("Error: Failed to read '{}': {}", display, err))?;
	let Some(first_line) = code.lines().next() else {
		return Ok(vec![path.to_path_buf()]);
	};
	let Some(modules) = parse_shebang_modules(first_line) else {
		return Ok(vec![path.to_path_buf()]);
	};

	let base_dir = path.parent().filter(|p| !p.as_os_str().is_empty());
	let mut resolved: Vec<PathBuf> = modules
		.into_iter()
		.map(|module| match base_dir {
			Some(dir) => dir.join(module),
			None => PathBuf::from(module),
		})
		.collect();

	let canonical_self = std::fs::canonicalize(path).ok();
	let has_self = resolved.iter().any(|candidate| {
		if let Some(ref self_canon) = canonical_self {
			std::fs::canonicalize(candidate).ok().as_ref() == Some(self_canon)
		} else {
			candidate == path
		}
	});
	if !has_self {
		resolved.push(path.to_path_buf());
	}

	Ok(resolved)
}

fn resolve_input_paths(paths: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
	if paths.len() == 1 {
		return expand_shebang_dependencies(&paths[0]);
	}

	let fallback_dir = paths
		.last()
		.and_then(|p| p.parent())
		.filter(|p| !p.as_os_str().is_empty());

	let mut seen_canonical: HashSet<PathBuf> = HashSet::new();
	let mut resolved = Vec::with_capacity(paths.len());
	for path in paths {
		let candidate = if path.exists() {
			path.clone()
		} else if path.is_relative() {
			match fallback_dir.map(|dir| dir.join(path)) {
				Some(joined) if joined.exists() => joined,
				_ => path.clone(),
			}
		} else {
			path.clone()
		};

		if let Ok(canon) = std::fs::canonicalize(&candidate) {
			if !seen_canonical.insert(canon) {
				continue;
			}
		}
		resolved.push(candidate);
	}

	Ok(resolved)
}

fn load_modules(paths: &[PathBuf]) -> Result<SourceMap, String> {
	let mut source_map = SourceMap::new();
	for path in paths {
		let display = path.to_string_lossy();
		match is_text_file(path) {
			Ok(true) => {},
			Ok(false) => {
				return Err(format!(
					"Error: '{}' appears to be a binary file, expected UTF-8 text source.",
					display
				));
			},
			Err(err) => {
				return Err(format!("Error: Failed to read '{}': {}", display, err));
			},
		}

		let code = read_to_string(path)
			.map_err(|err| format!("Error: Failed to read '{}': {}", display, err))?;

		source_map.push(display.into_owned(), code);
	}
	Ok(source_map)
}

fn main() -> ExitCode {
	let args: Vec<String> = env::args().collect();
	let program_name = args.first().map(String::as_str).unwrap_or("ulam");
	let CliArgs {
		input_paths,
		output_path,
		script_params,
		highlight,
	} = match parse_args(args.clone()) {
		Ok(parsed) => parsed,
		Err(err) => {
			eprintln!("{}", err);
			print_usage(program_name);
			return ExitCode::FAILURE;
		},
	};

	let expanded_paths;
	let module_paths: &[PathBuf] = if !highlight {
		expanded_paths = match resolve_input_paths(&input_paths) {
			Ok(paths) => paths,
			Err(err) => {
				eprintln!("{}", err);
				return ExitCode::FAILURE;
			},
		};
		&expanded_paths
	} else {
		&input_paths
	};

	let source_map = match load_modules(module_paths) {
		Ok(map) => map,
		Err(err) => {
			eprintln!("{}", err);
			return ExitCode::FAILURE;
		},
	};

	if highlight {
		print!("{}", highlight::highlight_to_ansi(source_map.combined()));
		return ExitCode::SUCCESS;
	}

	let (program, parse_errors) = parser::parser().parse(source_map.combined()).into_output_errors();

	if !parse_errors.is_empty() {
		for err in parse_errors {
			err.emit(&source_map);
		}
		return ExitCode::FAILURE;
	}

	let Some(program) = program else { return ExitCode::FAILURE };
	let result = {
		let ref mut env = Environment::new_root();
		if let Err(err) = env.load_program(&program) {
			err.emit(&source_map);
			return ExitCode::FAILURE;
		}
		register_std_builtins(env);
		let main_args = match build_main_args(env, &script_params, program.span) {
			Ok(args) => args,
			Err(err) => {
				eprintln!("{}", err);
				return ExitCode::FAILURE;
			},
		};
		match env.invoke_entry("main", program.span, &main_args) {
			Ok(val) => val,
			Err(err) => {
				err.emit(&source_map);
				return ExitCode::FAILURE;
			},
		}
	};

	eval::trace::print_report();

	match result {
		eval::Value::Surface(s) => {
			glb::export_surface_glb(&output_path, &s).expect("Failed to write GLB");
			println!(
				"Exported surface mesh to '{}' ({} vertices, {} triangles)",
				output_path.display(),
				s.vertex_count(),
				s.triangle_count()
			);
		},
		other => println!("Result: {}", other.type_name()),
	}

	ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
	use super::*;
	use std::fs;

	fn to_args(items: &[&str]) -> Vec<String> {
		items.iter().map(|s| (*s).to_string()).collect()
	}

	#[test]
	fn test_parse_args_single_input() {
		let parsed = parse_args(to_args(&["ulam", "scene.ulam"])).unwrap();
		assert_eq!(parsed.input_paths, vec![PathBuf::from("scene.ulam")]);
		assert_eq!(parsed.output_path, PathBuf::from("scene.glb"));
	}

	#[test]
	fn test_parse_args_single_input_and_output_glb() {
		let parsed = parse_args(to_args(&["ulam", "scene.ulam", "out.glb"])).unwrap();
		assert_eq!(parsed.input_paths, vec![PathBuf::from("scene.ulam")]);
		assert_eq!(parsed.output_path, PathBuf::from("out.glb"));
	}

	#[test]
	fn test_parse_args_multiple_inputs() {
		let parsed = parse_args(to_args(&["ulam", "lib.ulam", "helpers.ulam", "main.ulam"])).unwrap();
		assert_eq!(
			parsed.input_paths,
			vec![
				PathBuf::from("lib.ulam"),
				PathBuf::from("helpers.ulam"),
				PathBuf::from("main.ulam"),
			]
		);
		assert_eq!(parsed.output_path, PathBuf::from("main.glb"));
	}

	#[test]
	fn test_parse_args_multiple_inputs_and_trailing_glb() {
		let parsed = parse_args(to_args(&["ulam", "lib.ulam", "main.ulam", "custom.glb"])).unwrap();
		assert_eq!(
			parsed.input_paths,
			vec![PathBuf::from("lib.ulam"), PathBuf::from("main.ulam")]
		);
		assert_eq!(parsed.output_path, PathBuf::from("custom.glb"));
	}

	#[test]
	fn test_parse_args_output_flags() {
		let parsed = parse_args(to_args(&["ulam", "-o", "out.glb", "a.ulam", "b.ulam"])).unwrap();
		assert_eq!(
			parsed.input_paths,
			vec![PathBuf::from("a.ulam"), PathBuf::from("b.ulam")]
		);
		assert_eq!(parsed.output_path, PathBuf::from("out.glb"));

		let parsed_eq = parse_args(to_args(&["ulam", "a.ulam", "b.ulam", "--output=out2.glb"])).unwrap();
		assert_eq!(
			parsed_eq.input_paths,
			vec![PathBuf::from("a.ulam"), PathBuf::from("b.ulam")]
		);
		assert_eq!(parsed_eq.output_path, PathBuf::from("out2.glb"));
	}

	#[test]
	fn test_parse_args_errors() {
		assert!(parse_args(to_args(&["ulam"])).is_err());
		assert!(parse_args(to_args(&["ulam", "-o", "out.glb"])).is_err());
		assert!(parse_args(to_args(&["ulam", "a.ulam", "-o"])).is_err());
		assert!(parse_args(to_args(&["ulam", "--output=", "a.ulam"])).is_err());
		assert!(parse_args(to_args(&["ulam", "a.ulam", "--=123"])).is_err());
	}

	#[test]
	fn test_parse_args_script_params() {
		let parsed = parse_args(to_args(&[
			"ulam",
			"--hollow",
			"scene.ulam",
			"--seed",
			"7",
			"--scale=1.5",
			"--offset",
			"-2.25",
			"out.glb",
		]))
		.unwrap();
		assert_eq!(parsed.input_paths, vec![PathBuf::from("scene.ulam")]);
		assert_eq!(parsed.output_path, PathBuf::from("out.glb"));
		assert_eq!(
			parsed.script_params,
			vec![
				CliParam {
					name: "hollow".to_string(),
					value: None,
				},
				CliParam {
					name: "seed".to_string(),
					value: Some("7".to_string()),
				},
				CliParam {
					name: "scale".to_string(),
					value: Some("1.5".to_string()),
				},
				CliParam {
					name: "offset".to_string(),
					value: Some("-2.25".to_string()),
				},
			]
		);
	}

	fn eval_script_with_cli<F>(src: &str, cli: &[&str], check: F) -> Result<(), String>
	where
		F: FnOnce(Value<'_>),
	{
		let (program, errors) = parser::parser().parse(src).into_output_errors();
		assert!(errors.is_empty(), "Unexpected parse errors: {:?}", errors);
		let program = program.unwrap();

		let mut env = Environment::new_root();
		env.load_program(&program).map_err(|e| format!("{:?}", e))?;
		register_std_builtins(&mut env);

		let parsed = parse_args(to_args(cli))?;
		let main_args = build_main_args(&env, &parsed.script_params, program.span)?;
		let val = env
			.invoke_entry("main", program.span, &main_args)
			.map_err(|e| format!("{:?}", e))?;
		check(val);
		Ok(())
	}

	#[test]
	fn test_main_args_matching_and_defaults() {
		let src = "fn main(seed: int, scale: float = 1.0, hollow: bool = false) -> float = (if hollow { -1.0 } else { 1.0 }) * seed * scale";

		// Default seed (47), default scale (1.0), default hollow (false)
		eval_script_with_cli(src, &["ulam", "test.ulam"], |val| match val {
			Value::Float(v) => assert!((v - 47.0).abs() < 1e-6),
			other => panic!("Expected Float, got {:?}", other),
		})
		.unwrap();

		// Override seed, scale, and set hollow flag without value
		eval_script_with_cli(
			src,
			&["ulam", "test.ulam", "--seed", "10", "--scale=2.5", "--hollow"],
			|val| match val {
				Value::Float(v) => assert!((v - (-25.0)).abs() < 1e-6),
				other => panic!("Expected Float, got {:?}", other),
			},
		)
		.unwrap();

		// Explicit boolean false
		eval_script_with_cli(src, &["ulam", "test.ulam", "--seed=3", "--hollow=false"], |val| match val {
			Value::Float(v) => assert!((v - 3.0).abs() < 1e-6),
			other => panic!("Expected Float, got {:?}", other),
		})
		.unwrap();
	}

	#[test]
	fn test_main_args_zero_params_and_script_default_seed() {
		eval_script_with_cli("fn main() -> int = 7", &["ulam", "test.ulam"], |val| match val {
			Value::Integer(7) => {},
			other => panic!("Expected Integer(7), got {:?}", other),
		})
		.unwrap();

		let src_default_seed = "fn main(seed: int = 99) -> int = seed";
		eval_script_with_cli(src_default_seed, &["ulam", "test.ulam"], |val| match val {
			Value::Integer(99) => {},
			other => panic!("Expected Integer(99), got {:?}", other),
		})
		.unwrap();
		eval_script_with_cli(src_default_seed, &["ulam", "test.ulam", "--seed", "5"], |val| match val {
			Value::Integer(5) => {},
			other => panic!("Expected Integer(5), got {:?}", other),
		})
		.unwrap();
	}

	#[test]
	fn test_main_args_errors() {
		let src = "fn main(seed: int, scale: float = 1.0) -> int = seed";

		let err = eval_script_with_cli(src, &["ulam", "test.ulam", "--seeeed", "1"], |_| {}).unwrap_err();
		assert!(err.contains("Unknown parameter '--seeeed'"), "got: {}", err);
		assert!(err.contains("Did you mean '--seed'?"), "got: {}", err);

		let err = eval_script_with_cli(src, &["ulam", "test.ulam", "--seed", "1", "--seed", "2"], |_| {}).unwrap_err();
		assert!(err.contains("Duplicate CLI parameter '--seed'"), "got: {}", err);

		let err = eval_script_with_cli(src, &["ulam", "test.ulam", "--seed", "abc"], |_| {}).unwrap_err();
		assert!(err.contains("Invalid integer value 'abc'"), "got: {}", err);

		let err = eval_script_with_cli(src, &["ulam", "test.ulam", "--seed"], |_| {}).unwrap_err();
		assert!(err.contains("requires an integer value"), "got: {}", err);
	}

	#[test]
	fn test_load_modules_concatenates_with_newline_and_parses() {
		let dir = std::env::temp_dir().join("ulam_test_multi_module");
		fs::create_dir_all(&dir).unwrap();
		let mod1 = dir.join("mod1.ulam");
		let mod2 = dir.join("mod2.ulam");

		// Intentionally omit trailing newline and end with a comment
		fs::write(&mod1, "fn add_one(x: int) -> int = x + 1\n// end of mod1").unwrap();
		fs::write(&mod2, "fn main(seed: int) -> int = add_one(seed)").unwrap();

		let source_map = load_modules(&[mod1.clone(), mod2.clone()]).unwrap();
		assert_eq!(
			source_map.combined(),
			"fn add_one(x: int) -> int = x + 1\n// end of mod1\nfn main(seed: int) -> int = add_one(seed)"
		);

		let (program, errors) = parser::parser().parse(source_map.combined()).into_output_errors();
		assert!(errors.is_empty(), "Unexpected parse errors: {:?}", errors);
		let program = program.unwrap();

		let mut env = Environment::new_root();
		env.load_program(&program).unwrap();
		register_std_builtins(&mut env);
		let result = env
			.invoke_entry(
				"main",
				program.span,
				&[EvaluatedArg {
					name: Some(Spanned::new("seed", program.span)),
					value: Spanned::new(Value::Integer(41), program.span),
					span: program.span,
				}],
			)
			.unwrap();

		match result {
			Value::Integer(42) => {},
			other => panic!("Expected Integer(42), got {:?}", other),
		}

		let _ = fs::remove_file(&mod1);
		let _ = fs::remove_file(&mod2);
		let _ = fs::remove_dir(&dir);
	}

	#[test]
	fn test_hash_line_comments_and_shebang() {
		let src = "\
#!/usr/bin/env ulam common.ulam test.ulam
# Leading hash comment
fn main(seed: int) -> int = # inline hash comment
	seed + 1 # trailing hash comment";

		eval_script_with_cli(src, &["ulam", "test.ulam", "--seed", "41"], |val| {
			match val {
				Value::Integer(42) => {},
				other => panic!("Expected Integer(42), got {:?}", other),
			}
		})
		.unwrap();
	}

	#[test]
	fn test_expand_shebang_dependencies() {
		let dir = std::env::temp_dir().join("ulam_test_shebang_deps");
		fs::create_dir_all(&dir).unwrap();
		let dep = dir.join("common.ulam");
		let script = dir.join("scene.ulam");
		let dep_only_shebang = dir.join("dep_only.ulam");
		let no_shebang = dir.join("plain.ulam");

		fs::write(&dep, "fn helper() -> int = 1").unwrap();
		fs::write(&script, "#!/usr/bin/env ulam common.ulam scene.ulam\nfn main() -> int = helper()").unwrap();
		fs::write(&dep_only_shebang, "#!/usr/bin/env -S ulam common.ulam\nfn main() -> int = helper()").unwrap();
		fs::write(&no_shebang, "fn main() -> int = 2").unwrap();

		assert_eq!(
			expand_shebang_dependencies(&script).unwrap(),
			vec![dep.clone(), script.clone()]
		);
		assert_eq!(
			expand_shebang_dependencies(&dep_only_shebang).unwrap(),
			vec![dep.clone(), dep_only_shebang.clone()]
		);
		assert_eq!(
			expand_shebang_dependencies(&no_shebang).unwrap(),
			vec![no_shebang.clone()]
		);

		// Simulate `#!/usr/bin/env -S ulam common.ulam scene.ulam` executed from outside `dir`
		assert_eq!(
			resolve_input_paths(&[
				PathBuf::from("common.ulam"),
				PathBuf::from("scene.ulam"),
				script.clone(),
			])
			.unwrap(),
			vec![dep.clone(), script.clone()]
		);

		let _ = fs::remove_file(&dep);
		let _ = fs::remove_file(&script);
		let _ = fs::remove_file(&dep_only_shebang);
		let _ = fs::remove_file(&no_shebang);
		let _ = fs::remove_dir(&dir);
	}
}

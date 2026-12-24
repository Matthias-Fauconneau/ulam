use ulam::{analysis, ast, builtins, eval, glb, highlight, parser};
use ulam::{load_modules, resolve_input_paths};

use std::{
	collections::HashSet,
	env,
	path::{Path, PathBuf},
	process::ExitCode,
};
use parser::{Parser, EmitParseError};
use ast::{Type, TypeKind, span::{Span, Spanned}};
use eval::{Value, Environment, EvaluatedArg};
use builtins::register_std_builtins;

fn print_usage(program: &str) {
	eprintln!(
		"Usage: {} [-v|--verbose] [--builtins] [--highlight] [--no-metadata] [--check] [--export-assets [--force]] [--strip [-i|--in-place] [--bundle] [--entry <name>]...] <input.ulam>... [output.glb] [-o <output>] [--<param>[=<value>]]...",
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
	explicit_output: Option<PathBuf>,
	script_params: Vec<CliParam>,
	builtins: bool,
	highlight: bool,
	metadata: bool,
	check: bool,
	export_assets: bool,
	force: bool,
	verbose: bool,
	strip: bool,
	in_place: bool,
	bundle: bool,
	entries: Vec<String>,
}

fn is_script_or_output_path(arg: &str) -> bool {
	Path::new(arg)
		.extension()
		.is_some_and(|ext| ext.eq_ignore_ascii_case("ulam") || ext.eq_ignore_ascii_case("glb"))
}

fn should_consume_param_value(next: &str) -> bool {
	if next == "-o" || next == "-i" || next == "--" || next.starts_with("--") {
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
	let mut builtins = false;
	let mut highlight = false;
	let mut metadata = true;
	let mut check = false;
	let mut export_assets = false;
	let mut force = false;
	let mut verbose = false;
	let mut strip = false;
	let mut in_place = false;
	let mut bundle = false;
	let mut entries: Vec<String> = Vec::new();

	while let Some(arg) = iter.next() {
		if arg == "--" {
			positional.extend(iter.map(PathBuf::from));
			break;
		} else if arg == "--builtins" {
			builtins = true;
		} else if arg == "--highlight" {
			highlight = true;
		} else if arg == "--metadata" {
			metadata = true;
		} else if arg == "--no-metadata" {
			metadata = false;
		} else if arg == "--check" {
			check = true;
		} else if arg == "--export-assets" {
			export_assets = true;
		} else if arg == "--force" {
			force = true;
		} else if arg == "-v" || arg == "--verbose" {
			verbose = true;
		} else if arg == "--strip" {
			strip = true;
		} else if arg == "-i" || arg == "--in-place" {
			in_place = true;
		} else if arg == "--bundle" {
			bundle = true;
		} else if arg == "--entry" {
			let entry = iter
				.next()
				.ok_or_else(|| "Error: '--entry' requires a function or binding name.".to_string())?;
			if entry.is_empty() {
				return Err("Error: '--entry' requires a non-empty name.".to_string());
			}
			entries.push(entry);
		} else if let Some(entry) = arg.strip_prefix("--entry=") {
			if entry.is_empty() {
				return Err("Error: '--entry=' requires a non-empty name.".to_string());
			}
			entries.push(entry.to_string());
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

	if in_place && !strip {
		return Err("Error: '--in-place' can only be used with '--strip'.".to_string());
	}
	if bundle && !strip {
		return Err("Error: '--bundle' can only be used with '--strip'.".to_string());
	}
	if entries.len() > 1 && !strip && !check {
		return Err("Error: Multiple '--entry' flags can only be used with '--strip' or '--check'.".to_string());
	}
	if in_place && explicit_output.is_some() {
		return Err("Error: '--in-place' and '--output' cannot be used together.".to_string());
	}
	if in_place && bundle {
		return Err("Error: '--in-place' cannot be used with '--bundle'.".to_string());
	}

	if builtins {
		return Ok(CliArgs {
			input_paths: positional,
			output_path: PathBuf::new(),
			explicit_output,
			script_params,
			builtins: true,
			highlight,
			metadata,
			check,
			export_assets,
			force,
			verbose,
			strip,
			in_place,
			bundle,
			entries,
		});
	}

	let output_path = if let Some(out) = &explicit_output {
		out.clone()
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
		explicit_output,
		script_params,
		builtins: false,
		highlight,
		metadata,
		check,
		export_assets,
		force,
		verbose,
		strip,
		in_place,
		bundle,
		entries,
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

fn value_to_param_metadata(val: &Value<'_>) -> Option<glb::GlbParamValue> {
	match val {
		Value::Integer(n) => Some(glb::GlbParamValue::Integer(*n)),
		Value::Float(f) => Some(glb::GlbParamValue::Float(*f)),
		Value::Bool(b) => Some(glb::GlbParamValue::Bool(*b)),
		Value::String(s) => Some(glb::GlbParamValue::String(s.clone())),
		_ => None,
	}
}

fn default_expr_to_param_metadata(expr: &ast::Expr<'_>) -> Option<glb::GlbParamValue> {
	match expr {
		ast::Expr::Integer(n) => Some(glb::GlbParamValue::Integer(*n)),
		ast::Expr::Float(f) => Some(glb::GlbParamValue::Float(*f)),
		ast::Expr::Bool(b) => Some(glb::GlbParamValue::Bool(*b)),
		ast::Expr::String(s) => Some(glb::GlbParamValue::String(s.clone())),
		_ => None,
	}
}

fn build_entry_args<'t>(
	env: &Environment<'t>,
	entry_name: &str,
	cli_params: &[CliParam],
	span: Span,
) -> Result<(Vec<EvaluatedArg<'t>>, Vec<glb::GlbParamMetadata>), String> {
	let Some(Spanned {
		inner: Value::Function { parameters, .. },
		..
	}) = env.get(entry_name)
	else {
		return Ok((Vec::new(), Vec::new()));
	};

	let mut seen = HashSet::new();
	let mut eval_args = Vec::with_capacity(cli_params.len() + 1);
	let mut cli_values: std::collections::HashMap<&str, glb::GlbParamValue> =
		std::collections::HashMap::new();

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
		if let Some(pv) = value_to_param_metadata(&value) {
			cli_values.insert(param.name.inner, pv);
		}
		eval_args.push(EvaluatedArg {
			name: Some(Spanned::new(param.name.inner, param.name.span)),
			value: Spanned::new(value, span),
			span,
		});
	}

	let mut auto_seeded = false;
	if !seen.contains("seed") {
		if let Some(seed_param) = parameters.iter().find(|p| p.name.inner == "seed" && p.default.is_none()) {
			if let Ok(resolved_ty) = env.type_registry.borrow().resolve_type(&seed_param.ty) {
				if resolved_ty.kind == TypeKind::Integer {
					auto_seeded = true;
					eval_args.push(EvaluatedArg {
						name: Some(Spanned::new(seed_param.name.inner, seed_param.name.span)),
						value: Spanned::new(Value::Integer(47), span),
						span,
					});
				}
			}
		}
	}

	let mut param_meta = Vec::with_capacity(parameters.len());
	for param in parameters.iter() {
		let ty_str = env
			.type_registry
			.borrow()
			.resolve_type(&param.ty)
			.map(|t| t.to_string())
			.unwrap_or_else(|_| format!("{}", param.ty.inner));
		if let Some(val) = cli_values.get(param.name.inner) {
			param_meta.push(glb::GlbParamMetadata {
				name: param.name.inner.to_string(),
				ty: ty_str,
				value: Some(val.clone()),
				source: "cli",
			});
		} else if auto_seeded && param.name.inner == "seed" && param.default.is_none() {
			param_meta.push(glb::GlbParamMetadata {
				name: param.name.inner.to_string(),
				ty: ty_str,
				value: Some(glb::GlbParamValue::Integer(47)),
				source: "auto",
			});
		} else {
			let val = param
				.default
				.as_ref()
				.and_then(|d| default_expr_to_param_metadata(&d.inner));
			param_meta.push(glb::GlbParamMetadata {
				name: param.name.inner.to_string(),
				ty: ty_str,
				value: val,
				source: "default",
			});
		}
	}

	Ok((eval_args, param_meta))
}

fn main() -> ExitCode {
	let args: Vec<String> = env::args().collect();
	let program_name = args.first().map(String::as_str).unwrap_or("ulam");
	let CliArgs {
		input_paths,
		output_path,
		explicit_output,
		script_params,
		builtins,
		highlight,
		metadata,
		check,
		export_assets,
		force,
		verbose,
		strip,
		in_place,
		bundle,
		entries,
	} = match parse_args(args.clone()) {
		Ok(parsed) => parsed,
		Err(err) => {
			eprintln!("{}", err);
			print_usage(program_name);
			return ExitCode::FAILURE;
		},
	};
	if verbose {
		eval::trace::set_verbose(true);
	}

	if builtins {
		print!("{}", builtins::format_builtins_markdown());
		return ExitCode::SUCCESS;
	}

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

	if check {
		let target_file_id = source_map.files().last().map(|f| f.id.as_str()).unwrap_or("");
		let entry_refs: Vec<&str> = entries.iter().map(String::as_str).collect();
		let strip_res = match analysis::strip_program(&source_map, &program, &entry_refs) {
			Ok(res) => res,
			Err(err) => {
				eprintln!("Error: {}", err);
				return ExitCode::FAILURE;
			},
		};
		let unused_items: Vec<_> = strip_res
			.removed
			.into_iter()
			.filter(|r| r.file_id == target_file_id)
			.collect();
		let unused_locals: Vec<_> = analysis::find_unused_locals(&source_map, &program)
			.into_iter()
			.filter(|l| l.file_id == target_file_id)
			.collect();

		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		let builtin_names = env.visible_names();
		let unresolved = analysis::find_unresolved_idents(&source_map, &program, &builtin_names);
		for u in &unresolved {
			eprintln!(
				"error: unresolved identifier `{}` in `{}` ({}:{}:{})",
				u.name, u.owner, u.file_id, u.line, u.col
			);
		}
		let call_errors = analysis::find_call_errors(&source_map, &program, &env);
		for err in &call_errors {
			eprintln!(
				"error: {} in `{}` ({}:{}:{})",
				err.message, err.owner, err.file_id, err.line, err.col
			);
		}

		if !unresolved.is_empty() || !call_errors.is_empty() {
			return ExitCode::FAILURE;
		}
		if unused_items.is_empty() && unused_locals.is_empty() {
			println!("OK: no unresolved identifiers, call errors, unused items, or local bindings in {}.", target_file_id);
		} else {
			for item in &unused_items {
				eprintln!("warning: unused {} `{}` in {}", item.kind, item.name, item.file_id);
			}
			for local in &unused_locals {
				eprintln!(
					"warning: unused local `{}` in `{}` ({})",
					local.name, local.owner, local.file_id
				);
			}
		}
		return ExitCode::SUCCESS;
	}

	if strip {
		let entry_refs: Vec<&str> = entries.iter().map(String::as_str).collect();
		let strip_res = match analysis::strip_program(&source_map, &program, &entry_refs) {
			Ok(res) => res,
			Err(err) => {
				eprintln!("Error: {}", err);
				return ExitCode::FAILURE;
			},
		};

		let (out_text, target_label, removed_list): (String, String, Vec<&analysis::RemovedItem>) = if bundle {
			(
				strip_res.bundled(),
				"bundled output".to_string(),
				strip_res.removed.iter().collect(),
			)
		} else if let Some((file_id, content)) = strip_res.files.last() {
			let list = strip_res
				.removed
				.iter()
				.filter(|r| &r.file_id == file_id)
				.collect();
			(content.clone(), file_id.clone(), list)
		} else {
			eprintln!("Error: No input files to strip.");
			return ExitCode::FAILURE;
		};

		if in_place {
			let target_path = module_paths.last().unwrap_or(&input_paths[input_paths.len() - 1]);
			if let Err(err) = std::fs::write(target_path, &out_text) {
				eprintln!("Error writing {}: {}", target_path.display(), err);
				return ExitCode::FAILURE;
			}
		} else if let Some(out_path) = explicit_output {
			if let Err(err) = std::fs::write(&out_path, &out_text) {
				eprintln!("Error writing {}: {}", out_path.display(), err);
				return ExitCode::FAILURE;
			}
		} else {
			print!("{}", out_text);
		}

		if removed_list.is_empty() {
			eprintln!("No unused items found in {}.", target_label);
		} else {
			eprintln!("Stripped {} unused item(s) from {}:", removed_list.len(), target_label);
			for item in removed_list {
				eprintln!("  - {} {}", item.kind, item.name);
			}
		}
		return ExitCode::SUCCESS;
	}

	let entry_name = entries.first().map(String::as_str).unwrap_or("main");
	let (result, param_metadata, export_summary) = {
		let ref mut env = Environment::new_root();
		let export_dir = if export_assets {
			let dir = explicit_output.clone().unwrap_or_else(|| {
				let stem = output_path
					.file_stem()
					.map(|s| s.to_string_lossy().into_owned())
					.unwrap_or_else(|| "scene".to_string());
				let parent = output_path.parent().unwrap_or_else(|| Path::new("."));
				parent.join(format!("{stem}_assets"))
			});
			let newest_source = module_paths
				.iter()
				.filter_map(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
				.max();
			*env.asset_mode.borrow_mut() = eval::env::AssetMode::Export {
				output_dir: dir.clone(),
				force,
				newest_source,
				exported: HashSet::new(),
				written: 0,
				skipped: 0,
			};
			Some(dir)
		} else {
			None
		};
		if let Err(err) = env.load_program(&program) {
			err.emit(&source_map);
			return ExitCode::FAILURE;
		}
		register_std_builtins(env);
		let (entry_args, param_metadata) =
			match build_entry_args(env, entry_name, &script_params, program.span) {
				Ok(args) => args,
				Err(err) => {
					eprintln!("{}", err);
					return ExitCode::FAILURE;
				},
			};
		let eval_start = std::time::Instant::now();
		let val = match env.invoke_entry(entry_name, program.span, &entry_args) {
			Ok(val) => val,
			Err(err) => {
				err.emit(&source_map);
				return ExitCode::FAILURE;
			},
		};
		eval::trace::log_phase("eval", eval_start.elapsed());
		let summary = export_dir.map(|dir| {
			let mode = env.asset_mode.borrow();
			match &*mode {
				eval::env::AssetMode::Export { written, skipped, .. } => (dir, *written, *skipped),
				_ => (dir, 0, 0),
			}
		});
		(val, param_metadata, summary)
	};

	eval::trace::print_report();

	if let Some((dir, written, skipped)) = export_summary {
		println!(
			"Assets ready in '{}': {} exported, {} up-to-date",
			dir.display(),
			written,
			skipped
		);
		return ExitCode::SUCCESS;
	}

	match result {
		eval::Value::Surface(s) => {
			let glb_metadata = metadata.then(|| glb::GlbMetadata {
				name: output_path.file_stem().map(|n| n.to_string_lossy().into_owned()),
				inputs: module_paths.iter().map(|p| p.display().to_string()).collect(),
				entry: entry_name.to_string(),
				parameters: param_metadata,
			});
			let export_start = std::time::Instant::now();
			glb::export_surface_glb_with_metadata(&output_path, &s, glb_metadata.as_ref())
				.expect("Failed to write GLB");
			eval::trace::log_phase("glb_export", export_start.elapsed());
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
	use ulam::expand_shebang_dependencies;
	use std::fs;

	fn to_args(items: &[&str]) -> Vec<String> {
		items.iter().map(|s| (*s).to_string()).collect()
	}

	#[test]
	fn test_parse_args_single_input() {
		let parsed = parse_args(to_args(&["ulam", "scene.ulam"])).unwrap();
		assert_eq!(parsed.input_paths, vec![PathBuf::from("scene.ulam")]);
		assert_eq!(parsed.output_path, PathBuf::from("scene.glb"));
		assert!(parsed.metadata);
	}

	#[test]
	fn test_parse_args_metadata_flag() {
		let parsed = parse_args(to_args(&["ulam", "--no-metadata", "scene.ulam"])).unwrap();
		assert!(!parsed.metadata);
		assert_eq!(parsed.input_paths, vec![PathBuf::from("scene.ulam")]);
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
		let (main_args, _) = build_entry_args(&env, "main", &parsed.script_params, program.span)?;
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

	#[test]
	fn test_parse_args_strip() {
		let parsed = parse_args(to_args(&[
			"ulam",
			"--strip",
			"-i",
			"--entry",
			"main",
			"--entry=extra",
			"scene.ulam",
		]))
		.unwrap();
		assert!(parsed.strip);
		assert!(parsed.in_place);
		assert!(!parsed.bundle);
		assert_eq!(parsed.entries, vec!["main".to_string(), "extra".to_string()]);
		assert_eq!(parsed.input_paths, vec![PathBuf::from("scene.ulam")]);

		let bundled = parse_args(to_args(&[
			"ulam",
			"--strip",
			"--bundle",
			"-o",
			"out.ulam",
			"common.ulam",
			"scene.ulam",
		]))
		.unwrap();
		assert!(bundled.strip);
		assert!(bundled.bundle);
		assert_eq!(bundled.explicit_output, Some(PathBuf::from("out.ulam")));

		assert!(parse_args(to_args(&["ulam", "-i", "scene.ulam"])).is_err());
		assert!(parse_args(to_args(&["ulam", "--bundle", "scene.ulam"])).is_err());
		let alt_entry = parse_args(to_args(&["ulam", "--entry", "check_coverage", "scene.ulam"])).unwrap();
		assert_eq!(alt_entry.entries, vec!["check_coverage".to_string()]);
		assert!(parse_args(to_args(&["ulam", "--entry", "a", "--entry", "b", "scene.ulam"])).is_err());
		assert!(parse_args(to_args(&["ulam", "--strip", "-i", "-o", "out.ulam", "scene.ulam"])).is_err());
		assert!(parse_args(to_args(&["ulam", "--strip", "-i", "--bundle", "scene.ulam"])).is_err());
	}
}

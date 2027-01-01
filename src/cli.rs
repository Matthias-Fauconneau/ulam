use ulam::{ast, eval, glb};

use std::{
	collections::HashSet,
	path::{Path, PathBuf},
};
use ast::{Type, TypeKind, span::{Span, Spanned}};
use eval::{Value, Environment, EvaluatedArg};


pub(super) fn print_usage(program: &str) {
	eprintln!(
		"Usage: {} [-v|--verbose] [--builtins[=index|signatures|full]] [--highlight] [--no-metadata] [--check] [--keep-submeshes[=<name>]] [--export-assets [--force]] [--strip [-i|--in-place] [--bundle] [--entry <name>]...] <input.ulam>... [output.glb] [-o <output>] [--<param>[=<value>]]...",
		program
	);
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct CliParam {
	pub(super) name: String,
	pub(super) value: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct CliArgs {
	pub(super) input_paths: Vec<PathBuf>,
	pub(super) output_path: PathBuf,
	pub(super) explicit_output: Option<PathBuf>,
	pub(super) script_params: Vec<CliParam>,
	pub(super) builtins: Option<ulam::builtins::BuiltinDocDetail>,
	pub(super) highlight: bool,
	pub(super) metadata: bool,
	pub(super) check: bool,
	pub(super) export_assets: bool,
	pub(super) force: bool,
	pub(super) verbose: bool,
	pub(super) strip: bool,
	pub(super) in_place: bool,
	pub(super) bundle: bool,
	pub(super) entries: Vec<String>,
	pub(super) keep_submeshes: Option<Vec<String>>,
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

pub(super) fn parse_args<I>(args: I) -> Result<CliArgs, String>
where
	I: IntoIterator<Item = String>,
{
	let mut iter = args.into_iter().peekable();
	let _program = iter.next();

	let mut positional: Vec<PathBuf> = Vec::new();
	let mut explicit_output: Option<PathBuf> = None;
	let mut script_params: Vec<CliParam> = Vec::new();
	let mut builtins: Option<ulam::builtins::BuiltinDocDetail> = None;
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
	let mut keep_submeshes: Option<Vec<String>> = None;

	while let Some(arg) = iter.next() {
		if arg == "--" {
			positional.extend(iter.map(PathBuf::from));
			break;
		} else if arg == "--builtins" {
			builtins = Some(ulam::builtins::BuiltinDocDetail::Full);
		} else if let Some(detail_name) = arg.strip_prefix("--builtins=") {
			builtins = Some(match detail_name {
				"index" => ulam::builtins::BuiltinDocDetail::Index,
				"signatures" => ulam::builtins::BuiltinDocDetail::Signatures,
				"full" => ulam::builtins::BuiltinDocDetail::Full,
				other => {
					return Err(format!(
						"Error: unknown --builtins detail level '{other}' (expected index, signatures, or full)."
					));
				}
			});
		} else if arg == "--highlight" {
			highlight = true;
		} else if arg == "--metadata" {
			metadata = true;
		} else if arg == "--no-metadata" {
			metadata = false;
		} else if arg == "--check" {
			check = true;
		} else if arg == "--keep-submeshes" {
			let list = keep_submeshes.get_or_insert_with(Vec::new);
			if let Some(next) = iter.peek() {
				if should_consume_param_value(next) {
					list.push(iter.next().expect("peeked"));
				}
			}
		} else if let Some(filter) = arg.strip_prefix("--keep-submeshes=") {
			let list = keep_submeshes.get_or_insert_with(Vec::new);
			if !filter.is_empty() {
				for part in filter.split(',').map(str::trim).filter(|s| !s.is_empty()) {
					list.push(part.to_string());
				}
			}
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

	if let Some(detail) = builtins {
		return Ok(CliArgs {
			input_paths: positional,
			output_path: PathBuf::new(),
			explicit_output,
			script_params,
			builtins: Some(detail),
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
			keep_submeshes,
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
		builtins: None,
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
		keep_submeshes,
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

pub(super) fn build_entry_args<'t>(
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
		let normalized_name = cli_param.name.replace('-', "_");
		if !seen.insert(normalized_name.clone()) {
			return Err(format!("Error: Duplicate CLI parameter '--{}'.", cli_param.name));
		}

		let Some(param) = parameters.iter().find(|p| p.name.inner == normalized_name) else {
			let available: Vec<&str> = parameters.iter().map(|p| p.name.inner).collect();
			let suggestion = available
				.iter()
				.filter_map(|&cand| {
					let dist = strsim::damerau_levenshtein(&normalized_name, cand);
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


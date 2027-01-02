use std::collections::HashMap;
use crate::{ast::Type, ast::TypeKind, eval::{Environment, Value}};
use super::register_std_builtins;

/// Collects leading `///` doc comments placed immediately above `register(...)` calls in `source`.
fn extract_builtin_docs(source: &str) -> HashMap<String, Vec<String>> {
	let mut docs: HashMap<String, Vec<String>> = HashMap::new();
	let mut pending: Vec<String> = Vec::new();
	let mut awaiting_name = false;
	for line in source.lines() {
		let trimmed = line.trim();
		if let Some(comment) = trimmed.strip_prefix("///") {
			pending.push(comment.trim().to_string());
			awaiting_name = false;
			continue;
		}
		if trimmed.is_empty() {
			pending.clear();
			awaiting_name = false;
			continue;
		}
		if !pending.is_empty() && trimmed.starts_with("#[") {
			continue;
		}
		if !pending.is_empty() && (trimmed.starts_with("register(") || trimmed.starts_with("register_")) {
			awaiting_name = true;
			continue;
		}
		if awaiting_name {
			if let Some(rest) = trimmed.strip_prefix('"')
				&& let Some(end) = rest.find('"')
			{
				let name = &rest[..end];
				docs.insert(name.to_string(), std::mem::take(&mut pending));
				awaiting_name = false;
				continue;
			}
			if trimmed == "env," || trimmed == "env" {
				continue;
			}
			pending.clear();
			awaiting_name = false;
		} else {
			pending.clear();
		}
	}
	docs
}

fn format_builtin_type<'t>(ty: &Type<'t>) -> String {
	if let Some(alias) = ty.alias {
		return match alias {
			"f32" => "float".to_string(),
			"i64" | "u64" | "usize" => "int".to_string(),
			other => other.to_string(),
		};
	}
	match &ty.kind {
		TypeKind::Unresolved => "<unresolved>".to_string(),
		TypeKind::Integer => "int".to_string(),
		TypeKind::Float => "float".to_string(),
		TypeKind::Bool => "bool".to_string(),
		TypeKind::String => "string".to_string(),
		TypeKind::Any => "any".to_string(),
		TypeKind::CubicPath => "CubicPath".to_string(),
		TypeKind::Surface => "Surface".to_string(),
		TypeKind::Texture => "Texture".to_string(),
		TypeKind::List(inner) => format!("[{}]", format_builtin_type(&inner.inner)),
		TypeKind::Record(fields) => {
			let parts: Vec<String> = fields
				.iter()
				.map(|(k, v)| format!("{k}: {}", format_builtin_type(&v.inner)))
				.collect();
			format!("({})", parts.join(", "))
		},
		TypeKind::Function { parameter_types, return_type } => {
			let ps: Vec<String> = parameter_types.iter().map(|p| format_builtin_type(&p.inner)).collect();
			format!("fn({}) -> {}", ps.join(", "), format_builtin_type(&return_type.inner))
		},
	}
}

fn format_default_expr<'t>(expr: &crate::ast::Expr<'t>) -> String {
	use crate::ast::Expr;
	match expr {
		Expr::Bool(b) => b.to_string(),
		Expr::Integer(i) => i.to_string(),
		Expr::Float(f) => {
			let s = format!("{f}");
			if s.contains('.') || s.contains('e') || s.contains('E') {
				s
			} else {
				format!("{s}.0")
			}
		},
		Expr::String(s) => format!("{s:?}"),
		Expr::List(items) => {
			let parts: Vec<String> = items.iter().map(|e| format_default_expr(&e.inner)).collect();
			format!("[{}]", parts.join(", "))
		},
		Expr::Record(fields) => {
			let parts: Vec<String> = fields
				.iter()
				.map(|(k, v)| format!("{k}: {}", format_default_expr(&v.inner)))
				.collect();
			format!("({})", parts.join(", "))
		},
		_ => "...".to_string(),
	}
}

/// Level of detail emitted by `format_builtins_markdown_with_detail`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinDocDetail {
	/// Builtin function names only (compact index).
	Index,
	/// Builtin function signatures with type aliases, without doc comments.
	Signatures,
	/// Full reference with type aliases, doc comments, and signatures.
	Full,
}

/// Formats all registered builtin signatures as a concise Markdown reference.
pub fn format_builtins_markdown() -> String {
	format_builtins_markdown_with_detail(BuiltinDocDetail::Full)
}

/// Formats registered builtins at the requested `BuiltinDocDetail` level.
pub fn format_builtins_markdown_with_detail(detail: BuiltinDocDetail) -> String {
	let mut env = Environment::new_root();
	register_std_builtins(&mut env);

	let mut builtins: Vec<(String, Vec<String>, String, Vec<String>)> = {
		let scope = env.current.borrow();
		scope
			.globals
			.values()
			.filter_map(|v| match &v.inner {
				Value::Builtin(b) => {
					let params = b
						.parameters
						.iter()
						.map(|p| {
							let ty = format_builtin_type(&p.ty.inner);
							if let Some(def) = &p.default {
								format!("{}: {} = {}", p.name.inner, ty, format_default_expr(&def.inner))
							} else {
								format!("{}: {}", p.name.inner, ty)
							}
						})
						.collect();
					let ret = format_builtin_type(&b.return_type.inner);
					let aliases = b.named_aliases.iter().map(|(alias, canonical)| format!("{alias} -> {canonical}")).collect::<Vec<_>>();
					Some((b.name.to_string(), params, ret, aliases))
				},
				_ => None,
			})
			.collect()
	};
	builtins.sort_by(|a, b| a.0.cmp(&b.0));

	if detail == BuiltinDocDetail::Index {
		let mut out = String::new();
		out.push_str("# Builtin Functions (Index)\n\n");
		let names: Vec<&str> = builtins.iter().map(|(name, _, _, _)| name.as_str()).collect();
		out.push_str(&names.join(", "));
		out.push('\n');
		return out;
	}

	let doc_comments = if detail == BuiltinDocDetail::Full {
		let mut comments = extract_builtin_docs(include_str!("curves.rs"));
		comments.extend(extract_builtin_docs(include_str!("material_texture.rs")));
		comments.extend(extract_builtin_docs(include_str!("surface_ops.rs")));
		comments.extend(extract_builtin_docs(include_str!("regions.rs")));
		comments.extend(extract_builtin_docs(include_str!("skinning.rs")));
		comments.extend(extract_builtin_docs(include_str!("sweep.rs")));
		comments.extend(extract_builtin_docs(include_str!("quad_mesh.rs")));
		comments.extend(extract_builtin_docs(include_str!("sdf/primitives.rs")));
		comments.extend(extract_builtin_docs(include_str!("sdf/sculpt.rs")));
		comments.extend(extract_builtin_docs(include_str!("bandmesh.rs")));
		comments.extend(extract_builtin_docs(include_str!("io.rs")));
		comments.extend(extract_builtin_docs(include_str!("sweep_rail.rs")));
		comments.extend(extract_builtin_docs(include_str!("../eval/builtins.rs")));
		comments
	} else {
		HashMap::new()
	};

	let mut out = String::new();
	if detail == BuiltinDocDetail::Full {
		out.push_str("<!-- Generated by `ulam --builtins`; do not edit manually. -->\n\n");
	}
	out.push_str("# Builtin Functions\n\n");
	out.push_str("```ulam\n");
	out.push_str("// Structural record aliases used below:\n");
	out.push_str("// type vec3       = (x: float, y: float, z: float)\n");
	out.push_str("// type rgb3       = (r: float, g: float, b: float)\n");
	out.push_str("// type frame      = (position: vec3, right: vec3, up: vec3, forward: vec3, scale: vec3)\n");
	out.push_str("// type WorleyCell = (d1: float, d2: float, edge: float, hash: float, id: int, dx: float, dy: float, dz: float)\n\n");
	for (name, params, ret, aliases) in builtins {
		if detail == BuiltinDocDetail::Full
			&& let Some(lines) = doc_comments.get(&name)
		{
			for line in lines {
				out.push_str(&format!("/// {line}\n"));
			}
		}
		if !aliases.is_empty() {
			out.push_str(&format!("// Named argument aliases: {}\n", aliases.join(", ")));
		}
		out.push_str(&format!("fn {name}({}) -> {ret}\n", params.join(", ")));
	}
	out.push_str("```\n");
	out
}

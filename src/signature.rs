//! Shared callable-signature formatting for documentation and diagnostics.

use crate::ast::{Expr, Parameter, Type, TypeKind};
use crate::span::Spanned;

/// Formats a type using the compact, user-facing spelling shown in signatures.
pub(crate) fn format_type<'t>(ty: &Type<'t>) -> String {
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
		TypeKind::List(inner) => format!("[{}]", format_type(&inner.inner)),
		TypeKind::Record(fields) => {
			let parts: Vec<String> = fields
				.iter()
				.map(|(k, v)| format!("{k}: {}", format_type(&v.inner)))
				.collect();
			format!("({})", parts.join(", "))
		},
		TypeKind::Function {
			parameter_types,
			return_type,
		} => {
			let ps: Vec<String> = parameter_types.iter().map(|p| format_type(&p.inner)).collect();
			format!("fn({}) -> {}", ps.join(", "), format_type(&return_type.inner))
		},
	}
}

/// Formats a default-value expression for inclusion in a signature.
pub(crate) fn format_default_expr<'t>(expr: &Expr<'t>) -> String {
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

/// Formats a callable declaration signature, e.g. `fn add(left: int, right: int = 1) -> int`.
pub(crate) fn format_signature<'t>(
	name: Option<&str>,
	parameters: &[Parameter<'t>],
	return_type: Option<&Type<'t>>,
) -> String {
	let mut out = String::from("fn");
	if let Some(name) = name
		&& !name.is_empty()
	{
		out.push(' ');
		out.push_str(name);
	}
	out.push('(');
	for (idx, param) in parameters.iter().enumerate() {
		if idx > 0 {
			out.push_str(", ");
		}
		out.push_str(param.name.inner);
		out.push_str(": ");
		out.push_str(&format_type(&param.ty.inner));
		if let Some(default) = &param.default {
			out.push_str(" = ");
			out.push_str(&format_default_expr(&default.inner));
		}
	}
	out.push(')');
	if let Some(return_type) = return_type {
		out.push_str(" -> ");
		out.push_str(&format_type(return_type));
	}
	out
}

/// Formats a function type signature when parameter names are unavailable.
pub(crate) fn format_function_type_signature<'t>(
	parameter_types: &[Spanned<Type<'t>>],
	return_type: &Type<'t>,
) -> String {
	let params: Vec<String> = parameter_types
		.iter()
		.map(|param| format_type(&param.inner))
		.collect();
	format!("fn({}) -> {}", params.join(", "), format_type(return_type))
}

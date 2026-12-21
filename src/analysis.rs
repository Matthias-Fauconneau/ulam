use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::ast::{BinaryOp, Block, Expr, Item, Parameter, Program, Statement, Type, TypeKind};
use crate::eval::{Environment, Value, error::find_similar};
use crate::span::{Span, Spanned};
use crate::text::SourceMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemovedItem {
	pub file_id: String,
	pub kind: &'static str,
	pub name: String,
}

#[derive(Debug, Clone)]
pub struct StripResult {
	/// `(file_id, stripped_content)` for each file in `SourceMap` order.
	pub files: Vec<(String, String)>,
	pub removed: Vec<RemovedItem>,
	pub kept_count: usize,
}

impl StripResult {
	/// Returns a single bundled `.ulam` source combining all non-empty stripped files
	/// (with `#!` shebang lines removed so the output is self-contained).
	pub fn bundled(&self) -> String {
		let mut out = String::new();
		for (_, content) in &self.files {
			let without_shebang = strip_shebang_line(content);
			let trimmed = without_shebang.trim();
			if trimmed.is_empty() {
				continue;
			}
			if !out.is_empty() {
				out.push_str("\n\n");
			}
			out.push_str(trimmed);
		}
		if !out.is_empty() && !out.ends_with('\n') {
			out.push('\n');
		}
		out
	}
}

fn strip_shebang_line(s: &str) -> &str {
	if s.starts_with("#!") {
		match s.find('\n') {
			Some(pos) => &s[pos + 1..],
			None => "",
		}
	} else {
		s
	}
}

/// Computes which top-level items in `program` are reachable from `entries`.
pub fn find_used_items<'t>(program: &Program<'t>, entries: &[&str]) -> Result<Vec<bool>, String> {
	let entry_names: Vec<&str> = if entries.is_empty() {
		vec!["main"]
	} else {
		entries.to_vec()
	};

	let mut type_alias_idx: HashMap<&'t str, usize> = HashMap::new();
	let mut final_value_idx: HashMap<&'t str, usize> = HashMap::new();
	let mut value_defs_by_name: HashMap<&'t str, Vec<usize>> = HashMap::new();

	for (idx, spanned) in program.items.iter().enumerate() {
		match &spanned.inner {
			Item::TypeAlias { name, .. } => {
				type_alias_idx.insert(name.inner, idx);
			},
			Item::Binding { name, .. } | Item::FunctionDef { name, .. } => {
				final_value_idx.insert(name.inner, idx);
				value_defs_by_name.entry(name.inner).or_default().push(idx);
			},
		}
	}

	let mut used = vec![false; program.items.len()];
	let mut worklist: Vec<usize> = Vec::new();

	for entry in entry_names {
		let Some(&idx) = final_value_idx.get(entry) else {
			return Err(format!(
				"Entry point '{}' not found. Use --entry <name> to specify entry points.",
				entry
			));
		};
		if !used[idx] {
			used[idx] = true;
			worklist.push(idx);
		}
	}

	while let Some(idx) = worklist.pop() {
		let mut value_refs: Vec<&'t str> = Vec::new();
		let mut type_refs: Vec<&'t str> = Vec::new();
		let is_binding = matches!(program.items[idx].inner, Item::Binding { .. });

		match &program.items[idx].inner {
			Item::TypeAlias { target, .. } => {
				collect_type_refs(&target.inner, &mut type_refs);
			},
			Item::Binding { ty, expr, .. } => {
				if let Some(ty) = ty {
					collect_type_refs(&ty.inner, &mut type_refs);
				}
				let mut locals = Vec::new();
				collect_expr_refs(&expr.inner, &mut locals, &mut value_refs, &mut type_refs);
			},
			Item::FunctionDef {
				parameters,
				return_type,
				body,
				..
			} => {
				let mut locals: Vec<&'t str> = Vec::with_capacity(parameters.len());
				for param in parameters {
					collect_type_refs(&param.ty.inner, &mut type_refs);
					if let Some(default) = &param.default {
						collect_expr_refs(&default.inner, &mut locals, &mut value_refs, &mut type_refs);
					}
					locals.push(param.name.inner);
				}
				collect_type_refs(&return_type.inner, &mut type_refs);
				collect_expr_refs(&body.inner, &mut locals, &mut value_refs, &mut type_refs);
			},
		}

		for tname in type_refs {
			if let Some(&target_idx) = type_alias_idx.get(tname)
				&& !used[target_idx]
			{
				used[target_idx] = true;
				worklist.push(target_idx);
			}
		}

		for vname in value_refs {
			let target_idx = if is_binding {
				value_defs_by_name
					.get(vname)
					.and_then(|defs| defs.iter().rfind(|&&d| d < idx).copied())
			} else {
				final_value_idx.get(vname).copied()
			};
			if let Some(target_idx) = target_idx
				&& !used[target_idx]
			{
				used[target_idx] = true;
				worklist.push(target_idx);
			}
		}
	}

	Ok(used)
}

fn collect_type_refs<'t>(ty: &Type<'t>, type_refs: &mut Vec<&'t str>) {
	if let Some(alias) = ty.alias {
		type_refs.push(alias);
	}
	match &ty.kind {
		TypeKind::List(elem) => collect_type_refs(&elem.inner, type_refs),
		TypeKind::Record(fields) => {
			for (_, field_ty) in fields {
				collect_type_refs(&field_ty.inner, type_refs);
			}
		},
		TypeKind::Function {
			parameter_types,
			return_type,
		} => {
			for param_ty in parameter_types {
				collect_type_refs(&param_ty.inner, type_refs);
			}
			collect_type_refs(&return_type.inner, type_refs);
		},
		TypeKind::Unresolved
		| TypeKind::Bool
		| TypeKind::Integer
		| TypeKind::Float
		| TypeKind::String
		| TypeKind::CubicPath
		| TypeKind::Surface
		| TypeKind::Texture
		| TypeKind::Any => {},
	}
}

fn collect_block_refs<'t>(
	block: &Block<'t>,
	locals: &mut Vec<&'t str>,
	value_refs: &mut Vec<&'t str>,
	type_refs: &mut Vec<&'t str>,
) {
	let saved_len = locals.len();
	for stmt in &block.statements {
		match stmt {
			Statement::Binding { name, expr } => {
				collect_expr_refs(&expr.inner, locals, value_refs, type_refs);
				locals.push(name);
			},
			Statement::Expr(expr) => {
				collect_expr_refs(&expr.inner, locals, value_refs, type_refs);
			},
		}
	}
	collect_expr_refs(&block.tail_expression.inner, locals, value_refs, type_refs);
	locals.truncate(saved_len);
}

fn collect_expr_refs<'t>(
	expr: &Expr<'t>,
	locals: &mut Vec<&'t str>,
	value_refs: &mut Vec<&'t str>,
	type_refs: &mut Vec<&'t str>,
) {
	match expr {
		Expr::Bool(_) | Expr::Integer(_) | Expr::Float(_) | Expr::String(_) => {},
		Expr::Ident(name) => {
			if !locals.contains(name) {
				value_refs.push(name);
			}
		},
		Expr::List(elems) => {
			for elem in elems {
				collect_expr_refs(&elem.inner, locals, value_refs, type_refs);
			}
		},
		Expr::Record(fields) => {
			for (_, val) in fields {
				collect_expr_refs(&val.inner, locals, value_refs, type_refs);
			}
		},
		Expr::Block(block) => {
			collect_block_refs(block, locals, value_refs, type_refs);
		},
		Expr::Call { callee, args } => {
			collect_expr_refs(&callee.inner, locals, value_refs, type_refs);
			for arg in args {
				collect_expr_refs(&arg.expr.inner, locals, value_refs, type_refs);
			}
		},
		Expr::If {
			cond,
			then_branch,
			else_branch,
		} => {
			collect_expr_refs(&cond.inner, locals, value_refs, type_refs);
			collect_block_refs(&then_branch.inner, locals, value_refs, type_refs);
			collect_block_refs(&else_branch.inner, locals, value_refs, type_refs);
		},
		Expr::Closure {
			parameters,
			return_type,
			body,
		} => {
			let saved_len = locals.len();
			for param in parameters {
				collect_type_refs(&param.ty.inner, type_refs);
				if let Some(default) = &param.default {
					collect_expr_refs(&default.inner, locals, value_refs, type_refs);
				}
				locals.push(param.name.inner);
			}
			collect_type_refs(&return_type.inner, type_refs);
			collect_expr_refs(&body.inner, locals, value_refs, type_refs);
			locals.truncate(saved_len);
		},
		Expr::Unary { operand, .. } => {
			collect_expr_refs(&operand.inner, locals, value_refs, type_refs);
		},
		Expr::Binary { lhs, rhs, .. } => {
			collect_expr_refs(&lhs.inner, locals, value_refs, type_refs);
			collect_expr_refs(&rhs.inner, locals, value_refs, type_refs);
		},
		Expr::FieldAccess { base, .. } => {
			collect_expr_refs(&base.inner, locals, value_refs, type_refs);
		},
		Expr::Index { base, index } => {
			collect_expr_refs(&base.inner, locals, value_refs, type_refs);
			collect_expr_refs(&index.inner, locals, value_refs, type_refs);
		},
	}
}

/// Skips whitespace and line comments (`//`, `--`, `#`), matching `parser::parser()`'s `ws`.
fn skip_ws_and_comments(s: &str, mut pos: usize) -> usize {
	let bytes = s.as_bytes();
	while pos < bytes.len() {
		if bytes[pos].is_ascii_whitespace() {
			pos += 1;
		} else if bytes[pos..].starts_with(b"//") || bytes[pos..].starts_with(b"--") || bytes[pos] == b'#' {
			while pos < bytes.len() && bytes[pos] != b'\n' {
				pos += 1;
			}
		} else {
			break;
		}
	}
	pos
}

fn is_comment_line(line: &str) -> bool {
	let trimmed = line.trim_start();
	if trimmed.starts_with("#!") {
		return false;
	}
	trimmed.starts_with("//") || trimmed.starts_with("--") || trimmed.starts_with('#')
}

/// Computes the byte range `[start, end)` to delete for an unused item within `content`,
/// including immediately attached leading doc/comment lines and the trailing newline.
fn item_removal_range(content: &str, local_span_start: usize, local_span_end: usize) -> (usize, usize) {
	let kw_start = skip_ws_and_comments(content, local_span_start).min(local_span_end);

	// Start of the line containing `kw_start`
	let mut remove_start = content[..kw_start].rfind('\n').map_or(0, |p| p + 1);
	// Only walk up if everything before `kw_start` on that line is whitespace
	if content[remove_start..kw_start].trim().is_empty() {
		let mut cursor = remove_start;
		while cursor > 0 {
			let prev_line_end = cursor - 1; // points to '\n'
			let prev_line_start = content[..prev_line_end].rfind('\n').map_or(0, |p| p + 1);
			let prev_line = &content[prev_line_start..prev_line_end];
			let prev_line = prev_line.strip_suffix('\r').unwrap_or(prev_line);
			if is_comment_line(prev_line) {
				remove_start = prev_line_start;
				cursor = prev_line_start;
			} else {
				break;
			}
		}
	} else {
		// Another item or code precedes `kw_start` on the same line.
		remove_start = kw_start;
	}

	// Advance `remove_end` past horizontal whitespace, optional trailing line comment, and newline.
	let mut remove_end = local_span_end.min(content.len());
	let rest = &content[remove_end..];
	let line_len = rest.find('\n').map_or(rest.len(), |p| p + 1);
	let rest_of_line = &rest[..line_len];
	let trimmed = rest_of_line.trim();
	if trimmed.is_empty() || is_comment_line(trimmed) {
		remove_end += line_len;
	}

	(remove_start, remove_end)
}

fn apply_removals(content: &str, ranges: &mut [(usize, usize)]) -> String {
	if ranges.is_empty() {
		return content.to_string();
	}
	ranges.sort_unstable_by_key(|&(start, end)| (start, end));

	// Merge overlapping or adjacent ranges
	let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
	for &(start, end) in ranges.iter() {
		if let Some(last) = merged.last_mut()
			&& start <= last.1
		{
			last.1 = last.1.max(end);
			continue;
		}
		merged.push((start, end));
	}

	let mut out = String::with_capacity(content.len());
	let mut cursor = 0;
	for (start, end) in merged {
		let chunk = &content[cursor..start];
		out.push_str(chunk);

		// Avoid leaving 3+ consecutive newlines across a removed item boundary
		let trailing_newlines = out.bytes().rev().take_while(|&b| b == b'\n').count();
		let mut next_cursor = end;
		if trailing_newlines >= 2 {
			while next_cursor < content.len() && content.as_bytes()[next_cursor] == b'\n' {
				next_cursor += 1;
			}
		} else if trailing_newlines == 1 {
			let leading_newlines = content[next_cursor..]
				.bytes()
				.take_while(|&b| b == b'\n')
				.count();
			if leading_newlines > 1 {
				next_cursor += leading_newlines - 1;
			}
		}
		cursor = next_cursor;
	}
	out.push_str(&content[cursor..]);
	out
}

/// Strips unused top-level items from `source_map` according to `program` reachability from `entries`.
pub fn strip_program<'t>(
	source_map: &SourceMap,
	program: &Program<'t>,
	entries: &[&str],
) -> Result<StripResult, String> {
	let used = find_used_items(program, entries)?;
	let files = source_map.files();
	let combined = source_map.combined();

	let mut removals_per_file: Vec<Vec<(usize, usize)>> = vec![Vec::new(); files.len()];
	let mut removed: Vec<RemovedItem> = Vec::new();
	let mut kept_count = 0usize;

	for (idx, spanned) in program.items.iter().enumerate() {
		if used[idx] {
			kept_count += 1;
			continue;
		}

		let kw_abs = skip_ws_and_comments(combined, spanned.span.start).min(spanned.span.end);
		let Some(file_idx) = files.iter().position(|f| kw_abs >= f.start && kw_abs < f.end) else {
			continue;
		};
		let file = &files[file_idx];
		let local_start = spanned
			.span
			.start
			.saturating_sub(file.start)
			.min(file.content.len());
		let local_end = spanned
			.span
			.end
			.saturating_sub(file.start)
			.min(file.content.len())
			.max(local_start);

		let range = item_removal_range(&file.content, local_start, local_end);
		removals_per_file[file_idx].push(range);

		let (kind, name) = match &spanned.inner {
			Item::TypeAlias { name, .. } => ("type", name.inner),
			Item::Binding { name, .. } => ("let", name.inner),
			Item::FunctionDef { name, .. } => ("fn", name.inner),
		};
		removed.push(RemovedItem {
			file_id: file.id.clone(),
			kind,
			name: name.to_string(),
		});
	}

	let stripped_files = files
		.iter()
		.zip(removals_per_file.iter_mut())
		.map(|(file, ranges)| (file.id.clone(), apply_removals(&file.content, ranges)))
		.collect();

	Ok(StripResult {
		files: stripped_files,
		removed,
		kept_count,
	})
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnusedLocal {
	pub file_id: String,
	pub owner: String,
	pub name: String,
}

/// Finds unused local `x = ...;` bindings inside functions, closures, and top-level bindings.
/// Names starting with `_` are ignored.
pub fn find_unused_locals<'t>(source_map: &SourceMap, program: &Program<'t>) -> Vec<UnusedLocal> {
	struct LocalEntry<'t> {
		name: &'t str,
		used: bool,
		is_binding: bool,
	}

	fn mark_used<'t>(stack: &mut [LocalEntry<'t>], name: &str) {
		if let Some(entry) = stack.iter_mut().rev().find(|e| e.name == name) {
			entry.used = true;
		}
	}

	fn walk_block<'t>(
		block: &Block<'t>,
		stack: &mut Vec<LocalEntry<'t>>,
		owner: &str,
		file_id: &str,
		out: &mut Vec<UnusedLocal>,
	) {
		let saved = stack.len();
		for stmt in &block.statements {
			match stmt {
				Statement::Binding { name, expr } => {
					walk_expr(&expr.inner, stack, owner, file_id, out);
					stack.push(LocalEntry {
						name,
						used: false,
						is_binding: true,
					});
				},
				Statement::Expr(expr) => {
					walk_expr(&expr.inner, stack, owner, file_id, out);
				},
			}
		}
		walk_expr(&block.tail_expression.inner, stack, owner, file_id, out);
		for entry in stack.drain(saved..) {
			if entry.is_binding && !entry.used && !entry.name.starts_with('_') {
				out.push(UnusedLocal {
					file_id: file_id.to_string(),
					owner: owner.to_string(),
					name: entry.name.to_string(),
				});
			}
		}
	}

	fn walk_expr<'t>(
		expr: &Expr<'t>,
		stack: &mut Vec<LocalEntry<'t>>,
		owner: &str,
		file_id: &str,
		out: &mut Vec<UnusedLocal>,
	) {
		match expr {
			Expr::Bool(_) | Expr::Integer(_) | Expr::Float(_) | Expr::String(_) => {},
			Expr::Ident(name) => mark_used(stack, name),
			Expr::List(elems) => {
				for e in elems {
					walk_expr(&e.inner, stack, owner, file_id, out);
				}
			},
			Expr::Record(fields) => {
				for (_, v) in fields {
					walk_expr(&v.inner, stack, owner, file_id, out);
				}
			},
			Expr::Block(block) => walk_block(block, stack, owner, file_id, out),
			Expr::Call { callee, args } => {
				walk_expr(&callee.inner, stack, owner, file_id, out);
				for arg in args {
					walk_expr(&arg.expr.inner, stack, owner, file_id, out);
				}
			},
			Expr::If {
				cond,
				then_branch,
				else_branch,
			} => {
				walk_expr(&cond.inner, stack, owner, file_id, out);
				walk_block(&then_branch.inner, stack, owner, file_id, out);
				walk_block(&else_branch.inner, stack, owner, file_id, out);
			},
			Expr::Closure {
				parameters, body, ..
			} => {
				let saved = stack.len();
				for p in parameters {
					if let Some(def) = &p.default {
						walk_expr(&def.inner, stack, owner, file_id, out);
					}
					stack.push(LocalEntry {
						name: p.name.inner,
						used: true,
						is_binding: false,
					});
				}
				walk_expr(&body.inner, stack, owner, file_id, out);
				stack.truncate(saved);
			},
			Expr::Unary { operand, .. } => walk_expr(&operand.inner, stack, owner, file_id, out),
			Expr::Binary { lhs, rhs, .. } => {
				walk_expr(&lhs.inner, stack, owner, file_id, out);
				walk_expr(&rhs.inner, stack, owner, file_id, out);
			},
			Expr::FieldAccess { base, .. } => walk_expr(&base.inner, stack, owner, file_id, out),
			Expr::Index { base, index } => {
				walk_expr(&base.inner, stack, owner, file_id, out);
				walk_expr(&index.inner, stack, owner, file_id, out);
			},
		}
	}

	let files = source_map.files();
	let combined = source_map.combined();
	let mut out = Vec::new();

	for spanned in &program.items {
		let kw_abs = skip_ws_and_comments(combined, spanned.span.start).min(spanned.span.end);
		let file_id = files
			.iter()
			.find(|f| kw_abs >= f.start && kw_abs < f.end)
			.map_or("<unknown>", |f| f.id.as_str());

		match &spanned.inner {
			Item::TypeAlias { .. } => {},
			Item::Binding { name, expr, .. } => {
				let mut stack = Vec::new();
				walk_expr(&expr.inner, &mut stack, name.inner, file_id, &mut out);
			},
			Item::FunctionDef {
				name,
				parameters,
				body,
				..
			} => {
				let mut stack: Vec<LocalEntry<'t>> = Vec::with_capacity(parameters.len());
				for p in parameters {
					if let Some(def) = &p.default {
						walk_expr(&def.inner, &mut stack, name.inner, file_id, &mut out);
					}
					stack.push(LocalEntry {
						name: p.name.inner,
						used: true,
						is_binding: false,
					});
				}
				walk_expr(&body.inner, &mut stack, name.inner, file_id, &mut out);
			},
		}
	}

	out
}

/// An identifier reference whose name is not bound in local scope, top-level items, or builtins.
fn line_col(source_map: &SourceMap, abs_offset: usize) -> (String, usize, usize) {
	let (file_id, local) = source_map.resolve(abs_offset..abs_offset);
	let content = source_map
		.files()
		.iter()
		.find(|f| f.id == file_id)
		.map_or("", |f| &source_map.combined()[f.start..f.end]);
	let prefix = &content[..local.start.min(content.len())];
	let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
	let col = prefix.rsplit('\n').next().map_or(1, |s| s.chars().count() + 1);
	(file_id, line, col)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnresolvedIdent {
	pub file_id: String,
	pub line: usize,
	pub col: usize,
	pub owner: String,
	pub name: String,
}

/// Finds unresolved identifier references across all top-level bindings and functions
/// (including nested blocks and closures).
pub fn find_unresolved_idents<'t>(
	source_map: &SourceMap,
	program: &Program<'t>,
	builtins: &[&str],
) -> Vec<UnresolvedIdent> {
	let mut top_level: HashSet<&'t str> = HashSet::new();
	for spanned in &program.items {
		match &spanned.inner {
			Item::Binding { name, .. } | Item::FunctionDef { name, .. } => {
				top_level.insert(name.inner);
			},
			Item::TypeAlias { .. } => {},
		}
	}
	let builtin_set: HashSet<&str> = builtins.iter().copied().collect();

	struct Ctx<'a, 't> {
		source_map: &'a SourceMap,
		top_level: &'a HashSet<&'t str>,
		builtins: &'a HashSet<&'a str>,
		out: Vec<UnresolvedIdent>,
	}

	fn walk_block<'t>(block: &Block<'t>, stack: &mut Vec<&'t str>, owner: &str, ctx: &mut Ctx<'_, 't>) {
		let saved = stack.len();
		for stmt in &block.statements {
			match stmt {
				Statement::Binding { name, expr } => {
					walk_expr(expr, stack, owner, ctx);
					stack.push(name);
				},
				Statement::Expr(expr) => walk_expr(expr, stack, owner, ctx),
			}
		}
		walk_expr(&block.tail_expression, stack, owner, ctx);
		stack.truncate(saved);
	}

	fn walk_expr<'t>(expr: &Spanned<Expr<'t>>, stack: &mut Vec<&'t str>, owner: &str, ctx: &mut Ctx<'_, 't>) {
		match &expr.inner {
			Expr::Bool(_) | Expr::Integer(_) | Expr::Float(_) | Expr::String(_) => {},
			Expr::Ident(name) => {
				if !stack.contains(name) && !ctx.top_level.contains(name) && !ctx.builtins.contains(*name) {
					let (file_id, line, col) = line_col(ctx.source_map, expr.span.start);
					ctx.out.push(UnresolvedIdent {
						file_id,
						line,
						col,
						owner: owner.to_string(),
						name: (*name).to_string(),
					});
				}
			},
			Expr::List(elems) => {
				for e in elems {
					walk_expr(e, stack, owner, ctx);
				}
			},
			Expr::Record(fields) => {
				for (_, v) in fields {
					walk_expr(v, stack, owner, ctx);
				}
			},
			Expr::Block(block) => walk_block(block, stack, owner, ctx),
			Expr::Call { callee, args } => {
				walk_expr(callee, stack, owner, ctx);
				for arg in args {
					walk_expr(&arg.expr, stack, owner, ctx);
				}
			},
			Expr::If { cond, then_branch, else_branch } => {
				walk_expr(cond, stack, owner, ctx);
				walk_block(&then_branch.inner, stack, owner, ctx);
				walk_block(&else_branch.inner, stack, owner, ctx);
			},
			Expr::Closure { parameters, body, .. } => {
				let saved = stack.len();
				for p in parameters {
					if let Some(def) = &p.default {
						walk_expr(def, stack, owner, ctx);
					}
					stack.push(p.name.inner);
				}
				walk_expr(body, stack, owner, ctx);
				stack.truncate(saved);
			},
			Expr::Unary { operand, .. } => walk_expr(operand, stack, owner, ctx),
			Expr::Binary { lhs, rhs, .. } => {
				walk_expr(lhs, stack, owner, ctx);
				walk_expr(rhs, stack, owner, ctx);
			},
			Expr::FieldAccess { base, .. } => walk_expr(base, stack, owner, ctx),
			Expr::Index { base, index } => {
				walk_expr(base, stack, owner, ctx);
				walk_expr(index, stack, owner, ctx);
			},
		}
	}

	let mut ctx = Ctx {
		source_map,
		top_level: &top_level,
		builtins: &builtin_set,
		out: Vec::new(),
	};

	for spanned in &program.items {
		match &spanned.inner {
			Item::TypeAlias { .. } => {},
			Item::Binding { name, expr, .. } => {
				let mut stack = Vec::new();
				walk_expr(expr, &mut stack, name.inner, &mut ctx);
			},
			Item::FunctionDef { name, parameters, body, .. } => {
				let mut stack: Vec<&'t str> = Vec::with_capacity(parameters.len());
				for p in parameters {
					if let Some(def) = &p.default {
						walk_expr(def, &mut stack, name.inner, &mut ctx);
					}
					stack.push(p.name.inner);
				}
				walk_expr(body, &mut stack, name.inner, &mut ctx);
			},
		}
	}

	ctx.out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallError {
	pub file_id: String,
	pub line: usize,
	pub col: usize,
	pub owner: String,
	pub message: String,
}

#[derive(Clone)]
enum CallSig<'a, 't> {
	Borrowed(&'a [Parameter<'t>]),
	Builtin(Rc<Vec<Parameter<'t>>>),
	Arity(usize),
	Opaque,
}

impl<'a, 't> CallSig<'a, 't> {
	fn as_params(&self) -> Option<&[Parameter<'t>]> {
		match self {
			Self::Borrowed(params) => Some(params),
			Self::Builtin(params) => Some(params.as_slice()),
			Self::Arity(_) | Self::Opaque => None,
		}
	}
}

/// Validates call-site arity and named arguments against statically known function,
/// closure, and builtin signatures across all top-level bindings and functions.
pub fn find_call_errors<'t>(
	source_map: &SourceMap,
	program: &Program<'t>,
	env: &Environment<'t>,
) -> Vec<CallError> {
	let mut type_aliases: HashMap<&'t str, &Type<'t>> = HashMap::new();
	let mut final_top_level: HashMap<&'t str, usize> = HashMap::new();
	let mut top_level_defs: HashMap<&'t str, Vec<usize>> = HashMap::new();

	for (idx, spanned) in program.items.iter().enumerate() {
		match &spanned.inner {
			Item::TypeAlias { name, target } => {
				type_aliases.insert(name.inner, &target.inner);
			},
			Item::Binding { name, .. } | Item::FunctionDef { name, .. } => {
				final_top_level.insert(name.inner, idx);
				top_level_defs.entry(name.inner).or_default().push(idx);
			},
		}
	}

	struct Ctx<'a, 't> {
		source_map: &'a SourceMap,
		program: &'a Program<'t>,
		env: &'a Environment<'t>,
		type_aliases: &'a HashMap<&'t str, &'a Type<'t>>,
		final_top_level: &'a HashMap<&'t str, usize>,
		top_level_defs: &'a HashMap<&'t str, Vec<usize>>,
		out: Vec<CallError>,
	}

	fn push_error(ctx: &mut Ctx<'_, '_>, span: Span, owner: &str, message: String) {
		let (file_id, line, col) = line_col(ctx.source_map, span.start);
		ctx.out.push(CallError {
			file_id,
			line,
			col,
			owner: owner.to_string(),
			message,
		});
	}

	fn resolve_param_sig<'a, 't>(mut ty: &'a Type<'t>, aliases: &HashMap<&'t str, &'a Type<'t>>) -> CallSig<'a, 't> {
		for _ in 0..16 {
			if matches!(ty.kind, TypeKind::Unresolved)
				&& let Some(alias) = ty.alias
				&& let Some(&next) = aliases.get(alias)
			{
				ty = next;
				continue;
			}
			break;
		}
		match &ty.kind {
			TypeKind::Function { parameter_types, .. } => CallSig::Arity(parameter_types.len()),
			_ => CallSig::Opaque,
		}
	}

	fn resolve_item_sig<'a, 't>(
		item_idx: usize,
		ctx: &Ctx<'a, 't>,
		depth: usize,
	) -> CallSig<'a, 't> {
		if depth >= 16 {
			return CallSig::Opaque;
		}
		match &ctx.program.items[item_idx].inner {
			Item::FunctionDef { parameters, .. } => CallSig::Borrowed(parameters),
			Item::Binding { expr, .. } => match &expr.inner {
				Expr::Closure { parameters, .. } => CallSig::Borrowed(parameters),
				Expr::Ident(target) => {
					if let Some(&prev_idx) = ctx
						.top_level_defs
						.get(target)
						.and_then(|defs| defs.iter().rfind(|&&d| d < item_idx))
					{
						resolve_item_sig(prev_idx, ctx, depth + 1)
					} else if let Some(Spanned { inner: Value::Builtin(b), .. }) = ctx.env.get(target) {
						CallSig::Builtin(Rc::clone(&b.parameters))
					} else {
						CallSig::Opaque
					}
				},
				_ => CallSig::Opaque,
			},
			Item::TypeAlias { .. } => CallSig::Opaque,
		}
	}

	fn resolve_callee<'a, 't>(
		expr: &'a Expr<'t>,
		stack: &[(&'t str, CallSig<'a, 't>)],
		in_binding_idx: Option<usize>,
		ctx: &Ctx<'a, 't>,
	) -> (Option<&'t str>, CallSig<'a, 't>) {
		match expr {
			Expr::Closure { parameters, .. } => (None, CallSig::Borrowed(parameters)),
			Expr::Ident(name) => {
				if let Some((_, sig)) = stack.iter().rev().find(|(n, _)| *n == *name) {
					return (Some(name), sig.clone());
				}
				let top_idx = if let Some(cur_idx) = in_binding_idx {
					ctx.top_level_defs
						.get(name)
						.and_then(|defs| defs.iter().rfind(|&&d| d < cur_idx).copied())
				} else {
					ctx.final_top_level.get(name).copied()
				};
				if let Some(idx) = top_idx {
					return (Some(name), resolve_item_sig(idx, ctx, 0));
				}
				if let Some(Spanned { inner: Value::Builtin(b), .. }) = ctx.env.get(name) {
					return (Some(name), CallSig::Builtin(Rc::clone(&b.parameters)));
				}
				(Some(name), CallSig::Opaque)
			},
			_ => (None, CallSig::Opaque),
		}
	}

	fn validate_call<'t>(
		callee_name: Option<&'t str>,
		sig: &CallSig<'_, 't>,
		args: &[(Option<Spanned<&'t str>>, Span)],
		call_span: Span,
		owner: &str,
		ctx: &mut Ctx<'_, 't>,
	) {
		let callee_label = callee_name.map_or_else(|| "closure".to_string(), |n| format!("`{n}`"));
		if let CallSig::Arity(arity) = sig {
			let mut named_mode: Option<&'t str> = None;
			for (arg_name, arg_span) in args {
				if let Some(name) = arg_name {
					named_mode = Some(name.inner);
				} else if let Some(named_name) = named_mode {
					push_error(
						ctx,
						*arg_span,
						owner,
						format!("positional argument after named argument `{named_name}` in call to {callee_label}"),
					);
					return;
				}
			}
			if args.len() > *arity {
				push_error(
					ctx,
					call_span,
					owner,
					format!(
						"too many arguments in call to {callee_label}: expected at most {arity}, got {}",
						args.len()
					),
				);
			}
			return;
		}
		let Some(parameters) = sig.as_params() else {
			return;
		};

		let mut filled: Vec<Option<Span>> = vec![None; parameters.len()];
		let mut named_mode: Option<&'t str> = None;
		let mut positional_idx = 0usize;
		let mut had_arg_error = false;

		for (arg_name, arg_span) in args {
			if let Some(name) = arg_name {
				named_mode = Some(name.inner);
				match parameters.iter().position(|p| p.name.inner == name.inner) {
					Some(idx) => {
						if filled[idx].is_some() {
							had_arg_error = true;
							push_error(
								ctx,
								name.span,
								owner,
								format!("duplicate argument `{}` in call to {callee_label}", name.inner),
							);
						} else {
							filled[idx] = Some(*arg_span);
						}
					},
					None => {
						had_arg_error = true;
						let available: Vec<&'t str> = parameters.iter().map(|p| p.name.inner).collect();
						let suggestion = find_similar(name.inner, &available)
							.map_or_else(String::new, |s| format!(" (did you mean `{s}`?)"));
						push_error(
							ctx,
							name.span,
							owner,
							format!("unknown named argument `{}` in call to {callee_label}{suggestion}", name.inner),
						);
					},
				}
			} else {
				if let Some(named_name) = named_mode {
					had_arg_error = true;
					push_error(
						ctx,
						*arg_span,
						owner,
						format!("positional argument after named argument `{named_name}` in call to {callee_label}"),
					);
					break;
				}
				if positional_idx < parameters.len() {
					filled[positional_idx] = Some(*arg_span);
					positional_idx += 1;
				} else {
					had_arg_error = true;
					push_error(
						ctx,
						*arg_span,
						owner,
						format!(
							"too many arguments in call to {callee_label}: expected at most {}, got {}",
							parameters.len(),
							args.len()
						),
					);
					break;
				}
			}
		}

		if !had_arg_error {
			for (idx, param) in parameters.iter().enumerate() {
				if filled[idx].is_none() && param.default.is_none() {
					push_error(
						ctx,
						call_span,
						owner,
						format!("missing required argument `{}` in call to {callee_label}", param.name.inner),
					);
				}
			}
		}
	}

	fn walk_block<'a, 't>(
		block: &'a Block<'t>,
		stack: &mut Vec<(&'t str, CallSig<'a, 't>)>,
		in_binding_idx: Option<usize>,
		owner: &str,
		ctx: &mut Ctx<'a, 't>,
	) {
		let saved = stack.len();
		for stmt in &block.statements {
			match stmt {
				Statement::Binding { name, expr } => {
					walk_expr(expr, stack, in_binding_idx, owner, ctx);
					let sig = match &expr.inner {
						Expr::Closure { parameters, .. } => CallSig::Borrowed(parameters),
						Expr::Ident(_) => resolve_callee(&expr.inner, stack, in_binding_idx, ctx).1,
						_ => CallSig::Opaque,
					};
					stack.push((name, sig));
				},
				Statement::Expr(expr) => walk_expr(expr, stack, in_binding_idx, owner, ctx),
			}
		}
		walk_expr(&block.tail_expression, stack, in_binding_idx, owner, ctx);
		stack.truncate(saved);
	}

	fn walk_expr<'a, 't>(
		expr: &'a Spanned<Expr<'t>>,
		stack: &mut Vec<(&'t str, CallSig<'a, 't>)>,
		in_binding_idx: Option<usize>,
		owner: &str,
		ctx: &mut Ctx<'a, 't>,
	) {
		match &expr.inner {
			Expr::Bool(_) | Expr::Integer(_) | Expr::Float(_) | Expr::String(_) | Expr::Ident(_) => {},
			Expr::List(elems) => {
				for e in elems {
					walk_expr(e, stack, in_binding_idx, owner, ctx);
				}
			},
			Expr::Record(fields) => {
				for (_, v) in fields {
					walk_expr(v, stack, in_binding_idx, owner, ctx);
				}
			},
			Expr::Block(block) => walk_block(block, stack, in_binding_idx, owner, ctx),
			Expr::Call { callee, args } => {
				let (callee_name, sig) = resolve_callee(&callee.inner, stack, in_binding_idx, ctx);
				let call_args: Vec<_> = args.iter().map(|a| (a.name, a.expr.span)).collect();
				validate_call(callee_name, &sig, &call_args, expr.span, owner, ctx);
				walk_expr(callee, stack, in_binding_idx, owner, ctx);
				for arg in args {
					walk_expr(&arg.expr, stack, in_binding_idx, owner, ctx);
				}
			},
			Expr::If { cond, then_branch, else_branch } => {
				walk_expr(cond, stack, in_binding_idx, owner, ctx);
				walk_block(&then_branch.inner, stack, in_binding_idx, owner, ctx);
				walk_block(&else_branch.inner, stack, in_binding_idx, owner, ctx);
			},
			Expr::Closure { parameters, body, .. } => {
				let saved = stack.len();
				for p in parameters {
					if let Some(def) = &p.default {
						walk_expr(def, stack, in_binding_idx, owner, ctx);
					}
					let sig = resolve_param_sig(&p.ty.inner, ctx.type_aliases);
					stack.push((p.name.inner, sig));
				}
				walk_expr(body, stack, in_binding_idx, owner, ctx);
				stack.truncate(saved);
			},
			Expr::Unary { operand, .. } => walk_expr(operand, stack, in_binding_idx, owner, ctx),
			Expr::Binary { op: BinaryOp::Pipe, lhs, rhs } => {
				walk_expr(lhs, stack, in_binding_idx, owner, ctx);
				match &rhs.inner {
					Expr::Call { callee, args } => {
						let (callee_name, sig) = resolve_callee(&callee.inner, stack, in_binding_idx, ctx);
						let mut call_args = Vec::with_capacity(args.len() + 1);
						call_args.push((None, lhs.span));
						call_args.extend(args.iter().map(|a| (a.name, a.expr.span)));
						validate_call(callee_name, &sig, &call_args, expr.span, owner, ctx);
						walk_expr(callee, stack, in_binding_idx, owner, ctx);
						for arg in args {
							walk_expr(&arg.expr, stack, in_binding_idx, owner, ctx);
						}
					},
					_ => {
						let (callee_name, sig) = resolve_callee(&rhs.inner, stack, in_binding_idx, ctx);
						validate_call(callee_name, &sig, &[(None, lhs.span)], expr.span, owner, ctx);
						walk_expr(rhs, stack, in_binding_idx, owner, ctx);
					},
				}
			},
			Expr::Binary { op: BinaryOp::PipeMap, lhs, rhs } => {
				walk_expr(lhs, stack, in_binding_idx, owner, ctx);
				let (callee_name, sig) = resolve_callee(&rhs.inner, stack, in_binding_idx, ctx);
				validate_call(callee_name, &sig, &[(None, rhs.span)], expr.span, owner, ctx);
				walk_expr(rhs, stack, in_binding_idx, owner, ctx);
			},
			Expr::Binary { lhs, rhs, .. } => {
				walk_expr(lhs, stack, in_binding_idx, owner, ctx);
				walk_expr(rhs, stack, in_binding_idx, owner, ctx);
			},
			Expr::FieldAccess { base, .. } => walk_expr(base, stack, in_binding_idx, owner, ctx),
			Expr::Index { base, index } => {
				walk_expr(base, stack, in_binding_idx, owner, ctx);
				walk_expr(index, stack, in_binding_idx, owner, ctx);
			},
		}
	}

	let mut ctx = Ctx {
		source_map,
		program,
		env,
		type_aliases: &type_aliases,
		final_top_level: &final_top_level,
		top_level_defs: &top_level_defs,
		out: Vec::new(),
	};

	for (idx, spanned) in program.items.iter().enumerate() {
		match &spanned.inner {
			Item::TypeAlias { .. } => {},
			Item::Binding { name, expr, .. } => {
				let mut stack = Vec::new();
				walk_expr(expr, &mut stack, Some(idx), name.inner, &mut ctx);
			},
			Item::FunctionDef { name, parameters, body, .. } => {
				let mut stack = Vec::with_capacity(parameters.len());
				for p in parameters {
					if let Some(def) = &p.default {
						walk_expr(def, &mut stack, None, name.inner, &mut ctx);
					}
					let sig = resolve_param_sig(&p.ty.inner, ctx.type_aliases);
					stack.push((p.name.inner, sig));
				}
				walk_expr(body, &mut stack, None, name.inner, &mut ctx);
			},
		}
	}

	ctx.out
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::parser;
	use chumsky::Parser as _;

	fn strip_single(src: &str, entries: &[&str]) -> (String, Vec<RemovedItem>) {
		let mut sm = SourceMap::new();
		sm.push("test.ulam", src.to_string());
		let (program, errors) = parser::parser().parse(sm.combined()).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.unwrap();
		let res = strip_program(&sm, &program, entries).unwrap();
		(res.files.into_iter().next().unwrap().1, res.removed)
	}

	#[test]
	fn strips_unused_fn_binding_and_type_alias() {
		let src = "\
#!/usr/bin/env ulam test.ulam
// File header

type UnusedVec = (x: float, y: float);
type UsedNum = int;

let UNUSED_CONST = 99;
let USED_CONST = 41;

/// Doc for unused helper
fn unused_helper(x: int) -> int = x * 2;

fn used_helper(x: UsedNum) -> UsedNum = x + USED_CONST;

fn main() -> int = used_helper(1);
";
		let (stripped, removed) = strip_single(src, &["main"]);
		let names: Vec<(&str, &str)> = removed.iter().map(|r| (r.kind, r.name.as_str())).collect();
		assert_eq!(
			names,
			vec![("type", "UnusedVec"), ("let", "UNUSED_CONST"), ("fn", "unused_helper")]
		);
		assert!(stripped.contains("#!/usr/bin/env ulam test.ulam"));
		assert!(stripped.contains("// File header"));
		assert!(stripped.contains("type UsedNum = int;"));
		assert!(stripped.contains("let USED_CONST = 41;"));
		assert!(stripped.contains("fn used_helper"));
		assert!(stripped.contains("fn main()"));
		assert!(!stripped.contains("UnusedVec"));
		assert!(!stripped.contains("UNUSED_CONST"));
		assert!(!stripped.contains("unused_helper"));
		assert!(!stripped.contains("Doc for unused helper"));
	}

	#[test]
	fn respects_local_shadowing_of_top_level_names() {
		let src = "\
fn foo() -> int = 10;

fn main() -> int {
    foo = 5;
    foo + 1
}
";
		let (stripped, removed) = strip_single(src, &["main"]);
		assert_eq!(removed.len(), 1);
		assert_eq!(removed[0].name, "foo");
		assert!(!stripped.contains("fn foo()"));
	}

	#[test]
	fn keeps_transitive_type_and_closure_and_pipe_dependencies() {
		let src = "\
type Inner = float;
type Outer = [Inner];
type Dead = bool;

fn step(x: Inner) -> Inner = x + 1.0;

fn run(xs: Outer) -> Outer = xs |>> step;

fn main() -> Outer = run([1.0, 2.0]);
";
		let (stripped, removed) = strip_single(src, &["main"]);
		assert_eq!(removed.len(), 1);
		assert_eq!(removed[0].name, "Dead");
		assert!(stripped.contains("type Inner = float;"));
		assert!(stripped.contains("type Outer = [Inner];"));
		assert!(stripped.contains("fn step"));
		assert!(stripped.contains("fn run"));
	}

	#[test]
	fn handles_top_level_shadowing_and_binding_order() {
		let src = "\
let x = 10;
let y = x + 1;
let x = 20;

fn main() -> int = y;
";
		let (stripped, removed) = strip_single(src, &["main"]);
		// `y` depends on the first `x = 10`, so the second `x = 20` is unused!
		assert_eq!(removed.len(), 1);
		assert_eq!(removed[0].name, "x");
		assert!(stripped.contains("let x = 10;"));
		assert!(!stripped.contains("let x = 20;"));
	}

	#[test]
	fn errors_on_missing_entry_point() {
		let src = "fn helper() -> int = 1;";
		let mut sm = SourceMap::new();
		sm.push("test.ulam", src.to_string());
		let (program, _) = parser::parser().parse(sm.combined()).into_output_errors();
		let err = strip_program(&sm, &program.unwrap(), &["main"]).unwrap_err();
		assert!(err.contains("Entry point 'main' not found"), "got: {err}");
	}

	#[test]
	fn finds_unused_local_bindings_and_ignores_underscore() {
		let src = "\
fn main() -> int {
    used = 10;
    unused = 20;
    _ignored = 30;
    used + 1
}
";
		let mut sm = SourceMap::new();
		sm.push("test.ulam", src.to_string());
		let (program, errors) = parser::parser().parse(sm.combined()).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let locals = find_unused_locals(&sm, &program.unwrap());
		assert_eq!(locals.len(), 1);
		assert_eq!(locals[0].owner, "main");
		assert_eq!(locals[0].name, "unused");
	}

	#[test]
	fn finds_unresolved_idents_including_inside_closures() {
		let src = r#"
			fn helper(x: float) -> float = x + 1.0;
			fn main(seed: int) -> float {
				c = fn(p: float) -> float { helper(p) + missing_fn(p) };
				c(1.0) + missing_var
			}
		"#;
		let mut sm = SourceMap::new();
		sm.push("test.ulam", src.to_string());
		let (program, errors) = parser::parser().parse(sm.combined()).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.unwrap();
		let unresolved = find_unresolved_idents(&sm, &program, &["sin", "cos"]);
		let names: Vec<&str> = unresolved.iter().map(|u| u.name.as_str()).collect();
		assert_eq!(names, vec!["missing_fn", "missing_var"]);
	}

	fn check_calls_with_std(src: &str) -> Vec<CallError> {
		let mut sm = SourceMap::new();
		sm.push("test.ulam", src.to_string());
		let (program, errors) = parser::parser().parse(sm.combined()).into_output_errors();
		assert!(errors.is_empty(), "parse errors: {:?}", errors);
		let program = program.unwrap();
		let mut env = Environment::new_root();
		crate::builtins::register_std_builtins(&mut env);
		find_call_errors(&sm, &program, &env)
	}

	#[test]
	fn validates_arity_and_named_args_for_user_fns_and_builtins() {
		let src = r#"
			fn add(left: int, right: int = 1) -> int = left + right;
			fn main() -> float {
				a = add();
				b = add(1, 2, 3);
				c = add(1, rihgt: 2);
				d = add(1, left: 2);
				e = add(left: 1, 2);
				f = sin(1.0, 2.0);
				g = noise(1, 2.0, 3.0, sed: 4.0);
				float(a + b + c + d + e) + f + g
			}
		"#;
		let errs = check_calls_with_std(src);
		let msgs: Vec<&str> = errs.iter().map(|e| e.message.as_str()).collect();
		assert_eq!(
			msgs,
			vec![
				"missing required argument `left` in call to `add`",
				"too many arguments in call to `add`: expected at most 2, got 3",
				"unknown named argument `rihgt` in call to `add` (did you mean `right`?)",
				"duplicate argument `left` in call to `add`",
				"positional argument after named argument `left` in call to `add`",
				"too many arguments in call to `sin`: expected at most 1, got 2",
				"unknown named argument `sed` in call to `noise` (did you mean `seed`?)",
			]
		);
	}

	#[test]
	fn accepts_valid_defaults_named_args_pipes_and_optional_builtins() {
		let src = r#"
			fn add(left: int, right: int = 10) -> int = left + right;
			fn step(x: float) -> float = x + 1.0;
			fn main() -> float {
				a = add(1);
				b = add(right: 2, left: 3);
				c = 5 |> add(right: 6);
				d = 1.0 |> step;
				e = [1.0, 2.0] |>> step;
				n2 = noise(1, 0.5, 0.5);
				n3 = noise(1, 0.5, 0.5, 0.5);
				w2 = worley(1, 0.5, 0.5);
				s = catmull_rom([(x: 0.0, y: 0.0, z: 0.0), (x: 1.0, y: 0.0, z: 0.0)]);
				d + n2 + n3 + w2.d1 + e[0] + float(a + b + c) + eval_frame(s, 0.5).p.x
			}
		"#;
		let errs = check_calls_with_std(src);
		assert!(errs.is_empty(), "expected no call errors, got: {:?}", errs);
	}

	#[test]
	fn validates_pipes_closures_shadowing_and_fn_type_aliases() {
		let src = r#"
			type EvalFn = fn(float, float) -> float;
			fn needs_two(a: float, b: float) -> float = a + b;
			fn call_alias(f: EvalFn) -> float = f(1.0, 2.0, 3.0);
			fn main() -> float {
				local_cl = fn(x: float, y: float = 1.0) -> float { x + y };
				ok = local_cl(2.0);
				bad_cl = local_cl(2.0, nope: 3.0);
				bad_pipe = 1.0 |> needs_two;
				bad_map = [1.0, 2.0] |>> needs_two;
				sin = fn(a: float, b: float) -> float { a + b };
				shadow_ok = sin(1.0, 2.0);
				shadow_bad = sin(1.0);
				ok + bad_cl + bad_pipe + bad_map[0] + shadow_ok + shadow_bad + call_alias(needs_two)
			}
		"#;
		let errs = check_calls_with_std(src);
		let msgs: Vec<&str> = errs.iter().map(|e| e.message.as_str()).collect();
		assert_eq!(
			msgs,
			vec![
				"too many arguments in call to `f`: expected at most 2, got 3",
				"unknown named argument `nope` in call to `local_cl`",
				"missing required argument `b` in call to `needs_two`",
				"missing required argument `b` in call to `needs_two`",
				"missing required argument `b` in call to `sin`",
			]
		);
	}
}

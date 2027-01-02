use super::*;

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
	Borrowed(&'a [Parameter<'t>], Option<&'a Type<'t>>),
	Builtin(Rc<Vec<Parameter<'t>>>, Rc<Spanned<Type<'t>>>, &'static [(&'static str, &'static str)]),
	Arity { arity: usize, signature: String },
	Opaque,
}

impl<'a, 't> CallSig<'a, 't> {
	fn as_params(&self) -> Option<&[Parameter<'t>]> {
		match self {
			Self::Borrowed(params, _) => Some(params),
			Self::Builtin(params, _, _) => Some(params.as_slice()),
			Self::Arity { .. } | Self::Opaque => None,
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
			TypeKind::Function {
				parameter_types,
				return_type,
			} => CallSig::Arity {
				arity: parameter_types.len(),
				signature: format_function_type_signature(parameter_types, &return_type.inner),
			},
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
			Item::FunctionDef {
				parameters,
				return_type,
				..
			} => CallSig::Borrowed(parameters, Some(&return_type.inner)),
			Item::Binding { expr, .. } => match &expr.inner {
				Expr::Closure {
					parameters,
					return_type,
					..
				} => CallSig::Borrowed(parameters, Some(&return_type.inner)),
				Expr::Ident(target) => {
					if let Some(&prev_idx) = ctx
						.top_level_defs
						.get(target)
						.and_then(|defs| defs.iter().rfind(|&&d| d < item_idx))
					{
						resolve_item_sig(prev_idx, ctx, depth + 1)
					} else if let Some(Spanned { inner: Value::Builtin(b), .. }) = ctx.env.get(target) {
						CallSig::Builtin(Rc::clone(&b.parameters), Rc::clone(&b.return_type), b.named_aliases)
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
			Expr::Closure {
				parameters,
				return_type,
				..
			} => (None, CallSig::Borrowed(parameters, Some(&return_type.inner))),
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
					return (
						Some(name),
						CallSig::Builtin(Rc::clone(&b.parameters), Rc::clone(&b.return_type), b.named_aliases),
					);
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
		let signature = match sig {
			CallSig::Arity { signature, .. } => signature.clone(),
			CallSig::Borrowed(parameters, return_type) => format_signature(callee_name, parameters, *return_type),
			CallSig::Builtin(parameters, return_type, _) => {
				format_signature(callee_name, parameters.as_slice(), Some(&return_type.inner))
			},
			CallSig::Opaque => return,
		};
		let signature_note = format!(" (signature: {signature})");
		if let CallSig::Arity { arity, .. } = sig {
			let arity = *arity;
			let mut named_mode: Option<&'t str> = None;
			for (arg_name, arg_span) in args {
				if let Some(name) = arg_name {
					named_mode = Some(name.inner);
				} else if let Some(named_name) = named_mode {
					push_error(
						ctx,
						*arg_span,
						owner,
						format!(
							"positional argument after named argument `{named_name}` in call to {callee_label}{signature_note}"
						),
					);
					return;
				}
			}
			if args.len() > arity {
				push_error(
					ctx,
					call_span,
					owner,
					format!(
						"too many arguments in call to {callee_label}: expected at most {arity}, got {}{signature_note}",
						args.len()
					),
				);
			}
			return;
		}
		let Some(parameters) = sig.as_params() else {
			return;
		};

		let aliases: &[(&'static str, &'static str)] = match sig {
			CallSig::Builtin(_, _, aliases) => *aliases,
			_ => &[],
		};
		let mut filled: Vec<Option<Span>> = vec![None; parameters.len()];
		let mut named_mode: Option<&'t str> = None;
		let mut positional_idx = 0usize;
		let mut had_arg_error = false;

		for (arg_name, arg_span) in args {
			if let Some(name) = arg_name {
				named_mode = Some(name.inner);
				let param_idx = parameters.iter().position(|p| p.name.inner == name.inner)
					.or_else(|| aliases.iter().find(|(alias, _)| *alias == name.inner)
						.and_then(|(_, canonical)| parameters.iter().position(|p| p.name.inner == *canonical)));
				match param_idx {
					Some(idx) => {
						if filled[idx].is_some() {
							had_arg_error = true;
							push_error(
								ctx,
								name.span,
								owner,
								format!(
									"duplicate argument `{}` in call to {callee_label}{signature_note}",
									parameters[idx].name.inner
								),
							);
						} else {
							filled[idx] = Some(*arg_span);
						}
					},
					None => {
						had_arg_error = true;
						let mut available: Vec<&'t str> = parameters.iter().map(|p| p.name.inner).collect();
						available.extend(aliases.iter().map(|(alias, _)| *alias));
						let suggestion = find_similar(name.inner, &available)
							.map_or_else(String::new, |s| format!(" (did you mean `{s}`?)"));
						push_error(
							ctx,
							name.span,
							owner,
							format!(
								"unknown named argument `{}` in call to {callee_label}{suggestion}{signature_note}",
								name.inner
							),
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
						format!(
							"positional argument after named argument `{named_name}` in call to {callee_label}{signature_note}"
						),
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
							"too many arguments in call to {callee_label}: expected at most {}, got {}{signature_note}",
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
						format!(
							"missing required argument `{}` in call to {callee_label}{signature_note}",
							param.name.inner
						),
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
						Expr::Closure {
							parameters,
							return_type,
							..
						} => CallSig::Borrowed(parameters, Some(&return_type.inner)),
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

use super::*;

// ---------------------------------------------------------------------------
// Function info / dependency collection

#[derive(Clone)]
pub(crate) struct FnInfo<'t> {
	pub(crate) params: Vec<(&'t str, JType<'t>)>,
	pub(crate) ret: JType<'t>,
	pub(crate) body: Rc<Spanned<Expr<'t>>>,
	pub(crate) globals: HashMap<&'t str, (JType<'t>, Vec<SVal>)>,
	pub(crate) spline_globals: HashMap<&'t str, Rc<crate::cubic_path::CubicPath>>,
	/// Read-only list globals stored as `(elem_type, element_count, packed_u64_slots)`.
	pub(crate) list_globals: HashMap<&'t str, (JType<'t>, usize, Vec<u64>)>,
	/// Read-only packed list buffers referenced by `JType::List` slots nested inside `globals`.
	/// Each entry is `(element_count, packed_u64_slots)` indexed by the first `SVal::I` slot.
	pub(crate) packed_lists: Vec<(usize, Vec<u64>)>,
	/// Disambiguated `infos` key for each captured record-field callee `(base, field)`.
	pub(crate) field_callee_keys: HashMap<(&'t str, &'t str), String>,
}

const SCALAR_BUILTINS: [&str; 15] = [
	"sin", "cos", "tan", "asin", "acos", "exp", "ln", "floor", "ceil", "round", "fract", "sqrt", "abs", "atan2", "int",
];

fn match_range_pipe_map<'t, 'a>(
	lhs: &'a Spanned<Expr<'t>>,
	rhs: &'a Spanned<Expr<'t>>,
	bound: &HashSet<&'t str>,
) -> Option<(&'a Spanned<Expr<'t>>, &'a Spanned<Expr<'t>>, &'t str, &'a Spanned<Expr<'t>>)> {
	if let Expr::Call { callee, .. } = &lhs.inner {
		if let Expr::Ident("range") = callee.inner {
			if bound.contains("range") {
				return None;
			}
		}
	}
	match_range_pipe_map_unbounded(lhs, rhs)
}

pub(super) fn match_range_pipe_map_unbounded<'t, 'a>(
	lhs: &'a Spanned<Expr<'t>>,
	rhs: &'a Spanned<Expr<'t>>,
) -> Option<(&'a Spanned<Expr<'t>>, &'a Spanned<Expr<'t>>, &'t str, &'a Spanned<Expr<'t>>)> {
	let Expr::Call { callee, args } = &lhs.inner else {
		return None;
	};
	let Expr::Ident("range") = callee.inner else {
		return None;
	};
	if args.len() != 2 {
		return None;
	}
	let mut start_expr: Option<&Spanned<Expr<'t>>> = None;
	let mut stop_expr: Option<&Spanned<Expr<'t>>> = None;
	let mut pos = 0usize;
	for arg in args {
		match arg.name.as_ref().map(|n| n.inner) {
			Some("start") => start_expr = Some(&arg.expr),
			Some("stop") => stop_expr = Some(&arg.expr),
			Some(_) => return None,
			None => {
				if pos == 0 {
					start_expr = Some(&arg.expr);
				} else if pos == 1 {
					stop_expr = Some(&arg.expr);
				}
				pos += 1;
			},
		}
	}
	let (start_expr, stop_expr) = (start_expr?, stop_expr?);
	let Expr::Closure { parameters, body, .. } = &rhs.inner else {
		return None;
	};
	if parameters.len() != 1 {
		return None;
	}
	Some((start_expr, stop_expr, parameters[0].name.inner, body))
}

struct Walker<'t> {
	free: HashSet<&'t str>,
	callees: HashSet<&'t str>,
	field_callees: HashSet<(&'t str, &'t str)>,
	unsupported: bool,
	unsupported_reason: &'static str,
}

impl<'t> Walker<'t> {
	fn walk_expr(&mut self, expr: &Spanned<Expr<'t>>, bound: &mut HashSet<&'t str>) {
		match &expr.inner {
			Expr::Ident(name) => {
				if !bound.contains(name) {
					self.free.insert(name);
				}
			},
			Expr::Call { callee, args } => {
				let is_sdf_tube = matches!(&callee.inner, Expr::Ident("sdf_tube"));
				let is_sdf_bounded = matches!(&callee.inner, Expr::Ident("sdf_bounded" | "sdf_bounded_box"));
				match &callee.inner {
					Expr::Ident(name) => {
						if bound.contains(name) {
							self.unsupported = true;
							self.unsupported_reason = "callee bound locally";
						} else {
							self.callees.insert(name);
						}
					},
					Expr::FieldAccess { base, field } => {
						if let Expr::Ident(base_name) = &base.inner {
							if bound.contains(base_name) {
								self.unsupported = true;
								self.unsupported_reason = "callee bound locally";
							} else {
								self.field_callees.insert((base_name, field.inner));
							}
						} else {
							self.unsupported = true;
							self.unsupported_reason = "complex callee";
							self.walk_expr(callee, bound);
						}
					},
					_ => {
						self.unsupported = true;
						self.unsupported_reason = "complex callee";
						self.walk_expr(callee, bound);
					},
				}
				let mut pos_idx = 0usize;
				for arg in args {
					let is_radius_arg = is_sdf_tube
						&& (matches!(arg.name.as_ref().map(|n| n.inner), Some("radius"))
							|| (arg.name.is_none() && pos_idx == 2));
					let is_eval_arg = is_sdf_bounded
						&& (matches!(arg.name.as_ref().map(|n| n.inner), Some("eval"))
							|| (arg.name.is_none() && pos_idx == 3));
					if arg.name.is_none() {
						pos_idx += 1;
					}
					if is_radius_arg || is_eval_arg {
						match &arg.expr.inner {
							Expr::Closure { parameters, body, .. } if parameters.len() == 1 => {
								let mut inner_bound = bound.clone();
								inner_bound.insert(parameters[0].name.inner);
								self.walk_expr(body, &mut inner_bound);
								continue;
							},
							Expr::Ident(fn_name) if !bound.contains(fn_name) => {
								self.callees.insert(fn_name);
								continue;
							},
							_ => {},
						}
					}
					self.walk_expr(&arg.expr, bound);
				}
			},
			Expr::Block(block) => self.walk_block(block, bound),
			Expr::If { cond, then_branch, else_branch } => {
				self.walk_expr(cond, bound);
				self.walk_block(&then_branch.inner, bound);
				self.walk_block(&else_branch.inner, bound);
			},
			Expr::Closure { .. } => {
				self.unsupported = true;
				self.unsupported_reason = "nested closure";
			},
			Expr::List(elements) => {
				for element in elements {
					self.walk_expr(element, bound);
				}
			},
			Expr::Record(fields) => {
				for (_, field_expr) in fields {
					self.walk_expr(field_expr, bound);
				}
			},
			Expr::Unary { operand, .. } => self.walk_expr(operand, bound),
			Expr::Binary { op, lhs, rhs } => {
				if *op == BinaryOp::PipeMap {
					if let Some((start_expr, stop_expr, param_name, body_expr)) =
						match_range_pipe_map(lhs, rhs, bound)
					{
						self.walk_expr(start_expr, bound);
						self.walk_expr(stop_expr, bound);
						let mut inner_bound = bound.clone();
						inner_bound.insert(param_name);
						self.walk_expr(body_expr, &mut inner_bound);
						return;
					}
				}
				self.walk_expr(lhs, bound);
				self.walk_expr(rhs, bound);
			},
			Expr::FieldAccess { base, .. } => self.walk_expr(base, bound),
			Expr::Index { base, index } => {
				self.walk_expr(base, bound);
				self.walk_expr(index, bound);
			},
			Expr::Bool(_) | Expr::Integer(_) | Expr::Float(_) | Expr::String(_) => {},
		}
	}

	fn walk_block(&mut self, block: &Block<'t>, bound: &mut HashSet<&'t str>) {
		let mut inner: HashSet<&'t str> = bound.clone();
		for stmt in &block.statements {
			match stmt {
				Statement::Binding { name, expr } => {
					self.walk_expr(expr, &mut inner);
					inner.insert(*name);
				},
				Statement::Expr(e) => self.walk_expr(e, &mut inner),
			}
		}
		self.walk_expr(&block.tail_expression, &mut inner);
		for name in inner.drain() {
			bound.insert(name);
		}
	}
}

/// Builds (but does not yet insert) the `FnInfo` for one function value,
/// collecting its free scalar globals and callee names via `walker_out`.
fn make_fn_info<'t>(
	name: &str,
	parameters: &[Parameter<'t>],
	return_type: &Spanned<crate::ast::Type<'t>>,
	body: Rc<Spanned<Expr<'t>>>,
	captured: &Environment<'t>,
) -> Option<(FnInfo<'t>, Walker<'t>)> {
	let registry = captured.type_registry.borrow();
	let mut param_tys = Vec::with_capacity(parameters.len());
	for param in parameters {
		match jtype_of_type(&registry, &param.ty) {
			Some(jty) => param_tys.push((param.name.inner, jty)),
			None => {
				record_expected_skip(format!(
					"parameter `{}` in `{name}` has unsupported JIT type `{}`",
					param.name.inner,
					param.ty.inner,
				));
				return None;
			},
		}
	}
	let ret = match jtype_of_type(&registry, return_type) {
		Some(jty) if !jty.contains_cubic_path() => jty,
		_ => {
			record_expected_skip(format!(
				"return type `{}` in `{name}` is unsupported by JIT",
				return_type.inner,
			));
			return None;
		},
	};
	drop(registry);

	let mut walker = Walker {
		free: HashSet::new(),
		callees: HashSet::new(),
		field_callees: HashSet::new(),
		unsupported: false,
		unsupported_reason: "",
	};
	let mut bound: HashSet<&'t str> = parameters.iter().map(|p| p.name.inner).collect();
	walker.walk_expr(&body, &mut bound);
	if walker.unsupported {
		record_bail(format!("collect: unsupported AST ({}) in {name}", walker.unsupported_reason));
		return None;
	}
	Some((
		FnInfo {
			params: param_tys,
			ret,
			body,
			globals: HashMap::new(),
			spline_globals: HashMap::new(),
			list_globals: HashMap::new(),
			packed_lists: Vec::new(),
			field_callee_keys: HashMap::new(),
		},
		walker,
	))
}

fn value_to_jtype_with_lists<'t>(
	value: &Value<'t>,
	packed_lists: &mut Vec<(usize, Vec<u64>)>,
) -> Option<(JType<'t>, Vec<SVal>)> {
	match value {
		Value::List(items) => {
			let first = items.first()?;
			let (elem_ty, first_flat) = JType::from_value(first)?;
			let mut packed: Vec<u64> = Vec::with_capacity(items.len() * first_flat.len());
			for sv in first_flat {
				packed.push(sv.pack());
			}
			for item in &items[1..] {
				let (item_ty, item_flat) = JType::from_value(item)?;
				if item_ty != elem_ty {
					return None;
				}
				for sv in item_flat {
					packed.push(sv.pack());
				}
			}
			let list_id = packed_lists.len();
			packed_lists.push((items.len(), packed));
			Some((
				JType::List(Box::new(elem_ty)),
				vec![SVal::I(list_id as i64), SVal::I(items.len() as i64)],
			))
		},
		Value::Record(fields) => {
			let mut flat = Vec::new();
			let mut field_tys = Vec::with_capacity(fields.len());
			for (name, field_value) in fields.iter() {
				let (field_ty, mut field_flat) = value_to_jtype_with_lists(field_value, packed_lists)?;
				field_tys.push((*name, field_ty));
				flat.append(&mut field_flat);
			}
			Some((JType::Record(field_tys), flat))
		},
		_ => JType::from_value(value),
	}
}

fn resolve_globals<'t>(
	info: &mut FnInfo<'t>,
	walker: &Walker<'t>,
	captured: &Environment<'t>,
) -> Option<()> {
	for free_name in &walker.free {
		if walker.callees.contains(free_name) {
			continue;
		}
		let value = captured.get(free_name)?;
		if let Value::CubicPath(spline) = &value.inner {
			info.spline_globals.insert(free_name, spline.clone());
			continue;
		}
		if let Value::List(items) = &value.inner {
			let Some(first) = items.first() else {
				return None;
			};
			let Some((elem_ty, mut first_flat)) = JType::from_value(first) else {
				return None;
			};
			let mut packed: Vec<u64> = Vec::with_capacity(items.len() * first_flat.len());
			for sv in first_flat.drain(..) {
				packed.push(sv.pack());
			}
			for item in &items[1..] {
				let (item_ty, item_flat) = JType::from_value(item)?;
				if item_ty != elem_ty {
					return None;
				}
				for sv in item_flat {
					packed.push(sv.pack());
				}
			}
			info.list_globals.insert(free_name, (elem_ty, items.len(), packed));
			continue;
		}
		if let Some((jty, flat)) = value_to_jtype_with_lists(&value.inner, &mut info.packed_lists) {
			info.globals.insert(free_name, (jty, flat));
			continue;
		}
		// Allow captured records that mix JIT-compatible fields with function fields
		// (e.g. `Station { v, profile, color }`) when only data fields are read and
		// function fields are called via `field_callees`.
		if let Value::Record(fields) = &value.inner {
			let mut flat = Vec::new();
			let mut field_tys = Vec::with_capacity(fields.len());
			for (field_name, field_value) in fields.iter() {
				if let Some((field_ty, mut field_flat)) = value_to_jtype_with_lists(field_value, &mut info.packed_lists) {
					field_tys.push((*field_name, field_ty));
					flat.append(&mut field_flat);
				} else if !matches!(field_value, Value::Function { .. }) {
					return None;
				}
			}
			if !field_tys.is_empty() {
				info.globals.insert(free_name, (JType::Record(field_tys), flat));
				continue;
			}
		}
		return None;
	}
	Some(())
}

pub(crate) fn collect_fn<'t>(
	name: &str,
	from_env: &Environment<'t>,
	stack: &mut Vec<String>,
	infos: &mut HashMap<String, FnInfo<'t>>,
) -> Option<()> {
	if infos.contains_key(name) {
		return Some(());
	}
	if stack.iter().any(|n| n == name) {
		return None;
	}
	let callee = from_env.get(name)?;
	let (parameters, return_type, body, captured) = match &callee.inner {
		Value::Function { parameters, return_type, body, captured_env, .. } => {
			(parameters.clone(), (**return_type).clone(), body.clone(), captured_env.clone())
		},
		_ => return None,
	};
	stack.push(name.to_string());
	let result = collect_fn_inner(name, &parameters, &return_type, body, &captured, stack, infos);
	stack.pop();
	result
}

pub(crate) fn collect_fn_inner<'t>(
	name: &str,
	parameters: &[Parameter<'t>],
	return_type: &Spanned<crate::ast::Type<'t>>,
	body: Rc<Spanned<Expr<'t>>>,
	captured: &Environment<'t>,
	stack: &mut Vec<String>,
	infos: &mut HashMap<String, FnInfo<'t>>,
) -> Option<()> {
	let (mut info, walker) = match make_fn_info(name, parameters, return_type, body, captured) {
		Some(v) => v,
		None => {
			if LAST_BAIL_REASON.with(|c| c.borrow().is_none()) {
				record_bail(format!("make_fn_info failed for `{name}` (unsupported parameter/return type or AST)"));
			}
			return None;
		},
	};
	let callees: Vec<&'t str> = walker.callees.iter().copied().collect();
	for callee_name in callees {
		if SCALAR_BUILTINS.contains(&callee_name)
			|| matches!(
				callee_name,
				"worley"
					| "noise"
					| "rand"
					| "sdf_tube"
					| "sdf_bounded"
					| "sdf_bounded_box"
					| "len"
					| "eval_frame"
					| "eval_tangent_frame"
			)
		{
			continue;
		}
		if collect_fn(callee_name, captured, stack, infos).is_none() {
			if LAST_BAIL_REASON.with(|c| c.borrow().is_none()) {
				record_bail(format!("dependency `{callee_name}` called from `{name}` failed to compile"));
			}
			return None;
		}
	}
	let field_callees: Vec<(&'t str, &'t str)> = walker.field_callees.iter().copied().collect();
	for (base_name, field_name) in field_callees {
		let key = format!("{name}#{base_name}.{field_name}");
		info.field_callee_keys.insert((base_name, field_name), key.clone());
		if infos.contains_key(&key) {
			continue;
		}
		if stack.iter().any(|n| n == &key) {
			return None;
		}
		let Some(base_val) = captured.get(base_name) else {
			record_bail(format!("field callee base `{base_name}` not found in captured env for `{name}`"));
			return None;
		};
		let Value::Record(fields) = &base_val.inner else {
			record_bail(format!("field callee base `{base_name}` is not a record in `{name}`"));
			return None;
		};
		let Some((_, field_val)) = fields.iter().find(|(k, _)| *k == field_name) else {
			record_bail(format!("field callee `{key}` not found on record `{base_name}` in `{name}`"));
			return None;
		};
		let (parameters, return_type, body, fn_captured) = match field_val {
			Value::Function { parameters, return_type, body, captured_env, .. } => {
				(parameters.clone(), (**return_type).clone(), body.clone(), captured_env.clone())
			},
			_ => {
				record_bail(format!("field callee `{key}` is not a function in `{name}`"));
				return None;
			},
		};
		stack.push(key.clone());
		let result = collect_fn_inner(&key, &parameters, &return_type, body, &fn_captured, stack, infos);
		stack.pop();
		if result.is_none() {
			if LAST_BAIL_REASON.with(|c| c.borrow().is_none()) {
				record_bail(format!("dependency `{key}` called from `{name}` failed to compile"));
			}
			return None;
		}
	}
	if resolve_globals(&mut info, &walker, captured).is_none() {
		record_bail(format!("resolve_globals failed for `{name}`, free={:?}", walker.free));
		return None;
	}
	infos.insert(name.to_string(), info);
	Some(())
}


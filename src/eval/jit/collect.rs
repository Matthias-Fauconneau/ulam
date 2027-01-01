use super::*;

// ---------------------------------------------------------------------------
// Function info / dependency collection

#[derive(Clone)]
pub(crate) struct FnInfo<'t> {
	pub(crate) params: Vec<(&'t str, JType<'t>)>,
	pub(crate) defaults: Vec<Option<Spanned<Expr<'t>>>>,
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
	/// Compiled function value for each captured function/closure global.
	pub(crate) fn_globals: HashMap<&'t str, String>,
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
	fn_bound: HashSet<&'t str>,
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
							if !self.fn_bound.contains(name) {
								self.unsupported = true;
								self.unsupported_reason = "callee bound locally";
							}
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

pub(crate) fn check_closure_undefined_vars<'t>(
	callee: &Value<'t>,
) -> Result<(), crate::eval::error::TypeError<'t>> {
	fn check_expr<'t>(
		expr: &Spanned<Expr<'t>>,
		bound: &mut HashSet<&'t str>,
		captured: &Environment<'t>,
		visited: &mut HashSet<usize>,
	) -> Result<(), crate::eval::error::TypeError<'t>> {
		match &expr.inner {
			Expr::Ident(name) => {
				if !bound.contains(name) && captured.get(name).is_none() {
					return Err(crate::eval::error::TypeError::UndefinedVariable {
						name,
						span: expr.span,
						similar: None,
						available: Vec::new(),
					});
				}
			},
			Expr::Call { callee, args } => {
				if let Expr::Ident(name) = &callee.inner {
					if !bound.contains(name) {
						match captured.get(name) {
							None => {
								return Err(crate::eval::error::TypeError::UndefinedVariable {
									name,
									span: callee.span,
									similar: None,
									available: Vec::new(),
								});
							},
							Some(val) => {
								if let Value::Function {
									parameters,
									body,
									captured_env,
									..
								} = &val.inner
								{
									let key = Rc::as_ptr(body) as usize;
									if visited.insert(key) {
										let mut fn_bound: HashSet<&'t str> =
											parameters.iter().map(|p| p.name.inner).collect();
										check_expr(body, &mut fn_bound, captured_env, visited)?;
									}
								}
							},
						}
					}
				} else {
					check_expr(callee, bound, captured, visited)?;
				}
				for arg in args {
					check_expr(&arg.expr, bound, captured, visited)?;
				}
			},
			Expr::Block(block) => check_block(block, bound, captured, visited)?,
			Expr::If { cond, then_branch, else_branch } => {
				check_expr(cond, bound, captured, visited)?;
				check_block(&then_branch.inner, bound, captured, visited)?;
				check_block(&else_branch.inner, bound, captured, visited)?;
			},
			Expr::Closure { parameters, body, .. } => {
				let mut inner = bound.clone();
				for p in parameters {
					inner.insert(p.name.inner);
				}
				check_expr(body, &mut inner, captured, visited)?;
			},
			Expr::List(elements) => {
				for element in elements {
					check_expr(element, bound, captured, visited)?;
				}
			},
			Expr::Record(fields) => {
				for (_, field_expr) in fields {
					check_expr(field_expr, bound, captured, visited)?;
				}
			},
			Expr::Unary { operand, .. } => check_expr(operand, bound, captured, visited)?,
			Expr::Binary { lhs, rhs, .. } => {
				check_expr(lhs, bound, captured, visited)?;
				check_expr(rhs, bound, captured, visited)?;
			},
			Expr::FieldAccess { base, .. } => check_expr(base, bound, captured, visited)?,
			Expr::Index { base, index } => {
				check_expr(base, bound, captured, visited)?;
				check_expr(index, bound, captured, visited)?;
			},
			Expr::Bool(_) | Expr::Integer(_) | Expr::Float(_) | Expr::String(_) => {},
		}
		Ok(())
	}

	fn check_block<'t>(
		block: &Block<'t>,
		bound: &mut HashSet<&'t str>,
		captured: &Environment<'t>,
		visited: &mut HashSet<usize>,
	) -> Result<(), crate::eval::error::TypeError<'t>> {
		let mut inner = bound.clone();
		for stmt in &block.statements {
			match stmt {
				Statement::Binding { name, expr } => {
					check_expr(expr, &mut inner, captured, visited)?;
					inner.insert(*name);
				},
				Statement::Expr(e) => {
					check_expr(e, &mut inner, captured, visited)?;
				},
			}
		}
		check_expr(&block.tail_expression, &mut inner, captured, visited)
	}

	let Value::Function {
		parameters,
		body,
		captured_env,
		..
	} = callee
	else {
		return Ok(());
	};
	let mut bound: HashSet<&'t str> = parameters.iter().map(|p| p.name.inner).collect();
	let mut visited = HashSet::new();
	visited.insert(Rc::as_ptr(body) as usize);
	check_expr(body, &mut bound, captured_env, &mut visited)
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
	let mut fn_bound = HashSet::new();
	for param in parameters {
		match jtype_of_type(&registry, &param.ty) {
			Some(jty) => {
				if matches!(jty, JType::Function { .. }) {
					fn_bound.insert(param.name.inner);
				}
				param_tys.push((param.name.inner, jty));
			},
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
	let defaults: Vec<Option<Spanned<Expr<'t>>>> = parameters.iter().map(|p| p.default.clone()).collect();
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
		fn_bound,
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
			defaults,
			ret,
			body,
			globals: HashMap::new(),
			spline_globals: HashMap::new(),
			list_globals: HashMap::new(),
			packed_lists: Vec::new(),
			field_callee_keys: HashMap::new(),
			fn_globals: HashMap::new(),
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
	owner: &str,
	info: &mut FnInfo<'t>,
	walker: &Walker<'t>,
	captured: &Environment<'t>,
) -> Option<()> {
	for free_name in &walker.free {
		if walker.callees.contains(free_name) {
			// Calls resolve through the dependency table; only captured
			// function values need a first-class function global.
			if let Some(value) = captured.get(free_name) {
				if matches!(&value.inner, Value::Function { .. }) {
					info.fn_globals
						.insert(free_name, format!("{owner}#fnval#{free_name}"));
				}
			}
			continue;
		}
		let value = captured.get(free_name)?;
		if matches!(&value.inner, Value::Function { .. }) {
			info.fn_globals
				.insert(free_name, format!("{owner}#fnval#{free_name}"));
			continue;
		}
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

fn type_permutable(from: &JType, to: &JType) -> bool {
	match (from, to) {
		(JType::Record(from_fields), JType::Record(to_fields)) => {
			from_fields.len() >= to_fields.len()
				&& to_fields.iter().all(|(to_name, to_ty)| {
					from_fields
						.iter()
						.find(|(from_name, _)| from_name == to_name)
						.is_some_and(|(_, from_ty)| type_permutable(from_ty, to_ty))
				})
		},
		_ => from == to,
	}
}

fn fn_jtype_from_info<'t>(dep: &FnInfo<'t>) -> JType<'t> {
	JType::Function {
		params: dep.params.iter().map(|(_, ty)| ty.clone()).collect(),
		ret: Box::new(dep.ret.clone()),
	}
}

fn infer_expr_type<'t>(
	expr: &Spanned<Expr<'t>>,
	scopes: &mut Vec<HashMap<&'t str, JType<'t>>>,
	info: &FnInfo<'t>,
	infos: &HashMap<String, FnInfo<'t>>,
) -> Option<JType<'t>> {
	match &expr.inner {
		Expr::Bool(_) => Some(JType::Bool),
		Expr::Integer(_) => Some(JType::Int),
		Expr::Float(_) => Some(JType::Float),
		Expr::String(_) => Some(JType::String),
		Expr::Ident(name) => {
			for scope in scopes.iter().rev() {
				if let Some(ty) = scope.get(name) {
					return Some(ty.clone());
				}
			}
			if let Some(key) = info.fn_globals.get(*name) {
				return infos.get(key).map(fn_jtype_from_info);
			}
			if info.spline_globals.contains_key(name) {
				return Some(JType::CubicPath);
			}
			if let Some((elem_ty, _, _)) = info.list_globals.get(name) {
				return Some(JType::List(Box::new(elem_ty.clone())));
			}
			info.globals.get(name).map(|(ty, _)| ty.clone())
		},
		Expr::Block(block) => infer_block_type(block, scopes, info, infos),
		Expr::If { cond, then_branch, else_branch } => {
			if infer_expr_type(cond, scopes, info, infos)? != JType::Bool {
				return None;
			}
			scopes.push(HashMap::new());
			let then_ty = infer_block_type(&then_branch.inner, scopes, info, infos);
			scopes.pop();
			let then_ty = then_ty?;
			scopes.push(HashMap::new());
			let else_ty = infer_block_type(&else_branch.inner, scopes, info, infos);
			scopes.pop();
			let else_ty = else_ty?;
			if type_permutable(&else_ty, &then_ty) {
				Some(then_ty)
			} else {
				None
			}
		},
		Expr::Unary { op, operand } => {
			let ty = infer_expr_type(operand, scopes, info, infos)?;
			match op {
				UnaryOp::Neg => match ty {
					JType::Int => Some(JType::Int),
					JType::Float => Some(JType::Float),
					_ => None,
				},
				UnaryOp::Not => (ty == JType::Bool).then_some(JType::Bool),
			}
		},
		Expr::Binary { op, lhs, rhs } => {
			if *op == BinaryOp::PipeMap {
				if let Some((start_expr, stop_expr, param_name, body_expr)) =
					match_range_pipe_map_unbounded(lhs, rhs)
				{
					let range_shadowed = scopes.iter().any(|scope| scope.contains_key("range"));
					if !range_shadowed {
						if infer_expr_type(start_expr, scopes, info, infos)? != JType::Int
							|| infer_expr_type(stop_expr, scopes, info, infos)? != JType::Int
						{
							return None;
						}
						scopes.push(HashMap::new());
						scopes.last_mut()?.insert(param_name, JType::Int);
						let body_ty = infer_expr_type(body_expr, scopes, info, infos);
						scopes.pop();
						let body_ty = body_ty?;
						return Some(JType::List(Box::new(sort_jtype_records(&body_ty))));
					}
				}
				return None;
			}
			let left_ty = infer_expr_type(lhs, scopes, info, infos)?;
			let right_ty = infer_expr_type(rhs, scopes, info, infos)?;
			match op {
				BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul => {
					if left_ty == JType::Int && right_ty == JType::Int {
						Some(JType::Int)
					} else if matches!(left_ty, JType::Float | JType::Int)
						&& matches!(right_ty, JType::Float | JType::Int)
					{
						Some(JType::Float)
					} else {
						None
					}
				},
				BinaryOp::Div => {
					(matches!(left_ty, JType::Float | JType::Int)
						&& matches!(right_ty, JType::Float | JType::Int))
					.then_some(JType::Float)
				},
				BinaryOp::Mod => (left_ty == JType::Int && right_ty == JType::Int).then_some(JType::Int),
				BinaryOp::Eq | BinaryOp::NotEq => {
					let comparable = matches!(
						(&left_ty, &right_ty),
						(JType::Int, JType::Int)
							| (JType::String, JType::String)
							| (JType::Bool, JType::Bool)
							| (JType::Float | JType::Int, JType::Float | JType::Int)
					);
					comparable.then_some(JType::Bool)
				},
				BinaryOp::Lt | BinaryOp::Lte | BinaryOp::Gt | BinaryOp::Gte => {
					let numeric_l = matches!(left_ty, JType::Float | JType::Int);
					let numeric_r = matches!(right_ty, JType::Float | JType::Int);
					(numeric_l && numeric_r).then_some(JType::Bool)
				},
				BinaryOp::And | BinaryOp::Or => {
					(left_ty == JType::Bool && right_ty == JType::Bool).then_some(JType::Bool)
				},
				BinaryOp::Pipe | BinaryOp::PipeMap => None,
			}
		},
		Expr::Call { callee, .. } => {
			if let Expr::Ident(name) = &callee.inner {
				for scope in scopes.iter().rev() {
					if let Some(ty) = scope.get(*name) {
						return match ty {
							JType::Function { ret, .. } => Some((**ret).clone()),
							_ => None,
						};
					}
				}
				if let Some(key) = info.fn_globals.get(*name) {
					return infos.get(key).map(|dep| dep.ret.clone());
				}
			}
			if let Expr::FieldAccess { base, field } = &callee.inner {
				if let Expr::Ident(base_name) = &base.inner {
					let dep_name = info
						.field_callee_keys
						.get(&(*base_name, field.inner))
						.cloned()
						.unwrap_or_else(|| format!("{base_name}.{}", field.inner));
					return infos.get(&dep_name).map(|dep| dep.ret.clone());
				}
				return None;
			}
			let Expr::Ident(callee_name) = &callee.inner else {
				return None;
			};
			if let Some(dep) = infos.get(*callee_name) {
				return Some(dep.ret.clone());
			}
			match *callee_name {
				"int" | "len" => Some(JType::Int),
				"worley" => Some(JType::Record(vec![
					("d1", JType::Float),
					("d2", JType::Float),
					("edge", JType::Float),
					("hash", JType::Float),
					("id", JType::Int),
					("dx", JType::Float),
					("dy", JType::Float),
					("dz", JType::Float),
				])),
				"eval_frame" | "eval_tangent_frame" => {
					let vec3_ty = || {
						JType::Record(vec![("x", JType::Float), ("y", JType::Float), ("z", JType::Float)])
					};
					Some(JType::Record(vec![
						("position", vec3_ty()),
						("right", vec3_ty()),
						("up", vec3_ty()),
						("forward", vec3_ty()),
						("scale", vec3_ty()),
					]))
				},
				name if SCALAR_BUILTINS.contains(&name) || matches!(name, "noise" | "rand" | "sdf_tube" | "sdf_bounded" | "sdf_bounded_box") => {
					Some(JType::Float)
				},
				_ => None,
			}
		},
		Expr::FieldAccess { base, field } => {
			let JType::Record(fields) = infer_expr_type(base, scopes, info, infos)? else {
				return None;
			};
			fields.into_iter().find(|(name, _)| *name == field.inner).map(|(_, ty)| ty)
		},
		Expr::Index { base, index } => {
			let JType::List(elem_ty) = infer_expr_type(base, scopes, info, infos)? else {
				return None;
			};
			if infer_expr_type(index, scopes, info, infos)? != JType::Int {
				return None;
			}
			Some(*elem_ty)
		},
		Expr::List(elements) => {
			let first_ty = infer_expr_type(elements.first()?, scopes, info, infos)?;
			let elem_ty = sort_jtype_records(&first_ty);
			for element in &elements[1..] {
				let ty = infer_expr_type(element, scopes, info, infos)?;
				if !types_equal_modulo_order(&ty, &elem_ty) {
					return None;
				}
			}
			Some(JType::List(Box::new(elem_ty)))
		},
		Expr::Record(fields) => {
			let mut out = Vec::with_capacity(fields.len());
			for (name, field_expr) in fields {
				out.push((*name, infer_expr_type(field_expr, scopes, info, infos)?));
			}
			Some(JType::Record(out))
		},
		Expr::Closure { .. } => None,
	}
}

fn infer_block_type<'t>(
	block: &Block<'t>,
	scopes: &mut Vec<HashMap<&'t str, JType<'t>>>,
	info: &FnInfo<'t>,
	infos: &HashMap<String, FnInfo<'t>>,
) -> Option<JType<'t>> {
	scopes.push(HashMap::new());
	let result = (|| {
		for stmt in &block.statements {
			if let Statement::Binding { name, expr } = stmt {
				let ty = infer_expr_type(expr, scopes, info, infos)?;
				scopes.last_mut()?.insert(*name, ty);
			}
		}
		infer_expr_type(&block.tail_expression, scopes, info, infos)
	})();
	scopes.pop();
	result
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
		if trace_jit_enabled() {
			eprintln!("[jit-bail] recursive dependency `{name}` (stack: {stack:?})");
		}
		return None;
	}
	let Some(callee) = from_env.get(name) else {
		if trace_jit_enabled() {
			eprintln!("[jit-bail] function `{name}` not found in captured environment");
		}
		return None;
	};
	collect_fn_value(name, &callee.inner, stack, infos)
}

fn collect_fn_value<'t>(
	name: &str,
	value: &Value<'t>,
	stack: &mut Vec<String>,
	infos: &mut HashMap<String, FnInfo<'t>>,
) -> Option<()> {
	if infos.contains_key(name) {
		return Some(());
	}
	let (parameters, return_type, body, captured) = match value {
		Value::Function { parameters, return_type, body, captured_env, .. } => {
			(parameters.clone(), (**return_type).clone(), body.clone(), captured_env.clone())
		},
		_ => {
			if trace_jit_enabled() {
				eprintln!("[jit-bail] `{name}` is not a function in captured environment");
			}
			return None;
		},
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
	// Reserve a placeholder before collecting dependencies so recursive calls
	// resolve to this function's declared signature.
	infos.insert(name.to_string(), info.clone());
	let result = (|| -> Option<()> {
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
		if resolve_globals(name, &mut info, &walker, captured).is_none() {
			record_bail(format!("resolve_globals failed for `{name}`, free={:?}", walker.free));
			return None;
		}
		let fn_globals: Vec<(String, String)> = info
			.fn_globals
			.iter()
			.map(|(free_name, key)| ((*free_name).to_string(), key.clone()))
			.collect();
		for (free_name, key) in fn_globals {
			let Some(value) = captured.get(&free_name) else {
				record_bail(format!("function global `{free_name}` not found in captured env for `{name}`"));
				return None;
			};
			if collect_fn_value(&key, &value.inner, stack, infos).is_none() {
				record_bail(format!("function global `{free_name}` used by `{name}` failed to compile"));
				return None;
			}
		}
		// A function whose body evaluates to a record with extra fields returns
		// that full record at runtime (Ulam record width subtyping). Promote the
		// declared return type to the inferred wider record so calls inside
		// wrappers and hot callbacks (e.g. gridmesh -> bandmesh) preserve all
		// attributes instead of dropping fields not mentioned in the annotation.
		let mut scopes = vec![info
			.params
			.iter()
			.map(|(param_name, param_ty)| (*param_name, param_ty.clone()))
			.collect::<HashMap<_, _>>()];
		if let Some(inferred) = infer_expr_type(&info.body, &mut scopes, &info, infos) {
			if is_record_superset(&inferred, &info.ret) {
				info.ret = inferred;
			}
		}
		infos.insert(name.to_string(), info);
		Some(())
	})();
	if result.is_none() {
		infos.remove(name);
	}
	result
}

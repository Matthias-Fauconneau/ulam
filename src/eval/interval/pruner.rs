use super::*;

#[derive(Clone, Debug)]
pub(super) enum AVal<'t> {
	Float(Aff),
	Int(i64, i64),
	Bool(bool, bool), // (can_false, can_true)
	Record(Vec<(&'t str, AVal<'t>)>),
}

impl<'t> AVal<'t> {
	pub(super) fn to_float_aff(&self) -> Option<Aff> {
		match self {
			AVal::Float(a) => Some(*a),
			AVal::Int(lo, hi) => Some(Aff::from_interval(*lo as f32, *hi as f32)),
			_ => None,
		}
	}

	fn union(&self, other: &Self) -> Option<Self> {
		match (self, other) {
			(AVal::Float(a), AVal::Float(b)) => Some(AVal::Float(a.union(*b))),
			(AVal::Int(a0, a1), AVal::Int(b0, b1)) => Some(AVal::Int((*a0).min(*b0), (*a1).max(*b1))),
			(AVal::Bool(af, at), AVal::Bool(bf, bt)) => Some(AVal::Bool(*af || *bf, *at || *bt)),
			(AVal::Record(fa), AVal::Record(fb)) if fa.len() == fb.len() => {
				let mut out = Vec::with_capacity(fa.len());
				for (na, va) in fa {
					let (_, vb) = fb.iter().find(|(nb, _)| nb == na)?;
					out.push((*na, va.union(vb)?));
				}
				Some(AVal::Record(out))
			},
			_ => None,
		}
	}
}

fn sval_to_expr<'t>(ty: &JType<'t>, flat: &[SVal], offset: &mut usize) -> Option<(AVal<'t>, Expr<'t>)> {
	match ty {
		JType::Float => {
			let SVal::F(v) = flat.get(*offset)? else { return None };
			*offset += 1;
			Some((AVal::Float(Aff::constant(*v)), Expr::Float(*v)))
		},
		JType::Int => {
			let SVal::I(v) = flat.get(*offset)? else { return None };
			*offset += 1;
			Some((AVal::Int(*v, *v), Expr::Integer(*v)))
		},
		JType::Bool => {
			let SVal::B(v) = flat.get(*offset)? else { return None };
			*offset += 1;
			Some((AVal::Bool(!*v, *v), Expr::Bool(*v)))
		},
		JType::String | JType::CubicPath | JType::Function { .. } => None,
		JType::Record(fields) => {
			let mut afields = Vec::with_capacity(fields.len());
			let mut efields = Vec::with_capacity(fields.len());
			for (name, fty) in fields {
				let (av, ex) = sval_to_expr(fty, flat, offset)?;
				afields.push((*name, av));
				efields.push((*name, Spanned::new(ex, Default::default())));
			}
			Some((AVal::Record(afields), Expr::Record(efields)))
		},
		JType::List(_) => None,
	}
}

fn block_has_bindings(block: &Block<'_>) -> bool {
	block.statements.iter().any(|stmt| match stmt {
		Statement::Binding { .. } => true,
		Statement::Expr(expr) => expr_has_bindings(expr),
	}) || expr_has_bindings(&block.tail_expression)
}

fn expr_has_bindings(expr: &Spanned<Expr<'_>>) -> bool {
	match &expr.inner {
		Expr::Bool(_) | Expr::Integer(_) | Expr::Float(_) | Expr::String(_) | Expr::Ident(_) | Expr::Closure { .. } => false,
		Expr::List(items) => items.iter().any(expr_has_bindings),
		Expr::Record(fields) => fields.iter().any(|(_, val)| expr_has_bindings(val)),
		Expr::Unary { operand, .. } => expr_has_bindings(operand),
		Expr::Binary { lhs, rhs, .. } => expr_has_bindings(lhs) || expr_has_bindings(rhs),
		Expr::FieldAccess { base, .. } => expr_has_bindings(base),
		Expr::Index { base, index } => expr_has_bindings(base) || expr_has_bindings(index),
		Expr::Call { callee, args } => expr_has_bindings(callee) || args.iter().any(|arg| expr_has_bindings(&arg.expr)),
		Expr::If { cond, then_branch, else_branch } => {
			expr_has_bindings(cond) || block_has_bindings(&then_branch.inner) || block_has_bindings(&else_branch.inner)
		},
		Expr::Block(block) => block_has_bindings(block),
	}
}

fn collect_free_idents<'t>(expr: &Spanned<Expr<'t>>, bound: &mut HashSet<&'t str>, out: &mut HashSet<&'t str>) {
	match &expr.inner {
		Expr::Bool(_) | Expr::Integer(_) | Expr::Float(_) | Expr::String(_) => {},
		Expr::Ident(name) => {
			if !bound.contains(name) {
				out.insert(name);
			}
		},
		Expr::List(items) => {
			for item in items {
				collect_free_idents(item, bound, out);
			}
		},
		Expr::Record(fields) => {
			for (_, val) in fields {
				collect_free_idents(val, bound, out);
			}
		},
		Expr::Unary { operand, .. } => collect_free_idents(operand, bound, out),
		Expr::Binary { lhs, rhs, .. } => {
			collect_free_idents(lhs, bound, out);
			collect_free_idents(rhs, bound, out);
		},
		Expr::FieldAccess { base, .. } => collect_free_idents(base, bound, out),
		Expr::Index { base, index } => {
			collect_free_idents(base, bound, out);
			collect_free_idents(index, bound, out);
		},
		Expr::Call { callee, args } => {
			collect_free_idents(callee, bound, out);
			for arg in args {
				collect_free_idents(&arg.expr, bound, out);
			}
		},
		Expr::If { cond, then_branch, else_branch } => {
			collect_free_idents(cond, bound, out);
			collect_free_idents_block(then_branch, bound, out);
			collect_free_idents_block(else_branch, bound, out);
		},
		Expr::Block(block) => collect_free_idents_block(block, bound, out),
		Expr::Closure { parameters, body, .. } => {
			let mut inner = bound.clone();
			for p in parameters {
				inner.insert(p.name.inner);
			}
			collect_free_idents(body, &mut inner, out);
		},
	}
}

fn collect_free_idents_block<'t>(block: &Block<'t>, bound: &mut HashSet<&'t str>, out: &mut HashSet<&'t str>) {
	let mut local = bound.clone();
	for stmt in &block.statements {
		match stmt {
			Statement::Binding { name, expr } => {
				collect_free_idents(expr, &mut local, out);
				local.insert(name);
			},
			Statement::Expr(expr) => collect_free_idents(expr, &mut local, out),
		}
	}
	collect_free_idents(&block.tail_expression, &mut local, out);
}

pub(super) struct Pruner<'a, 't> {
	pub(super) infos: &'a HashMap<String, FnInfo<'t>>,
	pub(super) spline_globals: &'a mut HashMap<&'t str, Rc<CubicPath>>,
	pub(super) inline_depth: usize,
}

impl<'a, 't> Pruner<'a, 't> {
	pub(super) fn prune_expr(
		&mut self,
		expr: &Spanned<Expr<'t>>,
		env: &mut [HashMap<&'t str, AVal<'t>>],
		info: &FnInfo<'t>,
	) -> (AVal<'t>, Spanned<Expr<'t>>) {
		let span = expr.span;
		match &expr.inner {
			Expr::Bool(b) => (AVal::Bool(!*b, *b), expr.clone()),
			Expr::Integer(i) => (AVal::Int(*i, *i), expr.clone()),
			Expr::Float(f) => (AVal::Float(Aff::constant(*f)), expr.clone()),
			Expr::Ident(name) => {
				for frame in env.iter().rev() {
					if let Some(v) = frame.get(name) {
						let folded = match v {
							AVal::Float(a) if a.is_const() => Some(Spanned::new(Expr::Float(a.c), span)),
							AVal::Int(lo, hi) if lo == hi => Some(Spanned::new(Expr::Integer(*lo), span)),
							AVal::Bool(cf, ct) if *cf != *ct => Some(Spanned::new(Expr::Bool(*ct), span)),
							_ => None,
						};
						return (v.clone(), folded.unwrap_or_else(|| expr.clone()));
					}
				}
				if let Some((gty, gflat)) = info.globals.get(name) {
					let mut off = 0;
					if let Some((av, ex)) = sval_to_expr(gty, gflat, &mut off) {
						return (av, Spanned::new(ex, span));
					}
				}
				(AVal::Float(Aff::UNBOUNDED), expr.clone())
			},
			Expr::Record(fields) => {
				let mut afields = Vec::with_capacity(fields.len());
				let mut efields = Vec::with_capacity(fields.len());
				for (fname, fexpr) in fields {
					let (av, ex) = self.prune_expr(fexpr, env, info);
					afields.push((*fname, av));
					efields.push((*fname, ex));
				}
				(AVal::Record(afields), Spanned::new(Expr::Record(efields), span))
			},
			Expr::FieldAccess { base, field } => {
				let (av, ex) = self.prune_expr(base, env, info);
				if let AVal::Record(fields) = &av {
					if let Some((_, fv)) = fields.iter().find(|(n, _)| *n == field.inner) {
						if let Expr::Record(efields) = &ex.inner {
							if let Some((_, fex)) = efields.iter().find(|(n, _)| *n == field.inner) {
								return (fv.clone(), fex.clone());
							}
						}
						return (fv.clone(), Spanned::new(Expr::FieldAccess { base: Box::new(ex), field: *field }, span));
					}
				}
				(AVal::Float(Aff::UNBOUNDED), Spanned::new(Expr::FieldAccess { base: Box::new(ex), field: *field }, span))
			},
			Expr::Unary { op, operand } => {
				let (av, ex) = self.prune_expr(operand, env, info);
				match op {
					UnaryOp::Neg => match av {
						AVal::Float(a) => {
							let res = a.neg();
							let out_ex = if res.is_const() {
								Spanned::new(Expr::Float(res.c), span)
							} else {
								Spanned::new(Expr::Unary { op: *op, operand: Box::new(ex) }, span)
							};
							(AVal::Float(res), out_ex)
						},
						AVal::Int(lo, hi) => {
							let (nlo, nhi) = (-hi, -lo);
							let out_ex = if nlo == nhi {
								Spanned::new(Expr::Integer(nlo), span)
							} else {
								Spanned::new(Expr::Unary { op: *op, operand: Box::new(ex) }, span)
							};
							(AVal::Int(nlo, nhi), out_ex)
						},
						_ => (AVal::Float(Aff::UNBOUNDED), Spanned::new(Expr::Unary { op: *op, operand: Box::new(ex) }, span)),
					},
					UnaryOp::Not => {
						if let AVal::Bool(cf, ct) = av {
							let res = AVal::Bool(ct, cf);
							let out_ex = if cf != ct {
								Spanned::new(Expr::Bool(cf), span)
							} else {
								Spanned::new(Expr::Unary { op: *op, operand: Box::new(ex) }, span)
							};
							(res, out_ex)
						} else {
							(AVal::Bool(true, true), Spanned::new(Expr::Unary { op: *op, operand: Box::new(ex) }, span))
						}
					},
				}
			},
			Expr::Binary { op, lhs, rhs } => self.prune_binary(*op, lhs, rhs, span, env, info),
			Expr::If { cond, then_branch, else_branch } => {
				self.prune_if(cond, then_branch, else_branch, span, env, info)
			},
			Expr::Block(block) => {
				let (av, pb) = self.prune_block(block, env, info);
				if pb.statements.is_empty() {
					(av, *pb.tail_expression)
				} else {
					(av, Spanned::new(Expr::Block(pb), span))
				}
			},
			Expr::Call { callee, args } => self.prune_call(callee, args, span, env, info),
			_ => (AVal::Float(Aff::UNBOUNDED), expr.clone()),
		}
	}

	fn prune_binary(
		&mut self,
		op: BinaryOp,
		lhs: &Spanned<Expr<'t>>,
		rhs: &Spanned<Expr<'t>>,
		span: crate::ast::span::Span,
		env: &mut [HashMap<&'t str, AVal<'t>>],
		info: &FnInfo<'t>,
	) -> (AVal<'t>, Spanned<Expr<'t>>) {
		let (la, lex) = self.prune_expr(lhs, env, info);
		let (ra, rex) = self.prune_expr(rhs, env, info);

		// Algebraic identities that drop dead subexpressions (e.g. `lerp(b, a, 1.0)`).
		match op {
			BinaryOp::Mul => {
				if matches!(&lex.inner, Expr::Float(v) if *v == 0.0)
					|| matches!(&rex.inner, Expr::Float(v) if *v == 0.0)
				{
					return (AVal::Float(Aff::constant(0.0)), Spanned::new(Expr::Float(0.0), span));
				}
				if matches!(&lex.inner, Expr::Float(v) if *v == 1.0) {
					return (ra, rex);
				}
				if matches!(&rex.inner, Expr::Float(v) if *v == 1.0) {
					return (la, lex);
				}
			},
			BinaryOp::Add => {
				if matches!(&lex.inner, Expr::Float(v) if *v == 0.0) {
					return (ra, rex);
				}
				if matches!(&rex.inner, Expr::Float(v) if *v == 0.0) {
					return (la, lex);
				}
				// `x + (y - x) == y` (collapses `lerp(b, a, 1.0)` so `b` becomes dead).
				if let (Expr::Ident(lx), Expr::Binary { op: BinaryOp::Sub, lhs: sub_l, rhs: sub_r }) =
					(&lex.inner, &rex.inner)
				{
					if matches!(&sub_r.inner, Expr::Ident(rx) if rx == lx) {
						return (ra.to_float_aff().map_or(ra, |a| {
							let sum = la.to_float_aff().map_or(a, |l| l.add(a));
							AVal::Float(sum)
						}), *sub_l.clone());
					}
				}
			},
			BinaryOp::Sub => {
				if matches!(&rex.inner, Expr::Float(v) if *v == 0.0) {
					return (la, lex);
				}
				if let (Expr::Ident(lx), Expr::Ident(rx)) = (&lex.inner, &rex.inner) {
					if lx == rx {
						return (AVal::Float(Aff::constant(0.0)), Spanned::new(Expr::Float(0.0), span));
					}
				}
			},
			_ => {},
		}

		let fallback_expr = || Spanned::new(Expr::Binary { op, lhs: Box::new(lex.clone()), rhs: Box::new(rex.clone()) }, span);

		match op {
			BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => {
				if let (AVal::Int(a0, a1), AVal::Int(b0, b1)) = (&la, &ra) {
					if a0 == a1 && b0 == b1 {
						let res = match op {
							BinaryOp::Add => a0.checked_add(*b0),
							BinaryOp::Sub => a0.checked_sub(*b0),
							BinaryOp::Mul => a0.checked_mul(*b0),
							BinaryOp::Div => if *b0 != 0 { a0.checked_div(*b0) } else { None },
							_ => None,
						};
						if let Some(v) = res {
							return (AVal::Int(v, v), Spanned::new(Expr::Integer(v), span));
						}
					}
				}
				let (Some(a), Some(b)) = (la.to_float_aff(), ra.to_float_aff()) else {
					return (AVal::Float(Aff::UNBOUNDED), fallback_expr());
				};
				let res = match op {
					BinaryOp::Add => a.add(b),
					BinaryOp::Sub => a.sub(b),
					BinaryOp::Mul => a.mul(b),
					BinaryOp::Div => a.div(b),
					_ => unreachable!(),
				};
				let out_ex = if res.is_const() {
					Spanned::new(Expr::Float(res.c), span)
				} else {
					fallback_expr()
				};
				(AVal::Float(res), out_ex)
			},
			BinaryOp::Lt | BinaryOp::Lte | BinaryOp::Gt | BinaryOp::Gte => {
				let (Some(a), Some(b)) = (la.to_float_aff(), ra.to_float_aff()) else {
					return (AVal::Bool(true, true), fallback_expr());
				};
				let (alo, ahi) = (a.lo(), a.hi());
				let (blo, bhi) = (b.lo(), b.hi());
				let (can_false, can_true) = match op {
					BinaryOp::Lt => (ahi >= blo, alo < bhi),
					BinaryOp::Lte => (ahi > blo, alo <= bhi),
					BinaryOp::Gt => (alo <= bhi, ahi > blo),
					BinaryOp::Gte => (alo < bhi, ahi >= blo),
					_ => (true, true),
				};
				let out_ex = if can_false != can_true {
					Spanned::new(Expr::Bool(can_true), span)
				} else {
					fallback_expr()
				};
				(AVal::Bool(can_false, can_true), out_ex)
			},
			BinaryOp::And => {
				if let (AVal::Bool(af, at), AVal::Bool(bf, bt)) = (la, ra) {
					let cf = af || (at && bf);
					let ct = at && bt;
					let out_ex = if cf != ct { Spanned::new(Expr::Bool(ct), span) } else { fallback_expr() };
					(AVal::Bool(cf, ct), out_ex)
				} else {
					(AVal::Bool(true, true), fallback_expr())
				}
			},
			BinaryOp::Or => {
				if let (AVal::Bool(af, at), AVal::Bool(bf, bt)) = (la, ra) {
					let cf = af && bf;
					let ct = at || (af && bt);
					let out_ex = if cf != ct { Spanned::new(Expr::Bool(ct), span) } else { fallback_expr() };
					(AVal::Bool(cf, ct), out_ex)
				} else {
					(AVal::Bool(true, true), fallback_expr())
				}
			},
			BinaryOp::Eq | BinaryOp::NotEq | BinaryOp::Mod | BinaryOp::Pipe | BinaryOp::PipeMap => {
				(AVal::Bool(true, true), fallback_expr())
			},
		}
	}

	fn refine_cond_envs(
		&self,
		cond: &Expr<'t>,
		then_env: &mut [HashMap<&'t str, AVal<'t>>],
		else_env: &mut [HashMap<&'t str, AVal<'t>>],
	) {
		let Expr::Binary { op, lhs, rhs } = cond else { return };
		let lookup = |env: &[HashMap<&'t str, AVal<'t>>], name: &str| -> Option<Aff> {
			env.iter().rev().find_map(|f| f.get(name)).and_then(|v| v.to_float_aff())
		};
		let set = |env: &mut [HashMap<&'t str, AVal<'t>>], name: &'t str, val: Aff| {
			for frame in env.iter_mut().rev() {
				if let Some(slot) = frame.get_mut(name) {
					*slot = AVal::Float(val);
					return;
				}
			}
		};
		match (&lhs.inner, &rhs.inner) {
			(Expr::Ident(ln), Expr::Ident(rn)) => {
				let (Some(la), Some(ra)) = (lookup(then_env, ln), lookup(then_env, rn)) else { return };
				let (alo, ahi) = (la.lo(), la.hi());
				let (blo, bhi) = (ra.lo(), ra.hi());
				match op {
					BinaryOp::Lt | BinaryOp::Lte => {
						set(then_env, ln, la.intersect_interval(alo, ahi.min(bhi)));
						set(then_env, rn, ra.intersect_interval(blo.max(alo), bhi));
						set(else_env, ln, la.intersect_interval(alo.max(blo), ahi));
						set(else_env, rn, ra.intersect_interval(blo, bhi.min(ahi)));
					},
					BinaryOp::Gt | BinaryOp::Gte => {
						set(then_env, ln, la.intersect_interval(alo.max(blo), ahi));
						set(then_env, rn, ra.intersect_interval(blo, bhi.min(ahi)));
						set(else_env, ln, la.intersect_interval(alo, ahi.min(bhi)));
						set(else_env, rn, ra.intersect_interval(blo.max(alo), bhi));
					},
					_ => {},
				}
			},
			(Expr::Ident(ln), Expr::Float(c)) => {
				let Some(la) = lookup(then_env, ln) else { return };
				let (alo, ahi) = (la.lo(), la.hi());
				match op {
					BinaryOp::Lt | BinaryOp::Lte => {
						set(then_env, ln, la.intersect_interval(alo, ahi.min(*c)));
						set(else_env, ln, la.intersect_interval(alo.max(*c), ahi));
					},
					BinaryOp::Gt | BinaryOp::Gte => {
						set(then_env, ln, la.intersect_interval(alo.max(*c), ahi));
						set(else_env, ln, la.intersect_interval(alo, ahi.min(*c)));
					},
					_ => {},
				}
			},
			_ => {},
		}
	}

	fn prune_if(
		&mut self,
		cond: &Spanned<Expr<'t>>,
		then_branch: &Spanned<Block<'t>>,
		else_branch: &Spanned<Block<'t>>,
		span: crate::ast::span::Span,
		env: &mut [HashMap<&'t str, AVal<'t>>],
		info: &FnInfo<'t>,
	) -> (AVal<'t>, Spanned<Expr<'t>>) {
		let (cond_av, cond_ex) = self.prune_expr(cond, env, info);
		if let AVal::Bool(can_false, can_true) = cond_av {
			if can_true && !can_false {
				let (av, pb) = self.prune_block(&then_branch.inner, env, info);
				let ex = if pb.statements.is_empty() {
					*pb.tail_expression
				} else {
					Spanned::new(Expr::Block(pb), then_branch.span)
				};
				return (av, ex);
			}
			if can_false && !can_true {
				let (av, pb) = self.prune_block(&else_branch.inner, env, info);
				let ex = if pb.statements.is_empty() {
					*pb.tail_expression
				} else {
					Spanned::new(Expr::Block(pb), else_branch.span)
				};
				return (av, ex);
			}
		}
		let mut then_env = env.to_vec();
		let mut else_env = env.to_vec();
		self.refine_cond_envs(&cond_ex.inner, &mut then_env, &mut else_env);
		let (ta, tb) = self.prune_block(&then_branch.inner, &mut then_env, info);
		let (ea, eb) = self.prune_block(&else_branch.inner, &mut else_env, info);
		let av = ta.union(&ea).unwrap_or(AVal::Float(Aff::UNBOUNDED));
		(
			av,
			Spanned::new(
				Expr::If {
					cond: Box::new(cond_ex),
					then_branch: Spanned::new(tb, then_branch.span),
					else_branch: Spanned::new(eb, else_branch.span),
				},
				span,
			),
		)
	}

	fn prune_block(
		&mut self,
		block: &Block<'t>,
		env: &mut [HashMap<&'t str, AVal<'t>>],
		info: &FnInfo<'t>,
	) -> (AVal<'t>, Block<'t>) {
		let mut frame_vec = env.to_vec();
		frame_vec.push(HashMap::new());
		let mut pruned_stmts = Vec::with_capacity(block.statements.len());
		for stmt in &block.statements {
			match stmt {
				Statement::Binding { name, expr } => {
					let (av, ex) = self.prune_expr(expr, &mut frame_vec, info);
					frame_vec.last_mut().unwrap().insert(name, av);
					pruned_stmts.push(Statement::Binding { name, expr: ex });
				},
				Statement::Expr(expr) => {
					let (_, ex) = self.prune_expr(expr, &mut frame_vec, info);
					pruned_stmts.push(Statement::Expr(ex));
				},
			}
		}
		let (tail_av, tail_ex) = self.prune_expr(&block.tail_expression, &mut frame_vec, info);

		// Dead-binding elimination: drop unused bindings from bottom up.
		let mut used: HashSet<&'t str> = HashSet::new();
		let mut empty_bound: HashSet<&'t str> = HashSet::new();
		collect_free_idents(&tail_ex, &mut empty_bound, &mut used);
		let mut kept = Vec::with_capacity(pruned_stmts.len());
		for stmt in pruned_stmts.into_iter().rev() {
			match stmt {
				Statement::Binding { name, expr } => {
					if used.contains(name) {
						let mut b = HashSet::new();
						collect_free_idents(&expr, &mut b, &mut used);
						kept.push(Statement::Binding { name, expr });
					}
				},
				Statement::Expr(expr) => {
					let mut b = HashSet::new();
					collect_free_idents(&expr, &mut b, &mut used);
					kept.push(Statement::Expr(expr));
				},
			}
		}
		kept.reverse();
		(
			tail_av,
			Block {
				statements: kept,
				tail_expression: Box::new(tail_ex),
			},
		)
	}

	fn prune_call(
		&mut self,
		callee: &Spanned<Expr<'t>>,
		args: &[CallArg<'t>],
		span: crate::ast::span::Span,
		env: &mut [HashMap<&'t str, AVal<'t>>],
		info: &FnInfo<'t>,
	) -> (AVal<'t>, Spanned<Expr<'t>>) {
		let Expr::Ident(callee_name) = callee.inner else {
			return (AVal::Float(Aff::UNBOUNDED), Spanned::new(Expr::Call { callee: Box::new(callee.clone()), args: args.to_vec() }, span));
		};

		let mut arg_vals = Vec::with_capacity(args.len());
		let mut arg_exprs = Vec::with_capacity(args.len());
		for arg in args {
			let (av, ex) = self.prune_expr(&arg.expr, env, info);
			arg_vals.push(av);
			arg_exprs.push(CallArg { name: arg.name, expr: ex });
		}
		let rebuild_call = |args_vec: Vec<CallArg<'t>>| {
			Spanned::new(
				Expr::Call {
					callee: Box::new(callee.clone()),
					args: args_vec,
				},
				span,
			)
		};

		match callee_name {
			"sqrt" | "abs" | "sin" | "cos" | "tan" | "asin" | "acos" | "exp" | "ln" | "floor" | "ceil" | "round"
			| "fract" => {
				if let Some(a) = arg_vals.first().and_then(|v| v.to_float_aff()) {
					let res = match callee_name {
						"sqrt" => a.sqrt(),
						"abs" => a.abs(),
						"sin" => Aff::from_interval(-1.0, 1.0),
						"cos" => Aff::from_interval(-1.0, 1.0),
						"asin" => Aff::from_interval(-std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2),
						"acos" => Aff::from_interval(0.0, std::f32::consts::PI),
						"exp" => {
							let lo = a.lo();
							let hi = a.hi();
							if lo.is_finite() && hi.is_finite() && hi < 80.0 {
								Aff::from_interval(lo.exp(), hi.exp())
							} else {
								Aff::UNBOUNDED
							}
						},
						"fract" => Aff::from_interval(0.0, 1.0),
						"floor" => Aff::from_interval(a.lo().floor(), a.hi().floor()),
						"ceil" => Aff::from_interval(a.lo().ceil(), a.hi().ceil()),
						"round" => Aff::from_interval(a.lo().round(), a.hi().round()),
						_ => Aff::UNBOUNDED,
					};
					if res.is_const() {
						return (AVal::Float(res), Spanned::new(Expr::Float(res.c), span));
					}
					return (AVal::Float(res), rebuild_call(arg_exprs));
				}
			},
			"lerp" if arg_vals.len() == 3 => {
				if let (Some(a), Some(b), Some(t)) = (
					arg_vals[0].to_float_aff(),
					arg_vals[1].to_float_aff(),
					arg_vals[2].to_float_aff(),
				) {
					if t.is_const() && t.c == 0.0 {
						return (AVal::Float(a), arg_exprs[0].expr.clone());
					}
					if t.is_const() && t.c == 1.0 {
						return (AVal::Float(b), arg_exprs[1].expr.clone());
					}
					let res = a.mul(Aff::constant(1.0).sub(t)).add(b.mul(t));
					let bounded = if t.lo() >= 0.0 && t.hi() <= 1.0 {
						res.intersect_interval(a.lo().min(b.lo()), a.hi().max(b.hi()))
					} else {
						res
					};
					return (AVal::Float(bounded), rebuild_call(arg_exprs));
				}
			},
			"smin" if arg_vals.len() == 3 => {
				if let (Some(a), Some(b), Some(k)) = (
					arg_vals[0].to_float_aff(),
					arg_vals[1].to_float_aff(),
					arg_vals[2].to_float_aff(),
				) {
					let k_hi = k.hi().max(0.0);
					if b.lo() - a.hi() >= k_hi {
						return (AVal::Float(a), arg_exprs[0].expr.clone());
					}
					if a.lo() - b.hi() >= k_hi {
						return (AVal::Float(b), arg_exprs[1].expr.clone());
					}
					let lo = a.lo().min(b.lo()) - 0.25 * k_hi;
					let hi = a.hi().min(b.hi());
					return (AVal::Float(Aff::from_interval(lo, hi)), rebuild_call(arg_exprs));
				}
			},
			"smax" if arg_vals.len() == 3 => {
				if let (Some(a), Some(b), Some(k)) = (
					arg_vals[0].to_float_aff(),
					arg_vals[1].to_float_aff(),
					arg_vals[2].to_float_aff(),
				) {
					let k_hi = k.hi().max(0.0);
					if a.lo() - b.hi() >= k_hi {
						return (AVal::Float(a), arg_exprs[0].expr.clone());
					}
					if b.lo() - a.hi() >= k_hi {
						return (AVal::Float(b), arg_exprs[1].expr.clone());
					}
					let lo = a.lo().max(b.lo());
					let hi = a.hi().max(b.hi()) + 0.25 * k_hi;
					return (AVal::Float(Aff::from_interval(lo, hi)), rebuild_call(arg_exprs));
				}
			},
			"noise" => {
				return (AVal::Float(Aff::from_interval(-1.0, 1.0)), rebuild_call(arg_exprs));
			},
			"worley" => {
				return (AVal::Float(Aff::from_interval(0.0, 2.0)), rebuild_call(arg_exprs));
			},
			"sdf_tube" if arg_vals.len() >= 3 && arg_vals.len() <= 4 => {
				if let (_, Expr::Ident(sp_name)) = (arg_vals.first(), &arg_exprs[1].expr.inner) {
					if let Some(spline) = info.spline_globals.get(sp_name) {
						self.spline_globals.insert(sp_name, spline.clone());
					}
				}
				return (AVal::Float(Aff::UNBOUNDED), rebuild_call(arg_exprs));
			},
			_ => {},
		}

		// Inline pure user function during pruning so dead primitives collapse.
		const MAX_PRUNE_INLINE_DEPTH: usize = 10;
		if self.inline_depth < MAX_PRUNE_INLINE_DEPTH {
			if let Some(dep_info) = self.infos.get(callee_name) {
				if arg_exprs.len() == dep_info.params.len() {
					let mut param_map: Vec<Option<(AVal<'t>, CallArg<'t>)>> = vec![None; dep_info.params.len()];
					let mut pos_idx = 0usize;
					let mut named_seen = false;
					let mut ok = true;
					for (av, arg) in arg_vals.into_iter().zip(arg_exprs.iter().cloned()) {
						let pidx = match &arg.name {
							Some(n) => {
								named_seen = true;
								match dep_info.params.iter().position(|(pn, _)| *pn == n.inner) {
									Some(i) => i,
									None => {
										ok = false;
										break;
									},
								}
							},
							None => {
								if named_seen {
									ok = false;
									break;
								}
								let i = pos_idx;
								pos_idx += 1;
								i
							},
						};
						if pidx >= dep_info.params.len() || param_map[pidx].is_some() {
							ok = false;
							break;
						}
						param_map[pidx] = Some((av, arg));
					}
					if ok && param_map.iter().all(|p| p.is_some()) {
						let mut callee_env = vec![HashMap::new()];
						let mut stmts = Vec::with_capacity(dep_info.params.len());
						for (idx, (pname, _)) in dep_info.params.iter().enumerate() {
							let (av, arg) = param_map[idx].take().unwrap();
							callee_env[0].insert(*pname, av);
							stmts.push(Statement::Binding { name: pname, expr: arg.expr });
						}
						self.inline_depth += 1;
						let (ret_av, pruned_body) = self.prune_expr(&dep_info.body, &mut callee_env, dep_info);
						self.inline_depth -= 1;

						let mut used = HashSet::new();
						let mut eb = HashSet::new();
						collect_free_idents(&pruned_body, &mut eb, &mut used);
						let mut kept_stmts = Vec::new();
						for stmt in stmts.into_iter().rev() {
							if let Statement::Binding { name, expr } = stmt {
								if used.contains(name) {
									let mut b = HashSet::new();
									collect_free_idents(&expr, &mut b, &mut used);
									kept_stmts.push(Statement::Binding { name, expr });
								}
							}
						}
						kept_stmts.reverse();
						// Only replace the call with the pruned body if no parameter bindings
						// are needed and the pruned body itself introduces no local bindings
						// (or if the pruned body is a single parameter ident, which substitutes
						// directly to that argument). This avoids splicing callee blocks whose
						// bindings would leak into and overwrite enclosing scopes.
						if kept_stmts.is_empty() && !expr_has_bindings(&pruned_body) {
							return (ret_av, pruned_body);
						}
						if let Expr::Ident(ret_ident) = pruned_body.inner {
							if let Some(Statement::Binding { expr, .. }) =
								kept_stmts.into_iter().find(|s| matches!(s, Statement::Binding { name, .. } if *name == ret_ident))
							{
								return (ret_av, expr);
							}
						}
						return (ret_av, rebuild_call(arg_exprs));
					}
				}
			}
		}

		(AVal::Float(Aff::UNBOUNDED), rebuild_call(arg_exprs))
	}
}


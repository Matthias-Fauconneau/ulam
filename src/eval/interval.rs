//! Conservative 3D affine-arithmetic evaluation and per-region AST pruning
//! for pure declarative SDF functions.
//!
//! For any axis-aligned 3D box, `Aff` tracks linear dependence on `(x, y, z)`
//! plus a non-negative rounding/nonlinearity error term `err`. Evaluating an
//! `Expr` over a box yields conservative `[lo, hi]` bounds and prunes provably
//! dead `if` branches and unused `let` bindings without any primitive-specific
//! special cases.

use std::{
	collections::{HashMap, HashSet},
	rc::Rc,
};

use crate::{
	ast::{span::Spanned, BinaryOp, Block, CallArg, Expr, Statement, UnaryOp},
	eval::{
		jit::{collect_fn_inner, compile_multi_module, excluded, FnInfo, JType, MultiCompiledFn, SVal},
		Value,
	},
	spline::Spline,
};

/// 3D affine form: `c + dx*ex + dy*ey + dz*ez + err*er`, with `|ei| <= 1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aff {
	pub c: f32,
	pub dx: f32,
	pub dy: f32,
	pub dz: f32,
	pub err: f32,
}

impl Aff {
	pub const UNBOUNDED: Self = Self {
		c: 0.0,
		dx: 0.0,
		dy: 0.0,
		dz: 0.0,
		err: f32::INFINITY,
	};

	#[inline]
	pub fn constant(v: f32) -> Self {
		if v.is_finite() {
			Self { c: v, dx: 0.0, dy: 0.0, dz: 0.0, err: 0.0 }
		} else {
			Self::UNBOUNDED
		}
	}

	#[inline]
	pub fn from_interval(lo: f32, hi: f32) -> Self {
		if !lo.is_finite() || !hi.is_finite() || lo > hi {
			return Self::UNBOUNDED;
		}
		let c = 0.5 * (lo + hi);
		let half = 0.5 * (hi - lo);
		let ulp = lo.abs().max(hi.abs()) * 1e-6;
		Self {
			c,
			dx: 0.0,
			dy: 0.0,
			dz: 0.0,
			err: half + ulp,
		}
	}

	#[inline]
	pub fn is_unbounded(&self) -> bool {
		!self.c.is_finite()
			|| !self.dx.is_finite()
			|| !self.dy.is_finite()
			|| !self.dz.is_finite()
			|| !self.err.is_finite()
	}

	#[inline]
	pub fn is_const(&self) -> bool {
		!self.is_unbounded()
			&& self.dx == 0.0
			&& self.dy == 0.0
			&& self.dz == 0.0
			&& self.err == 0.0
	}

	#[inline]
	pub fn rad(&self) -> f32 {
		if self.is_unbounded() {
			f32::INFINITY
		} else {
			self.dx.abs() + self.dy.abs() + self.dz.abs() + self.err
		}
	}

	#[inline]
	pub fn lo(&self) -> f32 {
		if self.is_unbounded() {
			f32::NEG_INFINITY
		} else {
			let r = self.rad();
			self.c - r - (self.c.abs() + r) * 1e-6
		}
	}

	#[inline]
	pub fn hi(&self) -> f32 {
		if self.is_unbounded() {
			f32::INFINITY
		} else {
			let r = self.rad();
			self.c + r + (self.c.abs() + r) * 1e-6
		}
	}

	#[inline]
	pub fn intersect_interval(&self, lo: f32, hi: f32) -> Self {
		let cur_lo = self.lo();
		let cur_hi = self.hi();
		let new_lo = cur_lo.max(lo);
		let new_hi = cur_hi.min(hi);
		if new_lo > new_hi {
			return *self;
		}
		if new_lo <= cur_lo && new_hi >= cur_hi {
			return *self;
		}
		Self::from_interval(new_lo, new_hi)
	}

	#[inline]
	pub fn neg(self) -> Self {
		if self.is_unbounded() {
			Self::UNBOUNDED
		} else {
			Self {
				c: -self.c,
				dx: -self.dx,
				dy: -self.dy,
				dz: -self.dz,
				err: self.err,
			}
		}
	}

	#[inline]
	pub fn add(self, other: Self) -> Self {
		if self.is_unbounded() || other.is_unbounded() {
			return Self::UNBOUNDED;
		}
		let c = self.c + other.c;
		let dx = self.dx + other.dx;
		let dy = self.dy + other.dy;
		let dz = self.dz + other.dz;
		let err = self.err + other.err + (c.abs() + dx.abs() + dy.abs() + dz.abs()) * 1e-6;
		let out = Self { c, dx, dy, dz, err };
		if out.is_unbounded() { Self::UNBOUNDED } else { out }
	}

	#[inline]
	pub fn sub(self, other: Self) -> Self {
		self.add(other.neg())
	}

	#[inline]
	pub fn mul(self, other: Self) -> Self {
		if self.is_unbounded() || other.is_unbounded() {
			return Self::UNBOUNDED;
		}
		if other.is_const() {
			let s = other.c;
			let out = Self {
				c: self.c * s,
				dx: self.dx * s,
				dy: self.dy * s,
				dz: self.dz * s,
				err: self.err * s.abs(),
			};
			return if out.is_unbounded() { Self::UNBOUNDED } else { out };
		}
		if self.is_const() {
			return other.mul(self);
		}
		let r_self = self.rad();
		let r_other = other.rad();
		let c = self.c * other.c;
		let dx = self.c * other.dx + other.c * self.dx;
		let dy = self.c * other.dy + other.c * self.dy;
		let dz = self.c * other.dz + other.c * self.dz;
		let err = self.c.abs() * other.err
			+ other.c.abs() * self.err
			+ r_self * r_other
			+ (c.abs() + dx.abs() + dy.abs() + dz.abs()) * 1e-6;
		let out = Self { c, dx, dy, dz, err };
		if out.is_unbounded() {
			return Self::UNBOUNDED;
		}
		// Tight interval bounds for squaring (`x * x >= 0`) and general product.
		let alo = self.lo();
		let ahi = self.hi();
		if self == other {
			let abs_max = alo.abs().max(ahi.abs());
			let abs_min = if alo <= 0.0 && ahi >= 0.0 { 0.0 } else { alo.abs().min(ahi.abs()) };
			return out.intersect_interval(abs_min * abs_min, abs_max * abs_max);
		}
		let blo = other.lo();
		let bhi = other.hi();
		let corners = [alo * blo, alo * bhi, ahi * blo, ahi * bhi];
		let exact_lo = corners.iter().copied().fold(f32::INFINITY, f32::min);
		let exact_hi = corners.iter().copied().fold(f32::NEG_INFINITY, f32::max);
		if exact_lo.is_finite() && exact_hi.is_finite() {
			out.intersect_interval(exact_lo, exact_hi)
		} else {
			out
		}
	}

	pub fn div(self, other: Self) -> Self {
		if self.is_unbounded() || other.is_unbounded() {
			return Self::UNBOUNDED;
		}
		if other.is_const() {
			if other.c == 0.0 {
				return Self::UNBOUNDED;
			}
			return self.mul(Self::constant(1.0 / other.c));
		}
		let blo = other.lo();
		let bhi = other.hi();
		if blo <= 0.0 && bhi >= 0.0 {
			return Self::UNBOUNDED;
		}
		// Linearize 1/y over [blo, bhi] using Chebyshev slope -1/(blo*bhi).
		let inv_lo = 1.0 / bhi;
		let inv_hi = 1.0 / blo;
		let alpha = -1.0 / (blo * bhi);
		let mid_y = 0.5 * (blo + bhi);
		let q_mid = 1.0 / mid_y;
		let tangent_at_blo = 1.0 / blo;
		let tangent_at_bhi = 1.0 / bhi;
		let max_dev = 0.5 * ((tangent_at_blo - q_mid) - alpha * (blo - mid_y))
			.abs()
			.max(((tangent_at_bhi - q_mid) - alpha * (bhi - mid_y)).abs());
		let c = q_mid + alpha * (other.c - mid_y);
		let inv = Self {
			c,
			dx: alpha * other.dx,
			dy: alpha * other.dy,
			dz: alpha * other.dz,
			err: alpha.abs() * other.err + max_dev + (inv_lo.abs().max(inv_hi.abs())) * 1e-5,
		};
		let prod = self.mul(inv);
		// Tighten to exact interval division bounds if tighter.
		let a_lo = self.lo();
		let a_hi = self.hi();
		let corners = [a_lo * inv_lo, a_lo * inv_hi, a_hi * inv_lo, a_hi * inv_hi];
		let exact_lo = corners.iter().copied().fold(f32::INFINITY, f32::min);
		let exact_hi = corners.iter().copied().fold(f32::NEG_INFINITY, f32::max);
		if exact_lo.is_finite() && exact_hi.is_finite() {
			prod.intersect_interval(exact_lo, exact_hi)
		} else {
			prod
		}
	}

	pub fn sqrt(self) -> Self {
		if self.is_unbounded() {
			return Self::UNBOUNDED;
		}
		let lo = self.lo().max(0.0);
		let hi = self.hi().max(0.0);
		let slo = lo.sqrt();
		let shi = hi.sqrt();
		if (hi - lo) < 1e-12 {
			return Self::constant(0.5 * (slo + shi));
		}
		let alpha = (shi - slo) / (hi - lo);
		// Secant y = slo + alpha*(x - lo) lies below sqrt(x); max gap is at x* = 1/(4*alpha^2).
		let gap = (0.25 / alpha - slo + alpha * lo).max(0.0);
		let zeta = slo - alpha * lo + 0.5 * gap;
		let out = Self {
			c: alpha * self.c + zeta,
			dx: alpha * self.dx,
			dy: alpha * self.dy,
			dz: alpha * self.dz,
			err: alpha * self.err + 0.5 * gap + shi * 1e-6,
		};
		out.intersect_interval(slo, shi)
	}

	pub fn abs(self) -> Self {
		if self.is_unbounded() {
			return Self::UNBOUNDED;
		}
		let lo = self.lo();
		let hi = self.hi();
		if lo >= 0.0 {
			self
		} else if hi <= 0.0 {
			self.neg()
		} else {
			Self::from_interval(0.0, (-lo).max(hi))
		}
	}

	pub fn union(self, other: Self) -> Self {
		if self.is_unbounded() || other.is_unbounded() {
			return Self::UNBOUNDED;
		}
		Self::from_interval(self.lo().min(other.lo()), self.hi().max(other.hi()))
	}
}

#[derive(Clone, Debug)]
enum AVal<'t> {
	Float(Aff),
	Int(i64, i64),
	Bool(bool, bool), // (can_false, can_true)
	Record(Vec<(&'t str, AVal<'t>)>),
}

impl<'t> AVal<'t> {
	fn to_float_aff(&self) -> Option<Aff> {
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

fn spline_aabb(spline: &Spline) -> ([f32; 3], [f32; 3]) {
	let mut min = [f32::INFINITY; 3];
	let mut max = [f32::NEG_INFINITY; 3];
	for p in &spline.0 {
		for k in 0..3 {
			min[k] = min[k].min(p[k]);
			max[k] = max[k].max(p[k]);
		}
	}
	(min, max)
}

fn box_to_aabb_dist_bounds(bmin: [f32; 3], bmax: [f32; 3], amin: [f32; 3], amax: [f32; 3]) -> (f32, f32) {
	let mut dmin_sq = 0.0f32;
	let mut dmax_sq = 0.0f32;
	for k in 0..3 {
		let gap = if bmax[k] < amin[k] {
			amin[k] - bmax[k]
		} else if amax[k] < bmin[k] {
			bmin[k] - amax[k]
		} else {
			0.0
		};
		dmin_sq += gap * gap;
		let far = (bmax[k] - amin[k]).abs().max((amax[k] - bmin[k]).abs());
		dmax_sq += far * far;
	}
	(dmin_sq.sqrt(), dmax_sq.sqrt())
}

struct Pruner<'a, 't> {
	infos: &'a HashMap<String, FnInfo<'t>>,
	spline_globals: &'a mut HashMap<&'t str, Rc<Spline>>,
	inline_depth: usize,
}

impl<'a, 't> Pruner<'a, 't> {
	fn prune_expr(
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
			"sdf_spline" if arg_vals.len() == 5 => {
				if let (Some(AVal::Record(p_fields)), Expr::Ident(sp_name)) =
					(arg_vals.first(), &arg_exprs[1].expr.inner)
				{
					if let Some(spline) = info.spline_globals.get(sp_name) {
						self.spline_globals.insert(sp_name, spline.clone());
						let get_f = |k: &str| p_fields.iter().find(|(n, _)| *n == k).and_then(|(_, v)| v.to_float_aff());
						if let (Some(px), Some(py), Some(pz), Some(r0), Some(r1)) = (
							get_f("x"),
							get_f("y"),
							get_f("z"),
							arg_vals[2].to_float_aff(),
							arg_vals[3].to_float_aff(),
						) {
							let (amin, amax) = spline_aabb(spline);
							let (dmin, dmax) = box_to_aabb_dist_bounds(
								[px.lo(), py.lo(), pz.lo()],
								[px.hi(), py.hi(), pz.hi()],
								amin,
								amax,
							);
							let rmax = r0.hi().abs().max(r1.hi().abs()).max(r0.lo().abs()).max(r1.lo().abs());
							let rmin = r0.lo().min(r1.lo());
							return (
								AVal::Float(Aff::from_interval(dmin - rmax, dmax - rmin)),
								rebuild_call(arg_exprs),
							);
						}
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
						// are needed (or if the pruned body is a single parameter ident, which
						// substitutes directly to that argument). This avoids wrapping inlined
						// callees in `Expr::Block`, whose bindings leak into enclosing scopes.
						if kept_stmts.is_empty() {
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

enum RegionCell {
	EmptyPos,
	SolidNeg,
	Active(usize),
}

/// Coarse 3D macro-region grid holding region-specialized JIT SDF evaluators.
pub struct SdfRegionGrid {
	pub min: [f32; 3],
	pub max: [f32; 3],
	pub dims: [usize; 3],
	regions: Vec<RegionCell>,
	_keepalive: Option<Rc<MultiCompiledFn>>,
}

unsafe impl Send for SdfRegionGrid {}
unsafe impl Sync for SdfRegionGrid {}

impl SdfRegionGrid {
	/// Evaluates the SDF at `p` using the region-specialized JIT if active,
	/// or returns a conservative constant (`+1.0` / `-1.0`) if `p` lies in a
	/// provably empty or solid macro-region.
	#[inline]
	pub fn eval_at(&self, p: [f32; 3]) -> f32 {
		let idx = self.region_index(p);
		match self.regions[idx] {
			RegionCell::EmptyPos => 1.0,
			RegionCell::SolidNeg => -1.0,
			RegionCell::Active(fn_idx) => {
				let addr = self._keepalive.as_ref().unwrap().addrs[fn_idx];
				let mut slots = [p[0].to_bits() as u64, p[1].to_bits() as u64, p[2].to_bits() as u64, 0];
				let call_fn: unsafe extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(addr) };
				unsafe {
					call_fn(slots.as_ptr() as i64, slots.as_mut_ptr() as i64);
				}
				f32::from_bits(slots[0] as u32)
			},
		}
	}

	/// Returns `true` if any macro-region overlapping `[bmin, bmax]` is active.
	#[inline]
	pub fn box_has_active_region(&self, bmin: [f32; 3], bmax: [f32; 3]) -> bool {
		let axis_range = |v0: f32, v1: f32, lo: f32, hi: f32, n: usize| -> (usize, usize) {
			if n <= 1 || hi <= lo {
				return (0, 0);
			}
			let i0 = (((v0 - lo) / (hi - lo)).clamp(0.0, 0.999999) * n as f32) as usize;
			let i1 = (((v1 - lo) / (hi - lo)).clamp(0.0, 0.999999) * n as f32) as usize;
			(i0.min(n - 1), i1.min(n - 1))
		};
		let (rx0, rx1) = axis_range(bmin[0], bmax[0], self.min[0], self.max[0], self.dims[0]);
		let (ry0, ry1) = axis_range(bmin[1], bmax[1], self.min[1], self.max[1], self.dims[1]);
		let (rz0, rz1) = axis_range(bmin[2], bmax[2], self.min[2], self.max[2], self.dims[2]);
		for rx in rx0..=rx1 {
			for ry in ry0..=ry1 {
				for rz in rz0..=rz1 {
					let idx = (rx * self.dims[1] + ry) * self.dims[2] + rz;
					if matches!(self.regions[idx], RegionCell::Active(_)) {
						return true;
					}
				}
			}
		}
		false
	}

	#[inline]
	fn region_index(&self, p: [f32; 3]) -> usize {
		let axis_idx = |v: f32, lo: f32, hi: f32, n: usize| -> usize {
			if n <= 1 || hi <= lo {
				return 0;
			}
			let t = ((v - lo) / (hi - lo)).clamp(0.0, 0.999999);
			((t * n as f32) as usize).min(n - 1)
		};
		let rx = axis_idx(p[0], self.min[0], self.max[0], self.dims[0]);
		let ry = axis_idx(p[1], self.min[1], self.max[1], self.dims[1]);
		let rz = axis_idx(p[2], self.min[2], self.max[2], self.dims[2]);
		(rx * self.dims[1] + ry) * self.dims[2] + rz
	}
}

/// Builds a coarse `SdfRegionGrid` over `[min, max]` by evaluating affine
/// interval bounds and compiling pruned per-region JITs only where the SDF
/// can straddle `0`.
pub fn compile_sdf_regions<'t>(
	callee: &Value<'t>,
	min: [f32; 3],
	max: [f32; 3],
	res: [usize; 3],
) -> Option<SdfRegionGrid> {
	if crate::eval::jit::disabled() {
		return None;
	}
	let (parameters, return_type, body, captured) = match callee {
		Value::Function { name, parameters, return_type, body, captured_env } => {
			if let Some(n) = name {
				if excluded(n) {
					return None;
				}
			}
			(parameters.clone(), (**return_type).clone(), body.clone(), captured_env.clone())
		},
		_ => return None,
	};

	let body_key = Rc::as_ptr(&body) as usize;
	let entry_key = format!("#entry#{body_key:x}");
	let mut infos: HashMap<String, FnInfo<'t>> = HashMap::new();
	let mut stack = vec![entry_key.clone()];
	collect_fn_inner(&entry_key, &parameters, &return_type, body, &captured, &mut stack, &mut infos)?;
	let entry_info = infos.get(&entry_key)?.clone();
	if entry_info.params.len() != 1 || entry_info.ret != JType::Float {
		return None;
	}
	let (param_name, JType::Record(ref p_fields)) = entry_info.params[0] else {
		return None;
	};
	if p_fields.len() != 3 {
		return None;
	}

	let dims = [
		(res[0] / 16).clamp(3, 6),
		(res[1] / 16).clamp(3, 6),
		(res[2] / 16).clamp(4, 8),
	];
	let pad = [
		((max[0] - min[0]) / res[0].max(1) as f32) * 0.25,
		((max[1] - min[1]) / res[1].max(1) as f32) * 0.25,
		((max[2] - min[2]) / res[2].max(1) as f32) * 0.25,
	];

	let mut regions = Vec::with_capacity(dims[0] * dims[1] * dims[2]);
	let mut entries: Vec<(String, FnInfo<'t>)> = Vec::new();
	let mut dedup: HashMap<String, usize> = HashMap::new();
	let mut first_bounds = (0.0f32, 0.0f32);
	for rx in 0..dims[0] {
		let x0 = min[0] + (max[0] - min[0]) * (rx as f32 / dims[0] as f32) - pad[0];
		let x1 = min[0] + (max[0] - min[0]) * ((rx + 1) as f32 / dims[0] as f32) + pad[0];
		let ax = Aff { c: 0.5 * (x0 + x1), dx: 0.5 * (x1 - x0), dy: 0.0, dz: 0.0, err: 0.0 };
		for ry in 0..dims[1] {
			let y0 = min[1] + (max[1] - min[1]) * (ry as f32 / dims[1] as f32) - pad[1];
			let y1 = min[1] + (max[1] - min[1]) * ((ry + 1) as f32 / dims[1] as f32) + pad[1];
			let ay = Aff { c: 0.5 * (y0 + y1), dx: 0.0, dy: 0.5 * (y1 - y0), dz: 0.0, err: 0.0 };
			for rz in 0..dims[2] {
				let z0 = min[2] + (max[2] - min[2]) * (rz as f32 / dims[2] as f32) - pad[2];
				let z1 = min[2] + (max[2] - min[2]) * ((rz + 1) as f32 / dims[2] as f32) + pad[2];
				let az = Aff { c: 0.5 * (z0 + z1), dx: 0.0, dy: 0.0, dz: 0.5 * (z1 - z0), err: 0.0 };

				let p_val = AVal::Record(vec![
					("x", AVal::Float(ax)),
					("y", AVal::Float(ay)),
					("z", AVal::Float(az)),
				]);
				let mut env = vec![HashMap::new()];
				env[0].insert(param_name, p_val);
				let mut spline_globals = HashMap::new();
				let mut pruner = Pruner {
					infos: &infos,
					spline_globals: &mut spline_globals,
					inline_depth: 0,
				};
				let (ret_av, pruned_body) = pruner.prune_expr(&entry_info.body, &mut env, &entry_info);
				let (lo, hi) = match ret_av.to_float_aff() {
					Some(a) => (a.lo(), a.hi()),
					None => (f32::NEG_INFINITY, f32::INFINITY),
				};
				if rx == 0 && ry == 0 && rz == 0 {
					first_bounds = (lo, hi);
				}
				if lo > 0.0 {
					regions.push(RegionCell::EmptyPos);
					continue;
				}
				if hi < 0.0 {
					regions.push(RegionCell::SolidNeg);
					continue;
				}
				let key = format!("{pruned_body:?}");
				let fn_idx = if let Some(&existing) = dedup.get(&key) {
					existing
				} else {
					let id = entries.len();
					dedup.insert(key, id);
					entries.push((
						format!("{entry_key}_r{id}"),
						FnInfo {
							params: entry_info.params.clone(),
							ret: entry_info.ret.clone(),
							body: Rc::new(pruned_body),
							globals: entry_info.globals.clone(),
							spline_globals,
						},
					));
					id
				};
				regions.push(RegionCell::Active(fn_idx));
			}
		}
	}

	let nodes_after = entries.first().map_or(0, |(_, f)| crate::eval::jit::count_exprs_capped(&f.body, 10000));
	let unique_fns = entries.len();
	let keepalive = if entries.is_empty() {
		None
	} else {
		Some(compile_multi_module(&infos, entries)?)
	};

	if crate::eval::jit::trace_jit_enabled() {
		let empty = regions.iter().filter(|r| matches!(r, RegionCell::EmptyPos)).count();
		let solid = regions.iter().filter(|r| matches!(r, RegionCell::SolidNeg)).count();
		let active = regions.iter().filter(|r| matches!(r, RegionCell::Active(_))).count();
		eprintln!(
			"[sdf-regions] dims={dims:?} empty={empty} solid={solid} active={active} unique={unique_fns} r0={first_bounds:?} nodes_before={} nodes_after={nodes_after}",
			crate::eval::jit::count_exprs_capped(&entry_info.body, 10000),
		);
	}

	Some(SdfRegionGrid {
		min,
		max,
		dims,
		regions,
		_keepalive: keepalive,
	})
}

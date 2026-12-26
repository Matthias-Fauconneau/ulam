use super::*;

// ---------------------------------------------------------------------------
// Automatic conservative AABB analysis for pure union/intersection SDF functions

type Aabb3 = ([f32; 3], [f32; 3]);

#[derive(Clone, Copy)]
pub(crate) enum ConstVal {
	Float(f32),
	Vec3([f32; 3]),
}

pub(super) fn first_vec3_param<'t>(
	params: &[(&'t str, JType<'t>)],
	frame0: &HashMap<&'t str, (JType<'t>, Vec<CVal>)>,
) -> Option<(&'t str, CVal, CVal, CVal)> {
	let (name, ty) = params.first()?;
	let JType::Record(fields) = ty else {
		return None;
	};
	let (_, vals) = frame0.get(name)?;
	let pick = |target: &str| -> Option<CVal> {
		let mut offset = 0usize;
		for (fname, fty) in fields {
			if *fname == target && *fty == JType::Float {
				return Some(vals[offset]);
			}
			offset += fty.flat_arity();
		}
		None
	};
	Some((*name, pick("x")?, pick("y")?, pick("z")?))
}

fn aabb_union(a: Aabb3, b: Aabb3) -> Aabb3 {
	(
		[a.0[0].min(b.0[0]), a.0[1].min(b.0[1]), a.0[2].min(b.0[2])],
		[a.1[0].max(b.1[0]), a.1[1].max(b.1[1]), a.1[2].max(b.1[2])],
	)
}

fn aabb_expand(a: Aabb3, amount: f32) -> Aabb3 {
	let e = amount.max(0.0);
	(
		[a.0[0] - e, a.0[1] - e, a.0[2] - e],
		[a.1[0] + e, a.1[1] + e, a.1[2] + e],
	)
}

fn lookup_const_global<'t>(
	name: &str,
	globals: &HashMap<&'t str, (JType<'t>, Vec<SVal>)>,
) -> Option<ConstVal> {
	let (ty, vals) = globals.get(name)?;
	match ty {
		JType::Float => match vals.first()? {
			SVal::F(v) => Some(ConstVal::Float(*v)),
			_ => None,
		},
		JType::Int => match vals.first()? {
			SVal::I(v) => Some(ConstVal::Float(*v as f32)),
			_ => None,
		},
		JType::Record(fields) => {
			let pick = |target: &str| -> Option<f32> {
				let mut offset = 0usize;
				for (fname, fty) in fields {
					if *fname == target && *fty == JType::Float {
						if let SVal::F(v) = vals[offset] {
							return Some(v);
						}
					}
					offset += fty.flat_arity();
				}
				None
			};
			Some(ConstVal::Vec3([pick("x")?, pick("y")?, pick("z")?]))
		},
		_ => None,
	}
}

fn extract_const_val<'t>(
	expr: &Spanned<Expr<'t>>,
	globals: &HashMap<&'t str, (JType<'t>, Vec<SVal>)>,
	locals: &HashMap<&'t str, ConstVal>,
) -> Option<ConstVal> {
	match &expr.inner {
		Expr::Float(v) => Some(ConstVal::Float(*v)),
		Expr::Integer(v) => Some(ConstVal::Float(*v as f32)),
		Expr::Ident(name) => locals.get(name).copied().or_else(|| lookup_const_global(name, globals)),
		Expr::Unary { op: UnaryOp::Neg, operand } => match extract_const_val(operand, globals, locals)? {
			ConstVal::Float(v) => Some(ConstVal::Float(-v)),
			ConstVal::Vec3(v) => Some(ConstVal::Vec3([-v[0], -v[1], -v[2]])),
		},
		Expr::Binary { op, lhs, rhs } => {
			let l = extract_const_float(lhs, globals, locals)?;
			let r = extract_const_float(rhs, globals, locals)?;
			let v = match op {
				BinaryOp::Add => l + r,
				BinaryOp::Sub => l - r,
				BinaryOp::Mul => l * r,
				BinaryOp::Div if r != 0.0 => l / r,
				_ => return None,
			};
			Some(ConstVal::Float(v))
		},
		Expr::Call { callee, args } if matches!(&callee.inner, Expr::Ident("v3")) && args.len() == 3 => {
			let x = extract_const_float(&args[0].expr, globals, locals)?;
			let y = extract_const_float(&args[1].expr, globals, locals)?;
			let z = extract_const_float(&args[2].expr, globals, locals)?;
			Some(ConstVal::Vec3([x, y, z]))
		},
		Expr::Record(fields) => {
			let find = |target: &str| -> Option<f32> {
				let (_, e) = fields.iter().find(|(k, _)| *k == target)?;
				extract_const_float(e, globals, locals)
			};
			Some(ConstVal::Vec3([find("x")?, find("y")?, find("z")?]))
		},
		_ => None,
	}
}

fn extract_const_float<'t>(
	expr: &Spanned<Expr<'t>>,
	globals: &HashMap<&'t str, (JType<'t>, Vec<SVal>)>,
	locals: &HashMap<&'t str, ConstVal>,
) -> Option<f32> {
	match extract_const_val(expr, globals, locals)? {
		ConstVal::Float(v) if v.is_finite() => Some(v),
		_ => None,
	}
}

fn extract_const_vec3<'t>(
	expr: &Spanned<Expr<'t>>,
	globals: &HashMap<&'t str, (JType<'t>, Vec<SVal>)>,
	locals: &HashMap<&'t str, ConstVal>,
) -> Option<[f32; 3]> {
	match extract_const_val(expr, globals, locals)? {
		ConstVal::Vec3(v) if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() => Some(v),
		_ => None,
	}
}

fn is_param_ident(expr: &Spanned<Expr<'_>>, p_name: &str) -> bool {
	matches!(&expr.inner, Expr::Ident(name) if *name == p_name)
}

pub(crate) fn extract_sdf_aabb<'t>(
	expr: &Spanned<Expr<'t>>,
	p_name: &str,
	globals: &HashMap<&'t str, (JType<'t>, Vec<SVal>)>,
	local_consts: &mut HashMap<&'t str, ConstVal>,
	local_aabbs: &mut HashMap<&'t str, (Aabb3, usize)>,
) -> Option<(Aabb3, usize)> {
	match &expr.inner {
		Expr::Ident(name) => local_aabbs.get(name).copied(),
		Expr::Block(block) => {
			let saved_consts = local_consts.clone();
			let saved_aabbs = local_aabbs.clone();
			for stmt in &block.statements {
				if let Statement::Binding { name, expr: rhs } = stmt {
					if let Some(cv) = extract_const_val(rhs, globals, local_consts) {
						local_consts.insert(*name, cv);
					}
					if let Some(ab) = extract_sdf_aabb(rhs, p_name, globals, local_consts, local_aabbs) {
						local_aabbs.insert(*name, ab);
					} else {
						local_aabbs.remove(*name);
					}
				}
			}
			let out = extract_sdf_aabb(&block.tail_expression, p_name, globals, local_consts, local_aabbs);
			*local_consts = saved_consts;
			*local_aabbs = saved_aabbs;
			out
		},
		Expr::Call { callee, args } => {
			let Expr::Ident(name) = &callee.inner else {
				return None;
			};
			if args.iter().any(|a| a.name.is_some()) {
				return None;
			}
			match (*name, args.len()) {
				("sdf_sphere", 3) if is_param_ident(&args[0].expr, p_name) => {
					let c = extract_const_vec3(&args[1].expr, globals, local_consts)?;
					let r = extract_const_float(&args[2].expr, globals, local_consts)?.max(0.0);
					Some((( [c[0] - r, c[1] - r, c[2] - r], [c[0] + r, c[1] + r, c[2] + r] ), 1))
				},
				("sdf_ellipsoid", 3) if is_param_ident(&args[0].expr, p_name) => {
					let c = extract_const_vec3(&args[1].expr, globals, local_consts)?;
					let rad = extract_const_vec3(&args[2].expr, globals, local_consts)?;
					let rx = rad[0].abs();
					let ry = rad[1].abs();
					let rz = rad[2].abs();
					Some((([c[0] - rx, c[1] - ry, c[2] - rz], [c[0] + rx, c[1] + ry, c[2] + rz]), 1))
				},
				("sdf_box", 3) if is_param_ident(&args[0].expr, p_name) => {
					let c = extract_const_vec3(&args[1].expr, globals, local_consts)?;
					let half = extract_const_vec3(&args[2].expr, globals, local_consts)?;
					let hx = half[0].abs();
					let hy = half[1].abs();
					let hz = half[2].abs();
					Some((([c[0] - hx, c[1] - hy, c[2] - hz], [c[0] + hx, c[1] + hy, c[2] + hz]), 1))
				},
				("sdf_capsule", 4) if is_param_ident(&args[0].expr, p_name) => {
					let a = extract_const_vec3(&args[1].expr, globals, local_consts)?;
					let b = extract_const_vec3(&args[2].expr, globals, local_consts)?;
					let r = extract_const_float(&args[3].expr, globals, local_consts)?.max(0.0);
					Some((
						(
							[a[0].min(b[0]) - r, a[1].min(b[1]) - r, a[2].min(b[2]) - r],
							[a[0].max(b[0]) + r, a[1].max(b[1]) + r, a[2].max(b[2]) + r],
						),
						1,
					))
				},
				("sdf_tapered_capsule", 5) if is_param_ident(&args[0].expr, p_name) => {
					let a = extract_const_vec3(&args[1].expr, globals, local_consts)?;
					let b = extract_const_vec3(&args[2].expr, globals, local_consts)?;
					let r0 = extract_const_float(&args[3].expr, globals, local_consts)?;
					let r1 = extract_const_float(&args[4].expr, globals, local_consts)?;
					let r = r0.max(r1).max(0.0);
					Some((
						(
							[a[0].min(b[0]) - r, a[1].min(b[1]) - r, a[2].min(b[2]) - r],
							[a[0].max(b[0]) + r, a[1].max(b[1]) + r, a[2].max(b[2]) + r],
						),
						1,
					))
				},
				("min_f" | "min", 2) => {
					let (ab, ca) = extract_sdf_aabb(&args[0].expr, p_name, globals, local_consts, local_aabbs)?;
					let (bb, cb) = extract_sdf_aabb(&args[1].expr, p_name, globals, local_consts, local_aabbs)?;
					Some((aabb_union(ab, bb), ca + cb))
				},
				("smin", 3) => {
					let (ab, ca) = extract_sdf_aabb(&args[0].expr, p_name, globals, local_consts, local_aabbs)?;
					let (bb, cb) = extract_sdf_aabb(&args[1].expr, p_name, globals, local_consts, local_aabbs)?;
					let k = extract_const_float(&args[2].expr, globals, local_consts)?;
					Some((aabb_expand(aabb_union(ab, bb), k), ca + cb))
				},
				("max_f" | "max", 2) => {
					extract_sdf_aabb(&args[0].expr, p_name, globals, local_consts, local_aabbs)
						.or_else(|| extract_sdf_aabb(&args[1].expr, p_name, globals, local_consts, local_aabbs))
				},
				_ => None,
			}
		},
		_ => None,
	}
}


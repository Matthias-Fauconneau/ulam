use std::rc::Rc;
use crate::{
	eval::{
		Value, extract, Environment, EvaluatedArg, FromValue, Result,
		args::get,
		Span, TypeError,
		builtins::{register_core_builtins, register as simple_register, register_with_named_args as register, Args},
	},
	ast::{
		Type, TypeKind,
		span::{Spanned, nospan},
		Parameter,
	},
};
use super::{
	frame::Frame,
	spline::Spline,
	surface::{AlphaMode, Surface, TextureData},
};

// fixme: glam?
#[allow(non_camel_case_types)]
pub struct vec3(pub [f32; 3]);
impl<'t> FromValue<'t> for vec3 {
	fn expected_type() -> Type<'t> {
		Type {
			kind: TypeKind::Record(vec![
				("x", nospan(Type::anonymous(TypeKind::Float))),
				("y", nospan(Type::anonymous(TypeKind::Float))),
				("z", nospan(Type::anonymous(TypeKind::Float))),
			]),
			alias: Some("vec3"),
		}
	}
	fn from_value(value: &Value<'t>, span: Span) -> Result<'t, vec3> {
		match value {
			Value::Record(vec) if ["x", "y", "z"].iter().all(|k| get(vec, k).is_some()) => {
				Ok(vec3([extract(vec, "x", span)?, extract(vec, "y", span)?, extract(vec, "z", span)?]))
			},
			other => Err(TypeError::Mismatch {
				expected: nospan(vec3::expected_type()),
				actual: Spanned {
					inner: other.type_of(),
					span,
				},
			}),
		}
	}
}

#[allow(non_camel_case_types)]
pub struct rgb3([f32; 3]);
impl<'t> FromValue<'t> for rgb3 {
	fn expected_type() -> Type<'t> {
		Type {
			kind: TypeKind::Record(vec![
				("r", nospan(Type::anonymous(TypeKind::Float))),
				("g", nospan(Type::anonymous(TypeKind::Float))),
				("b", nospan(Type::anonymous(TypeKind::Float))),
			]),
			alias: Some("rgb3"),
		}
	}
	fn from_value(value: &Value<'t>, span: Span) -> Result<'t, rgb3> {
		match value {
			Value::Record(vec) if ["r", "g", "b"].iter().all(|k| get(vec, k).is_some()) => {
				Ok(rgb3([extract(vec, "r", span)?, extract(vec, "g", span)?, extract(vec, "b", span)?]))
			},
			other => Err(TypeError::Mismatch {
				expected: Spanned {
					inner: Type {
						kind: TypeKind::Record(vec![
							("r", Spanned {
								inner: Type::anonymous(TypeKind::Float),
								span: Span::default(),
							}),
							("g", Spanned {
								inner: Type::anonymous(TypeKind::Float),
								span: Span::default(),
							}),
							("b", Spanned {
								inner: Type::anonymous(TypeKind::Float),
								span: Span::default(),
							}),
						]),
						alias: Some("rgb3"),
					},
					span: Span::<usize>::default(),
				},
				actual: Spanned {
					inner: other.type_of(),
					span,
				},
			}),
		}
	}
}

/// Spatial-hash mixing used by `rand`/`hash`/Worley noise (module level so
/// the JIT extern helpers below can share it).
#[inline]
fn hash_u64(seed: u64, x: i64, y: i64, z: i64) -> u64 {
		// 64-bit primes for coordinate mixing
		const P1: u64 = 0x9e3779b97f4a7c15;
		const P2: u64 = 0xbf58476d1ce4e5b9;
		const P3: u64 = 0x94d049bb133111eb;
		const P4: u64 = 0xbf58476d1ce4e5b9;

		let mut h = seed.wrapping_mul(P1);
		h ^= (x as u64).wrapping_mul(P2);
		h = (h ^ (h >> 30)).wrapping_mul(P3);
		h ^= (y as u64).wrapping_mul(P4);
		h = (h ^ (h >> 27)).wrapping_mul(P1);
		h ^= (z as u64).wrapping_mul(P2);
		h = (h ^ (h >> 31)).wrapping_mul(P3);
		h ^ (h >> 33)
	}

	#[inline]
	fn hash_coords(seed: u64, x: i64, y: i64, z: i64) -> f64 {
		(hash_u64(seed, x, y, z) >> 11) as f64 / ((1u64 << 53) as f64) // [0.0, 1.0)
	}

/// Core Worley noise shared by the `worley` builtin and the JIT extern
/// helper below. Returns `(d1, d2, edge, hash, cell_id)`.
pub fn worley_core(seed: u64, px: f32, py: f32, pz_opt: Option<f32>) -> (f32, f32, f32, f32, i64) {
	let ix = px.floor() as i64;
	let iy = py.floor() as i64;

	let mut d1_sq = f32::INFINITY;
	let mut d2_sq = f32::INFINITY;
	let mut best_hash = 0u64;

	let mut eval_cell = |cx: i64, cy: i64, cz: i64, pz_val: Option<f32>| {
		let h_base = hash_u64(seed, cx, cy, cz);
		let jx = 0.08 + 0.84 * (hash_coords(h_base, 1, 0, 0) as f32);
		let jy = 0.08 + 0.84 * (hash_coords(h_base, 2, 0, 0) as f32);
		let dx = px - (cx as f32 + jx);
		let dy = py - (cy as f32 + jy);
		let dz = match pz_val {
			Some(pz) => {
				let jz = 0.08 + 0.84 * (hash_coords(h_base, 3, 0, 0) as f32);
				pz - (cz as f32 + jz)
			},
			None => 0.0,
		};
		let dist_sq = dx * dx + dy * dy + dz * dz;
		if dist_sq < d1_sq {
			d2_sq = d1_sq;
			d1_sq = dist_sq;
			best_hash = h_base;
		} else if dist_sq < d2_sq {
			d2_sq = dist_sq;
		}
	};

	if let Some(pz) = pz_opt {
		let iz = pz.floor() as i64;
		for dx in -1..=1 {
			for dy in -1..=1 {
				for dz in -1..=1 {
					eval_cell(ix + dx, iy + dy, iz + dz, Some(pz));
				}
			}
		}
	} else {
		for dx in -1..=1 {
			for dy in -1..=1 {
				eval_cell(ix + dx, iy + dy, 0, None);
			}
		}
	}

	let d1 = d1_sq.sqrt();
	let d2 = d2_sq.sqrt();
	let edge = d2 - d1;
	let cell_id = (best_hash & 0x7fff_ffff_ffff_ffff) as i64;
	let cell_hash = ((best_hash >> 11) as f64 / ((1u64 << 53) as f64)) as f32;
	(d1, d2, edge, cell_hash, cell_id)
}

/// C ABI entry for JIT-compiled code: `ulam_worley(seed, x, y, z, has_z, out)`
/// writes `(d1, d2, edge, hash)` to `out[0..4]` and returns the cell id.
#[unsafe(no_mangle)]
pub extern "C" fn ulam_worley(seed: u64, x: f32, y: f32, z: f32, has_z: i32, out: *mut f32) -> i64 {
	let (d1, d2, edge, hash, id) = worley_core(seed, x, y, if has_z != 0 { Some(z) } else { None });
	unsafe {
		*out = d1;
		*out.add(1) = d2;
		*out.add(2) = edge;
		*out.add(3) = hash;
	}
	id
}

/// C ABI entry for JIT-compiled code: exact Rust `f32 as i64` semantics.
#[unsafe(no_mangle)]
pub extern "C" fn ulam_float_to_int(x: f32) -> i64 { x as i64 }

fn noise_core(seed: u64, px: f32, py: f32, pz_opt: Option<f32>) -> f32 {
	#[inline]
	fn fade(t: f32) -> f32 {
		t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
	}
	#[inline]
	fn lerp_f(a: f32, b: f32, t: f32) -> f32 {
		a + t * (b - a)
	}

	let ix = px.floor() as i64;
	let iy = py.floor() as i64;
	let fx = px - ix as f32;
	let fy = py - iy as f32;
	let u = fade(fx);
	let v = fade(fy);

	if let Some(pz) = pz_opt {
		const GRADS3: [[f32; 3]; 12] = [
			[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, -1.0, 0.0],
			[1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 0.0, -1.0],
			[0.0, 1.0, 1.0], [0.0, -1.0, 1.0], [0.0, 1.0, -1.0], [0.0, -1.0, -1.0],
		];
		let grad3 = |gx: i64, gy: i64, gz: i64, dx: f32, dy: f32, dz: f32| -> f32 {
			let g = GRADS3[(hash_u64(seed, gx, gy, gz) % 12) as usize];
			g[0] * dx + g[1] * dy + g[2] * dz
		};

		let iz = pz.floor() as i64;
		let fz = pz - iz as f32;
		let w = fade(fz);

		let n000 = grad3(ix,     iy,     iz,     fx,       fy,       fz);
		let n100 = grad3(ix + 1, iy,     iz,     fx - 1.0, fy,       fz);
		let n010 = grad3(ix,     iy + 1, iz,     fx,       fy - 1.0, fz);
		let n110 = grad3(ix + 1, iy + 1, iz,     fx - 1.0, fy - 1.0, fz);
		let n001 = grad3(ix,     iy,     iz + 1, fx,       fy,       fz - 1.0);
		let n101 = grad3(ix + 1, iy,     iz + 1, fx - 1.0, fy,       fz - 1.0);
		let n011 = grad3(ix,     iy + 1, iz + 1, fx,       fy - 1.0, fz - 1.0);
		let n111 = grad3(ix + 1, iy + 1, iz + 1, fx - 1.0, fy - 1.0, fz - 1.0);

		let nx00 = lerp_f(n000, n100, u);
		let nx10 = lerp_f(n010, n110, u);
		let nx01 = lerp_f(n001, n101, u);
		let nx11 = lerp_f(n011, n111, u);
		let nxy0 = lerp_f(nx00, nx10, v);
		let nxy1 = lerp_f(nx01, nx11, v);
		lerp_f(nxy0, nxy1, w).clamp(-1.0, 1.0)
	} else {
		const S: f32 = core::f32::consts::FRAC_1_SQRT_2;
		const GRADS2: [[f32; 2]; 8] = [
			[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
			[S, S], [-S, S], [S, -S], [-S, -S],
		];
		let grad2 = |gx: i64, gy: i64, dx: f32, dy: f32| -> f32 {
			let g = GRADS2[(hash_u64(seed, gx, gy, 0) & 7) as usize];
			g[0] * dx + g[1] * dy
		};

		let n00 = grad2(ix,     iy,     fx,       fy);
		let n10 = grad2(ix + 1, iy,     fx - 1.0, fy);
		let n01 = grad2(ix,     iy + 1, fx,       fy - 1.0);
		let n11 = grad2(ix + 1, iy + 1, fx - 1.0, fy - 1.0);

		let nx0 = lerp_f(n00, n10, u);
		let nx1 = lerp_f(n01, n11, u);
		(lerp_f(nx0, nx1, v) * core::f32::consts::SQRT_2).clamp(-1.0, 1.0)
	}
}

/// C ABI entry for JIT-compiled code: `ulam_noise(seed, x, y, z, has_z)`.
#[unsafe(no_mangle)]
pub extern "C" fn ulam_noise(seed: u64, x: f32, y: f32, z: f32, has_z: i32) -> f32 {
	noise_core(seed, x, y, if has_z != 0 { Some(z) } else { None })
}

fn sdf_capsule_chain_core(p: [f32; 3], pts: &[[f32; 3]], r0: f32, r1: f32) -> f32 {
	if pts.is_empty() {
		return f32::INFINITY;
	}
	if pts.len() == 1 {
		let dx = p[0] - pts[0][0];
		let dy = p[1] - pts[0][1];
		let dz = p[2] - pts[0][2];
		return (dx * dx + dy * dy + dz * dz).sqrt() - r0;
	}
	let segs = pts.len() - 1;
	let inv_segs = 1.0 / segs as f32;
	let mut best = f32::INFINITY;
	for i in 0..segs {
		let a = pts[i];
		let b = pts[i + 1];
		let ra = r0 + (r1 - r0) * (i as f32 * inv_segs);
		let rb = r0 + (r1 - r0) * ((i + 1) as f32 * inv_segs);
		let pax = p[0] - a[0];
		let pay = p[1] - a[1];
		let paz = p[2] - a[2];
		let bax = b[0] - a[0];
		let bay = b[1] - a[1];
		let baz = b[2] - a[2];
		let denom = (bax * bax + bay * bay + baz * baz).max(1e-7);
		let h = ((pax * bax + pay * bay + paz * baz) / denom).clamp(0.0, 1.0);
		let rx = pax - bax * h;
		let ry = pay - bay * h;
		let rz = paz - baz * h;
		let d = (rx * rx + ry * ry + rz * rz).sqrt() - (ra + (rb - ra) * h);
		if d < best {
			best = d;
		}
	}
	best
}

/// C ABI entry for JIT-compiled `sdf_spline`: evaluates minimum distance to a
/// pre-sampled capsule chain `pts[0..len]` with linearly tapered radius `r0..r1`.
#[unsafe(no_mangle)]
pub extern "C" fn ulam_sdf_capsule_chain(
	px: f32,
	py: f32,
	pz: f32,
	pts: *const [f32; 3],
	len: usize,
	r0: f32,
	r1: f32,
) -> f32 {
	if pts.is_null() || len == 0 {
		return f32::INFINITY;
	}
	let slice = unsafe { std::slice::from_raw_parts(pts, len) };
	sdf_capsule_chain_core([px, py, pz], slice, r0, r1)
}

pub fn register_std_builtins<'t>(env: &mut Environment<'t>) {
	register_core_builtins(env);

	simple_register(
		env,
		"rand",
		vec![
			Parameter {
				name: nospan("seed"),
				ty: nospan(u64::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("x"),
				ty: nospan(u64::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("y"),
				ty: nospan(u64::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("z"),
				ty: nospan(u64::expected_type()),
				default: None,
			},
		],
		f32::expected_type(),
		move |_, [seed, x, y, z]: [&EvaluatedArg<'t>; 4]| {
			Ok(Value::Float(
				hash_coords(seed.as_uint()?, x.as_int()?, y.as_int()?, z.as_int()?) as f32
			))
		},
	);

	// --- Cellular / Worley Noise ---
	let worley_ret_type = Type {
		kind: TypeKind::Record(vec![
			("d1", nospan(f32::expected_type())),
			("d2", nospan(f32::expected_type())),
			("edge", nospan(f32::expected_type())),
			("hash", nospan(f32::expected_type())),
			("id", nospan(i64::expected_type())),
		]),
		alias: Some("WorleyCell"),
	};
	register(
		env,
		"worley",
		vec![
			Parameter {
				name: nospan("seed"),
				ty: nospan(u64::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("x"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("y"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("z"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
		],
		worley_ret_type,
		move |_, args: &mut Args| {
			let seed = args.get::<i64>("seed")? as u64;
			let px = args.get::<f32>("x")?;
			let py = args.get::<f32>("y")?;
			let pz_opt = args.named::<f32>("z")?;
			let (d1, d2, edge, cell_hash, cell_id) = worley_core(seed, px, py, pz_opt);

			Ok(Value::Record(Rc::new(vec![
				("d1", Value::Float(d1)),
				("d2", Value::Float(d2)),
				("edge", Value::Float(edge)),
				("hash", Value::Float(cell_hash)),
				("id", Value::Integer(cell_id)),
			])))
		},
	);

	// --- Continuous Perlin Gradient Noise ---
	register(
		env,
		"noise",
		vec![
			Parameter {
				name: nospan("seed"),
				ty: nospan(u64::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("x"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("y"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("z"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
		],
		f32::expected_type(),
		move |_, args: &mut Args| {
			let seed = args.get::<i64>("seed")? as u64;
			let px = args.get::<f32>("x")?;
			let py = args.get::<f32>("y")?;
			let pz_opt = args.named::<f32>("z")?;
			Ok(Value::Float(noise_core(seed, px, py, pz_opt)))
		},
	);

	// --- Surface operations ---
	register(
		env,
		"place",
		vec![
			Parameter {
				name: nospan("model"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("on"),
				ty: nospan(Frame::expected_type()),
				default: None,
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			Ok(Value::Surface(Rc::new(
				args.get::<Rc<Surface>>("model")?.transformed(&args.get::<Frame>("on")?.to_mat4()),
			)))
		},
	);

	register(
		env,
		"spline",
		vec![Parameter {
			name: nospan("points"),
			ty: nospan(Vec::<vec3>::expected_type()),
			default: None,
		}],
		Rc::<Spline>::expected_type(),
		|_, args: &mut Args| {
			Ok(Value::Spline(Rc::new(Spline(
				args.get::<Vec<_>>("points")?.into_iter().map(|vec3(p)| p).collect(),
			))))
		},
	);

	register(
		env,
		"eval_tangent_frame",
		vec![
			Parameter {
				name: nospan("spline"),
				ty: nospan(Rc::<Spline>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("t"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
		],
		Frame::expected_type(),
		|_, args: &mut Args| {
			let f = args.get::<Rc<Spline>>("spline")?.eval_tangent_frame(args.get("t")?);
			Ok(f.to_value())
		},
	);

	register(
		env,
		"material",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("roughness"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.6))),
			},
			Parameter {
				name: nospan("metallic"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("name"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String(String::new()))),
			},
			Parameter {
				name: nospan("alpha_cutoff"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(-1.0))),
			},
			Parameter {
				name: nospan("alpha_mode"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String(String::new()))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let roughness = args.get_or::<f32>("roughness", 0.6)?;
			let metallic = args.get_or::<f32>("metallic", 0.0)?;
			let raw_name = args.get_or::<String>("name", String::new())?;
			let name = (!raw_name.is_empty()).then_some(raw_name);
			let raw_cutoff = args.get_or::<f32>("alpha_cutoff", -1.0)?;
			let alpha_cutoff = (raw_cutoff >= 0.0).then_some(raw_cutoff);
			let raw_mode = args.get_or::<String>("alpha_mode", String::new())?;
			let alpha_mode = if raw_mode.is_empty() {
				None
			} else {
				match raw_mode.to_ascii_lowercase().as_str() {
					"opaque" => Some(AlphaMode::Opaque),
					"mask" => Some(AlphaMode::Mask),
					"blend" => Some(AlphaMode::Blend),
					_ => {
						return Err(TypeError::Mismatch {
							expected: Spanned::new(
								Type {
									kind: TypeKind::String,
									alias: Some("alpha_mode (\"opaque\" | \"mask\" | \"blend\")"),
								},
								args.call_span,
							),
							actual: Spanned::new(Type::anonymous(TypeKind::String), args.call_span),
						});
					},
				}
			};
			Ok(Value::Surface(Rc::new(surface.with_material(
				roughness,
				metallic,
				name,
				alpha_cutoff,
				alpha_mode,
			))))
		},
	);

	register(
		env,
		"eval_frame",
		vec![
			Parameter {
				name: nospan("spline"),
				ty: nospan(Rc::<Spline>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("t"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
		],
		Frame::expected_type(),
		|_, args: &mut Args| {
			let spline = args.get::<Rc<Spline>>("spline")?;
			let t = args.get::<f32>("t")?;
			Ok(spline.eval_frame(t).to_value())
		},
	);

	register(
		env,
		"snap_to",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("point"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
		],
		Frame::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let vec3(point) = args.get::<vec3>("point")?;
			Ok(surface.snap_to(point).to_value())
		},
	);

	register(
		env,
		"blend_seam",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("base"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("radius"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(0.08))),
			},
			Parameter {
				name: nospan("flare"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(0.025))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let base = args.get::<Rc<Surface>>("base")?;
			let radius = args.get::<f32>("radius")?;
			let flare = args.get::<f32>("flare")?;
			Ok(Value::Surface(Rc::new(surface.blend_seam(&base, radius, flare))))
		},
	);

	register(
		env,
		"transfer_normals",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("base"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("weight"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(1.0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let base = args.get::<Rc<Surface>>("base")?;
			let weight = args.get_or::<f32>("weight", 1.0)?;
			Ok(Value::Surface(Rc::new(surface.transfer_normals(&base, weight))))
		},
	);

	register(
		env,
		"skin",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("joints"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(
					TypeKind::Record(vec![
						("name", nospan(Type::anonymous(TypeKind::String))),
						("parent", nospan(Type::anonymous(TypeKind::Integer))),
						("position", nospan(vec3::expected_type())),
						("radius", nospan(Type::anonymous(TypeKind::Float))),
					]),
				)))))),
				default: None,
			},
			Parameter {
				name: nospan("sharpness"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(4.0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let raw_joints = args.get::<Vec<Value>>("joints")?;
			let sharpness = args.get_or::<f32>("sharpness", 4.0)?;
			let mut joints = Vec::with_capacity(raw_joints.len());
			for item in &raw_joints {
				let Value::Record(fields) = item else {
					return Err(TypeError::Mismatch {
						expected: nospan(Type::anonymous(TypeKind::String)),
						actual: Spanned::new(item.type_of(), args.call_span),
					});
				};
				let name = extract::<String>(fields, "name", args.call_span)?;
				let parent = extract::<i64>(fields, "parent", args.call_span)? as i32;
				let vec3(position) = extract::<vec3>(fields, "position", args.call_span)?;
				let radius = extract::<f32>(fields, "radius", args.call_span)?;
				joints.push(crate::surface::JointDef {
					name,
					parent,
					position,
					radius,
				});
			}
			Ok(Value::Surface(Rc::new(surface.skin(&joints, sharpness))))
		},
	);

	register(
		env,
		"bounds",
		vec![Parameter {
			name: nospan("surface"),
			ty: nospan(Rc::<Surface>::expected_type()),
			default: None,
		}],
		Type::anonymous(TypeKind::Record(vec![
			("min", nospan(vec3::expected_type())),
			("max", nospan(vec3::expected_type())),
			("center", nospan(vec3::expected_type())),
			("size", nospan(vec3::expected_type())),
		])),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let (min, max) = surface.bounds();
			let center = [
				0.5 * (min[0] + max[0]),
				0.5 * (min[1] + max[1]),
				0.5 * (min[2] + max[2]),
			];
			let size = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
			let mk_v3 = |v: [f32; 3]| {
				Value::Record(Rc::new(vec![
					("x", Value::Float(v[0])),
					("y", Value::Float(v[1])),
					("z", Value::Float(v[2])),
				]))
			};
			Ok(Value::Record(Rc::new(vec![
				("min", mk_v3(min)),
				("max", mk_v3(max)),
				("center", mk_v3(center)),
				("size", mk_v3(size)),
			])))
		},
	);

	register(
		env,
		"combine",
		vec![Parameter {
			name: nospan("surfaces"),
			ty: nospan(Vec::<Rc<Surface>>::expected_type()),
			default: None,
		}],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let combined = Surface::combine(args.get::<Vec<Rc<Surface>>>("surfaces")?.iter().map(|v| v.as_ref()));
			//println!("Combined sub-meshes into {} vertices, {} triangles", combined.positions.len(), combined.indices.len());
			Ok(Value::Surface(Rc::new(combined)))
		},
	);

	register(
		env,
		"gridmesh",
		vec![
			Parameter {
				name: nospan("res_u"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(4))),
			},
			Parameter {
				name: nospan("res_v"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(4))),
			},
			Parameter {
				name: nospan("eval_point"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(f32::expected_type()), nospan(f32::expected_type())],
						return_type: Box::new(nospan(f32::expected_type())),
					},
					alias: None,
				}),
				default: None,
			},
			Parameter {
				name: nospan("tex_res"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|env, args: &mut Args| {
			let res_u = args.get_or("res_u", 4)?;
			let res_v = args.get_or("res_v", 4)?;
			let eval_point = args.get::<Value>("eval_point")?;
			let tex_res = args.get_or("tex_res", 0usize)?;
			let mut positions = Vec::new();
			let mut normals: Vec<[f32; 3]> = Vec::new();
			let mut has_normal = false;
			let mut colors = Vec::new();
			let mut uvs = Vec::new();
			let mut biome_weights: Vec<f32> = Vec::new();
			let mut has_biome_weight = false;
			let mut vert_joints: Vec<[u16; 4]> = Vec::new();
			let mut vert_weights: Vec<[f32; 4]> = Vec::new();
			let mut has_skin = false;
			let mut grid_idx = vec![vec![0u32; res_v + 1]; res_u + 1];

			let eps_sq = 1e-8;
			let span = args.call_span;

			struct EvalSample {
				pos: vec3,
				col: rgb3,
				normal: Option<vec3>,
				biome_weight: Option<f32>,
				alpha: Option<f32>,
				bump: Option<f32>,
				roughness: Option<f32>,
				metallic: Option<f32>,
				skin: Option<([u16; 4], [f32; 4])>,
			}

			struct GridmeshJit {
				closure: crate::eval::jit::CompiledClosure,
				u_slot: usize,
				v_slot: usize,
				max_slots: usize,
				pos_slots: [usize; 3],
				col_slots: [usize; 3],
				norm_slots: Option<[usize; 3]>,
				bw_slot: Option<usize>,
				alpha_slot: Option<usize>,
				bump_slot: Option<usize>,
				roughness_slot: Option<usize>,
				metallic_slot: Option<usize>,
				joint_slot: Option<usize>,
				joints_slots: Option<[usize; 4]>,
				weights_slots: Option<[usize; 4]>,
			}

			impl GridmeshJit {
				fn new(callee: &Value<'_>) -> Option<Self> {
					let closure = crate::eval::jit::compile_closure(callee)?;
					if closure.input_slots() != 2 {
						return None;
					}
					let out_slots = closure.float_output_slots()?;
					let max_slots = out_slots.max(4);
					if max_slots > 64 {
						return None;
					}
					let norm_slots = match (
						closure.ret_record_float_slot("normal", Some("x")),
						closure.ret_record_float_slot("normal", Some("y")),
						closure.ret_record_float_slot("normal", Some("z")),
					) {
						(Some(nx), Some(ny), Some(nz)) => Some([nx, ny, nz]),
						_ => None,
					};
					let joints_slots = match (
						closure.ret_record_int_slot("joints", Some("j0")),
						closure.ret_record_int_slot("joints", Some("j1")),
						closure.ret_record_int_slot("joints", Some("j2")),
						closure.ret_record_int_slot("joints", Some("j3")),
					) {
						(Some(a), Some(b), Some(c), Some(d)) => Some([a, b, c, d]),
						_ => None,
					};
					let weights_slots = match (
						closure.ret_record_float_slot("weights", Some("w0")),
						closure.ret_record_float_slot("weights", Some("w1")),
						closure.ret_record_float_slot("weights", Some("w2")),
						closure.ret_record_float_slot("weights", Some("w3")),
					) {
						(Some(a), Some(b), Some(c), Some(d)) => Some([a, b, c, d]),
						_ => None,
					};
					Some(Self {
						u_slot: closure.param_float_slot("u")?,
						v_slot: closure.param_float_slot("v")?,
						max_slots,
						pos_slots: [
							closure.ret_record_float_slot("position", Some("x"))?,
							closure.ret_record_float_slot("position", Some("y"))?,
							closure.ret_record_float_slot("position", Some("z"))?,
						],
						col_slots: [
							closure.ret_record_float_slot("color", Some("r"))?,
							closure.ret_record_float_slot("color", Some("g"))?,
							closure.ret_record_float_slot("color", Some("b"))?,
						],
						norm_slots,
						bw_slot: closure.ret_record_float_slot("biome_weight", None),
						alpha_slot: closure.ret_record_float_slot("alpha", None),
						bump_slot: closure.ret_record_float_slot("bump", None),
						roughness_slot: closure.ret_record_float_slot("roughness", None),
						metallic_slot: closure.ret_record_float_slot("metallic", None),
						joint_slot: closure.ret_record_int_slot("joint", None),
						joints_slots,
						weights_slots,
						closure,
					})
				}

				#[inline]
				fn eval(&self, u: f32, v: f32) -> EvalSample {
					let mut buf = [0u64; 64];
					let slots = &mut buf[..self.max_slots];
					slots[self.u_slot] = u.to_bits() as u64;
					slots[self.v_slot] = v.to_bits() as u64;
					self.closure.call_raw(slots);
					let f = |slot: usize| f32::from_bits(slots[slot] as u32);
					let iv = |slot: usize| slots[slot] as i64;
					let skin = if let (Some(js), Some(ws)) = (self.joints_slots, self.weights_slots) {
						Some((
							[iv(js[0]).max(0) as u16, iv(js[1]).max(0) as u16, iv(js[2]).max(0) as u16, iv(js[3]).max(0) as u16],
							[f(ws[0]), f(ws[1]), f(ws[2]), f(ws[3])],
						))
					} else if let Some(j) = self.joint_slot {
						Some(([iv(j).max(0) as u16, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]))
					} else {
						None
					};
					EvalSample {
						pos: vec3([f(self.pos_slots[0]), f(self.pos_slots[1]), f(self.pos_slots[2])]),
						col: rgb3([f(self.col_slots[0]), f(self.col_slots[1]), f(self.col_slots[2])]),
						normal: self.norm_slots.map(|s| vec3([f(s[0]), f(s[1]), f(s[2])])),
						biome_weight: self.bw_slot.map(f),
						alpha: self.alpha_slot.map(f),
						bump: self.bump_slot.map(f),
						roughness: self.roughness_slot.map(f),
						metallic: self.metallic_slot.map(f),
						skin,
					}
				}
			}

			let jit_eval = GridmeshJit::new(&eval_point);

			let eval_uv = |env: &mut Environment<'t>, u: f32, v: f32| -> Result<'t, EvalSample> {
				let p = env.invoke_callable(
					Spanned::new(eval_point.clone(), span),
					&[
						EvaluatedArg {
							name: Some(Spanned::new("u", span)),
							value: Spanned::new(Value::Float(u), span),
							span,
						},
						EvaluatedArg {
							name: Some(Spanned::new("v", span)),
							value: Spanned::new(Value::Float(v), span),
							span,
						},
					],
					span,
				)?;
				let Value::Record(ref p) = p else {
					return Err(TypeError::Mismatch {
						expected: Spanned::new(
							Type {
								kind: TypeKind::Record(vec![
									("position", Spanned::new(vec3::expected_type(), Span::default())),
									("color", Spanned::new(rgb3::expected_type(), Span::default())),
								]),
								alias: Some("vertex"),
							},
							Span::default(),
						),
						actual: Spanned::new(p.type_of(), Span::default()),
					});
				};
				let opt_f32 = |field: &str| -> Result<'t, Option<f32>> {
					p.iter()
						.find(|(k, _)| *k == field)
						.map(|(_, v)| f32::from_value(v, span))
						.transpose()
				};
				let opt_vec3 = |field: &str| -> Result<'t, Option<vec3>> {
					p.iter()
						.find(|(k, _)| *k == field)
						.map(|(_, v)| vec3::from_value(v, span))
						.transpose()
				};
				let opt_skin = || -> Result<'t, Option<([u16; 4], [f32; 4])>> {
					if let (Some((_, jv)), Some((_, wv))) = (
						p.iter().find(|(k, _)| *k == "joints"),
						p.iter().find(|(k, _)| *k == "weights"),
					) {
						let (Value::Record(jf), Value::Record(wf)) = (jv, wv) else {
							return Err(TypeError::Mismatch {
								expected: nospan(Type::anonymous(TypeKind::Integer)),
								actual: Spanned::new(jv.type_of(), span),
							});
						};
						let js = [
							extract::<i64>(jf, "j0", span)?.max(0) as u16,
							extract::<i64>(jf, "j1", span)?.max(0) as u16,
							extract::<i64>(jf, "j2", span)?.max(0) as u16,
							extract::<i64>(jf, "j3", span)?.max(0) as u16,
						];
						let ws = [
							extract::<f32>(wf, "w0", span)?,
							extract::<f32>(wf, "w1", span)?,
							extract::<f32>(wf, "w2", span)?,
							extract::<f32>(wf, "w3", span)?,
						];
						Ok(Some((js, ws)))
					} else if let Some((_, jv)) = p.iter().find(|(k, _)| *k == "joint") {
						let j = i64::from_value(jv, span)?.max(0) as u16;
						Ok(Some(([j, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])))
					} else {
						Ok(None)
					}
				};
				Ok(EvalSample {
					pos: extract::<vec3>(p, "position", span)?,
					col: extract::<rgb3>(p, "color", span)?,
					normal: opt_vec3("normal")?,
					biome_weight: opt_f32("biome_weight")?,
					alpha: opt_f32("alpha")?,
					bump: opt_f32("bump")?,
					roughness: opt_f32("roughness")?,
					metallic: opt_f32("metallic")?,
					skin: opt_skin()?,
				})
			};

			let grid_samples: Option<Vec<EvalSample>> = jit_eval.as_ref().map(|jit| {
				use rayon::prelude::*;
				let stride = res_v + 1;
				let total = (res_u + 1) * stride;
				(0..total)
					.into_par_iter()
					.map(|idx| {
						let i = idx / stride;
						let j = idx % stride;
						jit.eval(i as f32 / res_u as f32, j as f32 / res_v as f32)
					})
					.collect()
			});

			for i in 0..=res_u {
				let u = i as f32 / res_u as f32;
				let mut row_anchor: Option<(u32, [f32; 3])> = None;

				for j in 0..=res_v {
					let v = j as f32 / res_v as f32;
					let sample = match &grid_samples {
						Some(samples) => &samples[i * (res_v + 1) + j],
						None => &eval_uv(env, u, v)?,
					};
					let vec3(position) = sample.pos;
					let rgb3(color) = sample.col;
					let bw = sample.biome_weight;

					// Detect collapsed edges (e.g. apex tip at u=1.0 or base at u=0.0)
					let mut deduplicated_id = None;
					if let Some((anchor_id, anchor_pt)) = row_anchor {
						let dx = position[0] - anchor_pt[0];
						let dy = position[1] - anchor_pt[1];
						let dz = position[2] - anchor_pt[2];
						if (dx * dx + dy * dy + dz * dz) < eps_sq {
							deduplicated_id = Some(anchor_id);
						}
					}

					let v_id = match deduplicated_id {
						Some(id) => id,
						None => {
							let new_id = positions.len() as u32;
							positions.push(position);
							if let Some(vec3(n)) = sample.normal {
								if !has_normal {
									has_normal = true;
									normals.resize(positions.len() - 1, [0.0, 1.0, 0.0]);
								}
								let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
								normals.push(if len > 1e-8 {
									[n[0] / len, n[1] / len, n[2] / len]
								} else {
									[0.0, 1.0, 0.0]
								});
							} else if has_normal {
								normals.push([0.0, 1.0, 0.0]);
							}
							if let Some((js, ws)) = sample.skin {
								if !has_skin {
									has_skin = true;
									vert_joints.resize(positions.len() - 1, [0, 0, 0, 0]);
									vert_weights.resize(positions.len() - 1, [1.0, 0.0, 0.0, 0.0]);
								}
								vert_joints.push(js);
								vert_weights.push(ws);
							} else if has_skin {
								vert_joints.push([0, 0, 0, 0]);
								vert_weights.push([1.0, 0.0, 0.0, 0.0]);
							}
							if tex_res == 0 {
								colors.push(color);
								if let Some(w) = bw {
									if !has_biome_weight {
										has_biome_weight = true;
										biome_weights.resize(positions.len() - 1, 0.0);
									}
									biome_weights.push(w.clamp(0.0, 1.0));
								} else if has_biome_weight {
									biome_weights.push(0.0);
								}
							} else {
								uvs.push([u, v]);
							}
							if row_anchor.is_none() {
								row_anchor = Some((new_id, position));
							}
							new_id
						},
					};

					grid_idx[i][j] = v_id;
				}
			}

			// 2. Triangulate cells using shortest-diagonal Delaunay split and fan collapse
			let mut indices: Vec<[u32; 3]> = Vec::new();

			for i in 0..res_u {
				for j in 0..res_v {
					let v00 = grid_idx[i][j];
					let v10 = grid_idx[i + 1][j];
					let v11 = grid_idx[i + 1][j + 1];
					let v01 = grid_idx[i][j + 1];

					// Case A: Tip collapsed (top edge is a single point)
					if v10 == v11 {
						if v00 != v10 && v01 != v10 && v00 != v01 {
							indices.push([v00, v10, v01]);
						}
						continue;
					}

					// Case B: Base collapsed (bottom edge is a single point)
					if v00 == v01 {
						if v00 != v10 && v00 != v11 && v10 != v11 {
							indices.push([v00, v10, v11]);
						}
						continue;
					}

					// Case C: Standard quad cell -> choose diagonal minimizing 3D chord length
					let p00 = positions[v00 as usize];
					let p10 = positions[v10 as usize];
					let p11 = positions[v11 as usize];
					let p01 = positions[v01 as usize];

					let dist_diag1_sq = {
						let dx = p00[0] - p11[0];
						let dy = p00[1] - p11[1];
						let dz = p00[2] - p11[2];
						dx * dx + dy * dy + dz * dz
					};

					let dist_diag2_sq = {
						let dx = p10[0] - p01[0];
						let dy = p10[1] - p01[1];
						let dz = p10[2] - p01[2];
						dx * dx + dy * dy + dz * dz
					};

					if dist_diag1_sq <= dist_diag2_sq {
						// Split (v00 -> v11): creates triangles (v00, v10, v11) and (v00, v11, v01)
						indices.push([v00, v10, v11]);
						indices.push([v00, v11, v01]);
					} else {
						// Split (v10 -> v01): creates triangles (v00, v10, v01) and (v10, v11, v01)
						indices.push([v00, v10, v01]);
						indices.push([v10, v11, v01]);
					}
				}
			}

			//println!("GridMesh generated: {} vertices, {} triangles", positions.len(), indices.len());
			if tex_res > 0 {
				let w = tex_res as u32;
				let h = tex_res as u32;
				let texel_count = tex_res * tex_res;
				let mut rgb = Vec::with_capacity(texel_count * 3);
				let mut alpha_buf = Vec::new();
				let mut has_alpha = false;
				let mut bump_buf = Vec::new();
				let mut has_bump = false;
				let mut mr_buf = Vec::new();
				let mut has_mr = false;
				let mut mask = Vec::new();
				let mut has_mask = false;
				let linear_to_srgb_u8 = |c: f32| -> u8 {
					let c = c.clamp(0.0, 1.0);
					let s = if c <= 0.0031308 {
						12.92 * c
					} else {
						1.055 * c.powf(1.0 / 2.4) - 0.055
					};
					(s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
				};
				let norm_u8 = |x: f32| -> u8 { (x.clamp(0.0, 1.0) * 255.0 + 0.5).clamp(0.0, 255.0) as u8 };

				let tex_samples: Option<Vec<EvalSample>> = jit_eval.as_ref().map(|jit| {
					use rayon::prelude::*;
					(0..texel_count)
						.into_par_iter()
						.map(|idx| {
							let py = idx / tex_res;
							let px = idx % tex_res;
							let u = (px as f32 + 0.5) / tex_res as f32;
							let v = (py as f32 + 0.5) / tex_res as f32;
							jit.eval(u, v)
						})
						.collect()
				});

				// Row 0 = top of image (v = 0 in glTF UV space)
				for py in 0..tex_res {
					let v = (py as f32 + 0.5) / tex_res as f32;
					for px in 0..tex_res {
						let u = (px as f32 + 0.5) / tex_res as f32;
						let idx = py * tex_res + px;
						let sample = match &tex_samples {
							Some(samples) => &samples[idx],
							None => &eval_uv(env, u, v)?,
						};
						let rgb3(color) = sample.col;
						rgb.push(linear_to_srgb_u8(color[0]));
						rgb.push(linear_to_srgb_u8(color[1]));
						rgb.push(linear_to_srgb_u8(color[2]));
						if let Some(a) = sample.alpha {
							if !has_alpha {
								has_alpha = true;
								alpha_buf.resize(idx, 255);
							}
							alpha_buf.push(norm_u8(a));
						} else if has_alpha {
							alpha_buf.push(255);
						}

						if let Some(b) = sample.bump {
							if !has_bump {
								has_bump = true;
								bump_buf.resize(idx, 0.0);
							}
							bump_buf.push(b);
						} else if has_bump {
							bump_buf.push(0.0);
						}

						if sample.roughness.is_some() || sample.metallic.is_some() {
							if !has_mr {
								has_mr = true;
								mr_buf.resize(idx * 3, 0);
								for k in 0..idx {
									mr_buf[k * 3 + 1] = 153; // default roughness 0.6
								}
							}
							mr_buf.push(0);
							mr_buf.push(norm_u8(sample.roughness.unwrap_or(0.6)));
							mr_buf.push(norm_u8(sample.metallic.unwrap_or(0.0)));
						} else if has_mr {
							mr_buf.push(0);
							mr_buf.push(153);
							mr_buf.push(0);
						}

						if let Some(bw_val) = sample.biome_weight {
							if !has_mask {
								has_mask = true;
								mask.resize(idx, 0);
							}
							mask.push(norm_u8(bw_val));
						} else if has_mask {
							mask.push(0);
						}
					}
				}

				let normal_rgb = if has_bump && tex_res >= 2 {
					let mut n_rgb = Vec::with_capacity(texel_count * 3);
					let scale = tex_res as f32 * 0.5;
					for py in 0..tex_res {
						let y0 = py.saturating_sub(1);
						let y1 = (py + 1).min(tex_res - 1);
						let dy_span = if py == 0 || py == tex_res - 1 { 1.0 } else { 2.0 };
						for px in 0..tex_res {
							let x0 = px.saturating_sub(1);
							let x1 = (px + 1).min(tex_res - 1);
							let dx_span = if px == 0 || px == tex_res - 1 { 1.0 } else { 2.0 };
							let dh_du = (bump_buf[py * tex_res + x1] - bump_buf[py * tex_res + x0]) * (scale * 2.0 / dx_span);
							let dh_dv = (bump_buf[y1 * tex_res + px] - bump_buf[y0 * tex_res + px]) * (scale * 2.0 / dy_span);
							let nx = -dh_du;
							let ny = -dh_dv;
							let nz = 1.0f32;
							let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
							n_rgb.push(norm_u8(nx * inv_len * 0.5 + 0.5));
							n_rgb.push(norm_u8(ny * inv_len * 0.5 + 0.5));
							n_rgb.push(norm_u8(nz * inv_len * 0.5 + 0.5));
						}
					}
					Some(n_rgb)
				} else {
					None
				};

				let tex = Rc::new(TextureData {
					width: w,
					height: h,
					rgb,
					alpha: if has_alpha { Some(alpha_buf) } else { None },
					normal_rgb,
					metallic_roughness_rgb: if has_mr { Some(mr_buf) } else { None },
					biome_mask: if has_mask { Some(mask) } else { None },
				});
				let mut surf = Surface::from_textured_mesh(positions, uvs, indices, tex);
				if has_normal {
					surf.submeshes[0].normals = normals;
				}
				if has_skin {
					surf.submeshes[0].joints = vert_joints;
					surf.submeshes[0].weights = vert_weights;
				}
				Ok(Value::Surface(Rc::new(surf)))
			} else {
				let mut surf = Surface::from_mesh_with_biome(
					positions,
					colors,
					biome_weights,
					indices,
				);
				if has_normal {
					surf.submeshes[0].normals = normals;
				}
				if has_skin {
					surf.submeshes[0].joints = vert_joints;
					surf.submeshes[0].weights = vert_weights;
				}
				Ok(Value::Surface(Rc::new(surf)))
			}
		},
	);

#[derive(Clone, Copy)]
enum SdfResArg {
	Isotropic(usize),
	Anisotropic([usize; 3]),
}

fn parse_res_axis<'t>(val: &Value<'t>, span: Span) -> Result<'t, usize> {
	match val {
		Value::Integer(i) if *i >= 0 => Ok(*i as usize),
		Value::Float(f) if f.is_finite() && *f >= 0.0 => Ok(f.round() as usize),
		other => Err(TypeError::Mismatch {
			expected: nospan(usize::expected_type()),
			actual: Spanned::new(other.type_of(), span),
		}),
	}
}

impl<'t> FromValue<'t> for SdfResArg {
	fn expected_type() -> Type<'t> {
		Type {
			kind: TypeKind::Integer,
			alias: Some("int | (x, y, z)"),
		}
	}

	fn from_value(value: &Value<'t>, span: Span) -> Result<'t, Self> {
		match value {
			Value::Integer(i) if *i >= 0 => Ok(Self::Isotropic(*i as usize)),
			Value::Record(fields) if ["x", "y", "z"].iter().all(|k| get(fields, k).is_some()) => {
				let rx = parse_res_axis(get(fields, "x").unwrap(), span)?;
				let ry = parse_res_axis(get(fields, "y").unwrap(), span)?;
				let rz = parse_res_axis(get(fields, "z").unwrap(), span)?;
				Ok(Self::Anisotropic([rx, ry, rz]))
			}
			other => Err(TypeError::Mismatch {
				expected: nospan(Self::expected_type()),
				actual: Spanned::new(other.type_of(), span),
			}),
		}
	}
}

	register(
		env,
		"sdf_mesh",
		vec![
			Parameter {
				name: nospan("min"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("max"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("res"),
				ty: nospan(SdfResArg::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(64))),
			},
			Parameter {
				name: nospan("eval_sdf"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(vec3::expected_type())],
						return_type: Box::new(nospan(f32::expected_type())),
					},
					alias: None,
				}),
				default: None,
			},
			Parameter {
				name: nospan("shade"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(vec3::expected_type()), nospan(vec3::expected_type())],
						return_type: Box::new(nospan(rgb3::expected_type())),
					},
					alias: None,
				}),
				default: None,
			},
			Parameter {
				name: nospan("res_x"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("res_y"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("res_z"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("refine"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Type::anonymous(TypeKind::Record(vec![
						("min", nospan(vec3::expected_type())),
						("max", nospan(vec3::expected_type())),
						("scale", nospan(usize::expected_type())),
					])),
				))))),
				default: Some(nospan(crate::ast::Expr::List(vec![]))),
			},
		],
		Rc::<Surface>::expected_type(),
		|env, args: &mut Args| {
			let vec3(min) = args.get::<vec3>("min")?;
			let vec3(max) = args.get::<vec3>("max")?;
			let res_arg = args.get_or("res", SdfResArg::Isotropic(64))?;
			let eval_sdf = args.get::<Value>("eval_sdf")?;
			let shade = args.get::<Value>("shade")?;
			let res_x = args.named::<usize>("res_x")?;
			let res_y = args.named::<usize>("res_y")?;
			let res_z = args.named::<usize>("res_z")?;
			let refine_vals = args.get_or("refine", Vec::<Value>::new())?;
			let span = args.call_span;

			let mut refine_boxes = Vec::with_capacity(refine_vals.len());
			let refine_record_ty = Type::anonymous(TypeKind::Record(vec![
				("min", nospan(vec3::expected_type())),
				("max", nospan(vec3::expected_type())),
				("scale", nospan(usize::expected_type())),
			]));
			for rv in &refine_vals {
				match rv {
					Value::Record(fields) => {
						let available: Vec<&'t str> = fields.iter().map(|(k, _)| *k).collect();
						let min_v = fields.iter().find(|(k, _)| *k == "min").map(|(_, v)| v).ok_or_else(|| {
							TypeError::MissingField {
								field_name: "min",
								available: available.clone(),
								similar: None,
								base_span: span,
								field_span: span,
							}
						})?;
						let max_v = fields.iter().find(|(k, _)| *k == "max").map(|(_, v)| v).ok_or_else(|| {
							TypeError::MissingField {
								field_name: "max",
								available: available.clone(),
								similar: None,
								base_span: span,
								field_span: span,
							}
						})?;
						let scale_v = fields.iter().find(|(k, _)| *k == "scale").map(|(_, v)| v);
						let vec3(r_min) = vec3::from_value(min_v, span)?;
						let vec3(r_max) = vec3::from_value(max_v, span)?;
						let scale = match scale_v {
							Some(sv) => usize::from_value(sv, span)?,
							None => 2,
						};
						refine_boxes.push(crate::sdf::SdfRefineBox {
							min: r_min,
							max: r_max,
							scale,
						});
					}
					other => {
						return Err(TypeError::Mismatch {
							expected: nospan(refine_record_ty.clone()),
							actual: Spanned::new(other.type_of(), span),
						});
					}
				}
			}

			let mut res_counts = match res_arg {
				SdfResArg::Isotropic(r) => crate::sdf::isotropic_grid_resolution(min, max, r),
				SdfResArg::Anisotropic(counts) => counts,
			};
			if let Some(rx) = res_x {
				res_counts[0] = rx;
			}
			if let Some(ry) = res_y {
				res_counts[1] = ry;
			}
			if let Some(rz) = res_z {
				res_counts[2] = rz;
			}

			let region_grid = crate::eval::interval::compile_sdf_regions(&eval_sdf, min, max, res_counts);
			let compiled_sdf = if region_grid.is_none() {
				crate::eval::jit::compile_closure(&eval_sdf)
			} else {
				None
			};
			let jit_sdf = match region_grid.as_ref() {
				Some(reg) => crate::sdf::SdfJit::with_regions(reg),
				None => compiled_sdf.as_ref().and_then(crate::sdf::SdfJit::new),
			};
			let mut eval_error: Option<TypeError<'t>> = None;

			let mesh = crate::sdf::extract_dual_contouring_refined(
				min,
				max,
				res_counts,
				&refine_boxes,
				jit_sdf.as_ref(),
				|p| {
				if eval_error.is_some() {
					return 1.0;
				}
				let pos_val = Value::Record(Rc::new(vec![
					("x", Value::Float(p[0])),
					("y", Value::Float(p[1])),
					("z", Value::Float(p[2])),
				]));
				match env.invoke_callable(
					Spanned::new(eval_sdf.clone(), span),
					&[EvaluatedArg {
						name: None,
						value: Spanned::new(pos_val, span),
						span,
					}],
					span,
				) {
					Ok(val) => match f32::from_value(&val, span) {
						Ok(d) => d,
						Err(err) => {
							eval_error = Some(err);
							1.0
						}
					},
					Err(err) => {
						eval_error = Some(err);
						1.0
					}
				}
			});
			if let Some(err) = eval_error {
				return Err(err);
			}

			let mut positions = mesh.positions;
			let mut normals: Vec<[f32; 3]> = Vec::new();
			let mut has_custom_normals = false;
			let mut vert_joints: Vec<[u16; 4]> = Vec::new();
			let mut vert_weights: Vec<[f32; 4]> = Vec::new();
			let mut has_skin = false;
			let mut colors = Vec::with_capacity(positions.len());
			let mut roughnesses: Vec<f32> = Vec::with_capacity(positions.len());
			let mut metallics: Vec<f32> = Vec::with_capacity(positions.len());
			let mut has_pbr_attrs = false;

			for (i, (&pos, &norm)) in positions.clone().iter().zip(mesh.normals.iter()).enumerate() {
				let pos_val = Value::Record(Rc::new(vec![
					("x", Value::Float(pos[0])),
					("y", Value::Float(pos[1])),
					("z", Value::Float(pos[2])),
				]));
				let norm_val = Value::Record(Rc::new(vec![
					("x", Value::Float(norm[0])),
					("y", Value::Float(norm[1])),
					("z", Value::Float(norm[2])),
				]));
				let shaded = env.invoke_callable(
					Spanned::new(shade.clone(), span),
					&[
						EvaluatedArg {
							name: None,
							value: Spanned::new(pos_val, span),
							span,
						},
						EvaluatedArg {
							name: None,
							value: Spanned::new(norm_val, span),
							span,
						},
					],
					span,
				)?;
				let mut v_rough = 0.6f32;
				let mut v_metal = 0.0f32;
				let col = match shaded {
					Value::Record(ref fields) => {
						if let Some((_, pos_override)) = fields.iter().find(|(k, _)| *k == "position") {
							let vec3(new_p) = vec3::from_value(pos_override, span)?;
							positions[i] = new_p;
						}
						if let Some((_, norm_override)) = fields.iter().find(|(k, _)| *k == "normal") {
							let vec3(new_n) = vec3::from_value(norm_override, span)?;
							if !has_custom_normals {
								has_custom_normals = true;
								normals.extend_from_slice(&mesh.normals[..i]);
							}
							let len = (new_n[0] * new_n[0] + new_n[1] * new_n[1] + new_n[2] * new_n[2]).sqrt();
							normals.push(if len > 1e-8 {
								[new_n[0] / len, new_n[1] / len, new_n[2] / len]
							} else {
								norm
							});
						} else if has_custom_normals {
							normals.push(norm);
						}
						if let (Some((_, jv)), Some((_, wv))) = (
							fields.iter().find(|(k, _)| *k == "joints"),
							fields.iter().find(|(k, _)| *k == "weights"),
						) {
							let (Value::Record(jf), Value::Record(wf)) = (jv, wv) else {
								return Err(TypeError::Mismatch {
									expected: nospan(Type::anonymous(TypeKind::Integer)),
									actual: Spanned::new(jv.type_of(), span),
								});
							};
							if !has_skin {
								has_skin = true;
								vert_joints.resize(i, [0, 0, 0, 0]);
								vert_weights.resize(i, [1.0, 0.0, 0.0, 0.0]);
							}
							vert_joints.push([
								extract::<i64>(jf, "j0", span)?.max(0) as u16,
								extract::<i64>(jf, "j1", span)?.max(0) as u16,
								extract::<i64>(jf, "j2", span)?.max(0) as u16,
								extract::<i64>(jf, "j3", span)?.max(0) as u16,
							]);
							vert_weights.push([
								extract::<f32>(wf, "w0", span)?,
								extract::<f32>(wf, "w1", span)?,
								extract::<f32>(wf, "w2", span)?,
								extract::<f32>(wf, "w3", span)?,
							]);
						} else if let Some((_, jv)) = fields.iter().find(|(k, _)| *k == "joint") {
							let j = i64::from_value(jv, span)?.max(0) as u16;
							if !has_skin {
								has_skin = true;
								vert_joints.resize(i, [0, 0, 0, 0]);
								vert_weights.resize(i, [1.0, 0.0, 0.0, 0.0]);
							}
							vert_joints.push([j, 0, 0, 0]);
							vert_weights.push([1.0, 0.0, 0.0, 0.0]);
						} else if has_skin {
							vert_joints.push([0, 0, 0, 0]);
							vert_weights.push([1.0, 0.0, 0.0, 0.0]);
						}
						if let Some((_, r_val)) = fields.iter().find(|(k, _)| *k == "roughness") {
							v_rough = f32::from_value(r_val, span)?.clamp(0.0, 1.0);
							has_pbr_attrs = true;
						}
						if let Some((_, m_val)) = fields.iter().find(|(k, _)| *k == "metallic") {
							v_metal = f32::from_value(m_val, span)?.clamp(0.0, 1.0);
							has_pbr_attrs = true;
						}
						if let Some((_, col_val)) = fields.iter().find(|(k, _)| *k == "color") {
							let rgb3(c) = rgb3::from_value(col_val, span)?;
							c
						} else {
							let rgb3(c) = rgb3::from_value(&shaded, span)?;
							c
						}
					}
					_ => return Err(TypeError::Mismatch {
						expected: nospan(rgb3::expected_type()),
						actual: Spanned::new(shaded.type_of(), span),
					}),
				};
				colors.push(col);
				roughnesses.push(v_rough);
				metallics.push(v_metal);
			}

			let (uvs, texture) = if has_pbr_attrs {
				const LUT_SIZE: usize = 32;
				let mut mr_rgb = Vec::with_capacity(LUT_SIZE * LUT_SIZE * 3);
				for iy in 0..LUT_SIZE {
					let m_byte = ((iy as f32 / (LUT_SIZE - 1) as f32) * 255.0).round() as u8;
					for ix in 0..LUT_SIZE {
						let r_byte = ((ix as f32 / (LUT_SIZE - 1) as f32) * 255.0).round() as u8;
						mr_rgb.push(0);
						mr_rgb.push(r_byte);
						mr_rgb.push(m_byte);
					}
				}
				let uvs = roughnesses
					.iter()
					.zip(metallics.iter())
					.map(|(&r, &m)| [
						(0.5 + r * (LUT_SIZE - 1) as f32) / LUT_SIZE as f32,
						(0.5 + m * (LUT_SIZE - 1) as f32) / LUT_SIZE as f32,
					])
					.collect();
				let tex = Rc::new(crate::surface::TextureData {
					width: LUT_SIZE as u32,
					height: LUT_SIZE as u32,
					rgb: Vec::new(),
					alpha: None,
					normal_rgb: None,
					metallic_roughness_rgb: Some(mr_rgb),
					biome_mask: None,
				});
				(uvs, Some(tex))
			} else {
				(Vec::new(), None)
			};

			Ok(Value::Surface(Rc::new(Surface {
				submeshes: vec![crate::surface::SubMesh {
					positions,
					normals,
					colors,
					uvs,
					biome_weights: Vec::new(),
					joints: vert_joints,
					weights: vert_weights,
					indices: mesh.indices,
					material: crate::surface::PbrMaterial::default(),
					texture,
					sdf_info: Some(crate::surface::SdfGridInfo {
						res: mesh.grid_res,
						min_voxel: mesh.min_voxel,
						max_voxel: mesh.max_voxel,
					}),
				}],
				joints: Vec::new(),
			})))
		},
	);

	register(
		env,
		"sdf_spline",
		vec![
			Parameter {
				name: nospan("p"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("curve"),
				ty: nospan(Rc::<Spline>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("r0"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("r1"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("segments"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(8))),
			},
		],
		f32::expected_type(),
		|_, args: &mut Args| {
			let vec3(p) = args.get::<vec3>("p")?;
			let curve = args.get::<Rc<Spline>>("curve")?;
			let r0 = args.get::<f32>("r0")?;
			let r1 = args.get::<f32>("r1")?;
			let segments = args.get_or("segments", 8usize)?.clamp(1, 128);
			let pts: Vec<[f32; 3]> = (0..=segments)
				.map(|i| curve.eval(i as f32 / segments as f32).0)
				.collect();
			Ok(Value::Float(sdf_capsule_chain_core(p, &pts, r0, r1)))
		},
	);
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::parser::parser;
	use chumsky::Parser;

	fn eval_surface_vertex_count(src: &str) -> Result<'_, usize> {
		let program = parser().parse(src).into_result().expect("parse");
		let program = Box::leak(Box::new(program));
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(program)?;
		let val = env.invoke_entry("main", program.span, &[])?;
		let surf = Rc::<Surface>::from_value(&val, program.span)?;
		Ok(surf.vertex_count())
	}

	#[test]
	fn test_sdf_mesh_resolution_variants() {
		let base = |res_expr: &str| {
			format!(
				r#"
				fn main() -> Surface {{
					sdf_mesh(
						min: (x: -1.0, y: -1.0, z: -1.0),
						max: (x: 1.0, y: 1.0, z: 1.0),
						{res_expr},
						eval_sdf: fn(p: (x: float, y: float, z: float)) -> float {{
							sqrt(p.x * p.x + p.y * p.y + p.z * p.z) - 0.65
						}},
						shade: fn(p: (x: float, y: float, z: float), n: (x: float, y: float, z: float)) -> (r: float, g: float, b: float) {{
							(r: 1.0, g: 0.5, b: 0.25)
						}},
					)
				}}
				"#
			)
		};

		let v_iso = eval_surface_vertex_count(&base("res: 8")).expect("isotropic");
		let v_rec_int = eval_surface_vertex_count(&base("res: (x: 8, y: 12, z: 16)")).expect("record int");
		let v_rec_float = eval_surface_vertex_count(&base("res: (x: 8.0, y: 12.0, z: 16.0)")).expect("record float");
		let v_axes = eval_surface_vertex_count(&base("res_x: 8, res_y: 12, res_z: 16")).expect("res_x/y/z");
		let v_mixed = eval_surface_vertex_count(&base("res: 8, res_z: 20")).expect("mixed override");

		assert!(v_iso > 0);
		assert_eq!(v_rec_int, v_rec_float);
		assert_eq!(v_rec_int, v_axes);
		assert!(v_rec_int > v_iso);
		assert!(v_mixed > v_iso);

		assert!(eval_surface_vertex_count(&base("res: -4")).is_err());
		assert!(eval_surface_vertex_count(&base("res: \"bad\"")).is_err());
		assert!(eval_surface_vertex_count(&base("res: (x: 8, y: -1, z: 12)")).is_err());
	}

	#[test]
	fn test_sdf_mesh_pbr_and_refine() {
		let src = r#"
			fn main() -> Surface {
				sdf_mesh(
					min: (x: -1.0, y: -1.0, z: -1.0),
					max: (x: 1.0, y: 1.0, z: 1.0),
					res: 10,
					refine: [(min: (x: -0.3, y: -0.3, z: 0.4), max: (x: 0.3, y: 0.3, z: 0.8), scale: 3)],
					eval_sdf: fn(p: (x: float, y: float, z: float)) -> float {
						sqrt(p.x * p.x + p.y * p.y + p.z * p.z) - 0.65
					},
					shade: fn(p: (x: float, y: float, z: float), n: (x: float, y: float, z: float)) -> (color: (r: float, g: float, b: float), roughness: float, metallic: float) {
						(color: (r: 0.8, g: 0.4, b: 0.2), roughness: if p.z > 0.0 { 0.1 } else { 0.9 }, metallic: 0.0)
					},
				)
			}
		"#;
		let program = parser().parse(src).into_result().expect("parse");
		let program = Box::leak(Box::new(program));
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(program).expect("load");
		let val = env.invoke_entry("main", program.span, &[]).expect("eval");
		let surf = Rc::<Surface>::from_value(&val, program.span).expect("surface");
		let sm = &surf.submeshes[0];
		assert!(!sm.uvs.is_empty());
		assert!(sm.texture.as_ref().and_then(|t| t.metallic_roughness_rgb.as_ref()).is_some());
		let info = sm.sdf_info.expect("sdf_info");
		assert!(info.min_voxel[2] < info.max_voxel[2]);
	}

	#[test]
	fn test_vertex_normal_and_transfer_normals() {
		let src = r#"
			fn main() -> Surface {
				base = gridmesh(res_u: 4, res_v: 4, eval_point: fn(u: float, v: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float), normal: (x: float, y: float, z: float)) {
					(
						position: (x: u, y: 0.0, z: v),
						color: (r: 1.0, g: 1.0, b: 1.0),
						normal: (x: 0.0, y: 1.0, z: 0.0),
					)
				});
				card = gridmesh(res_u: 2, res_v: 2, eval_point: fn(u: float, v: float) -> (position: (x: float, y: float, z: float), color: (r: float, g: float, b: float)) {
					(
						position: (x: u, y: v, z: 0.5),
						color: (r: 1.0, g: 0.0, b: 0.0),
					)
				});
				transferred = transfer_normals(card, base, 1.0);
				sdf_custom = sdf_mesh(
					min: (x: -1.0, y: -1.0, z: -1.0),
					max: (x: 1.0, y: 1.0, z: 1.0),
					res: 8,
					eval_sdf: fn(p: (x: float, y: float, z: float)) -> float {
						sqrt(p.x * p.x + p.y * p.y + p.z * p.z) - 0.6
					},
					shade: fn(p: (x: float, y: float, z: float), n: (x: float, y: float, z: float)) -> (color: (r: float, g: float, b: float), normal: (x: float, y: float, z: float)) {
						(color: (r: 0.5, g: 0.5, b: 0.5), normal: (x: 0.0, y: 0.0, z: 1.0))
					},
				);
				combine([transferred, sdf_custom])
			}
		"#;
		let program = parser().parse(src).into_result().expect("parse");
		let program = Box::leak(Box::new(program));
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(program).expect("load");
		let val = env.invoke_entry("main", program.span, &[]).expect("eval");
		let surf = Rc::<Surface>::from_value(&val, program.span).expect("surface");
		assert_eq!(surf.submeshes.len(), 1);
		let sm = &surf.submeshes[0];
		assert_eq!(sm.normals.len(), sm.positions.len());
		// First submesh vertices came from `transferred`, which should point +Y (0, 1, 0)
		assert!((sm.normals[0][1] - 1.0).abs() < 1e-4);
		// Last submesh vertices came from `sdf_custom`, which should point +Z (0, 0, 1)
		let last = sm.normals.last().expect("last normal");
		assert!((last[2] - 1.0).abs() < 1e-4);
	}

	#[test]
	fn test_skin_and_explicit_vertex_weights() {
		let src = r#"
			fn main() -> Surface {
				joints = [
					(name: "root", parent: -1, position: (x: 0.0, y: 0.0, z: 0.0), radius: 0.5),
					(name: "head", parent: 0, position: (x: 0.0, y: 1.0, z: 0.0), radius: 0.5),
				];
				rigid = gridmesh(res_u: 2, res_v: 2, eval_point: fn(u: float, v: float) -> (
					position: (x: float, y: float, z: float),
					color: (r: float, g: float, b: float),
					joint: int,
				) {
					(position: (x: u, y: 1.0, z: v), color: (r: 1.0, g: 1.0, b: 1.0), joint: 1)
				});
				blended = sdf_mesh(
					min: (x: -0.6, y: -0.6, z: -0.6),
					max: (x: 0.6, y: 1.6, z: 0.6),
					res: 6,
					eval_sdf: fn(p: (x: float, y: float, z: float)) -> float {
						sqrt(p.x * p.x + (p.y - 0.5) * (p.y - 0.5) + p.z * p.z) - 0.45
					},
					shade: fn(p: (x: float, y: float, z: float), n: (x: float, y: float, z: float)) -> (
						color: (r: float, g: float, b: float),
						joints: (j0: int, j1: int, j2: int, j3: int),
						weights: (w0: float, w1: float, w2: float, w3: float),
					) {
						t = if p.y > 0.5 { 0.8 } else { 0.2 };
						(
							color: (r: 0.5, g: 0.5, b: 0.5),
							joints: (j0: 0, j1: 1, j2: 0, j3: 0),
							weights: (w0: 1.0 - t, w1: t, w2: 0.0, w3: 0.0),
						)
					},
				);
				skin(combine([rigid, blended]), joints)
			}
		"#;
		let program = parser().parse(src).into_result().expect("parse");
		let program = Box::leak(Box::new(program));
		let mut env = Environment::new_root();
		register_std_builtins(&mut env);
		env.load_program(program).expect("load");
		let val = env.invoke_entry("main", program.span, &[]).expect("eval");
		let surf = Rc::<Surface>::from_value(&val, program.span).expect("surface");
		assert_eq!(surf.joints.len(), 2);
		let sm = &surf.submeshes[0];
		assert_eq!(sm.joints.len(), sm.positions.len());
		assert_eq!(sm.weights.len(), sm.positions.len());
		assert_eq!(sm.joints[0], [1, 0, 0, 0]);
		assert!((sm.weights[0][0] - 1.0).abs() < 1e-5);
	}
}

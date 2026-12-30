use std::rc::Rc;
use crate::{
	eval::{
		Value, Environment, EvaluatedArg, FromValue,
		builtins::{register as simple_register, register_with_named_args as register, Args},
	},
	ast::{
		Type, TypeKind,
		span::nospan,
		Parameter,
	},
};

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
	pub(crate) fn hash_coords(seed: u64, x: i64, y: i64, z: i64) -> f64 {
		(hash_u64(seed, x, y, z) >> 11) as f64 * (1.0 / ((1u64 << 53) as f64)) // [0.0, 1.0)
	}

	#[inline]
	fn hash_cell_jitter(h_base: u64, axis: u64) -> f32 {
		// Bit-identical to `hash_coords(h_base, axis as i64, 0, 0) as f32` with `y = 0, z = 0`
		// folded and avoiding f64 conversion/division via 24-bit mantissa precision.
		const P1: u64 = 0x9e3779b97f4a7c15;
		const P2: u64 = 0xbf58476d1ce4e5b9;
		const P3: u64 = 0x94d049bb133111eb;
		let mut h = h_base.wrapping_mul(P1);
		h ^= axis.wrapping_mul(P2);
		h = (h ^ (h >> 30)).wrapping_mul(P3);
		h = (h ^ (h >> 27)).wrapping_mul(P1);
		h = (h ^ (h >> 31)).wrapping_mul(P3);
		h ^= h >> 33;
		((h >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
	}

/// Core Worley noise shared by the `worley` builtin and the JIT extern
/// helper below. Returns `(d1, d2, edge, hash, cell_id, dx, dy, dz)` where
/// `(dx, dy, dz)` is the vector from the nearest cell center to the query point.
pub fn worley_core(seed: u64, px: f32, py: f32, pz_opt: Option<f32>) -> (f32, f32, f32, f32, i64, f32, f32, f32) {
	let ix = px.floor() as i64;
	let iy = py.floor() as i64;

	let mut d1_sq = f32::INFINITY;
	let mut d2_sq = f32::INFINITY;
	let mut best_hash = 0u64;
	let mut best_dx = 0.0f32;
	let mut best_dy = 0.0f32;
	let mut best_dz = 0.0f32;

	if let Some(pz) = pz_opt {
		let iz = pz.floor() as i64;
		for dx_i in -1..=1 {
			let cx = ix + dx_i;
			let cx_f = cx as f32;
			for dy_i in -1..=1 {
				let cy = iy + dy_i;
				let cy_f = cy as f32;
				for dz_i in -1..=1 {
					let cz = iz + dz_i;
					let h_base = hash_u64(seed, cx, cy, cz);
					let jx = 0.08 + 0.84 * hash_cell_jitter(h_base, 1);
					let dx = px - (cx_f + jx);
					let dx2 = dx * dx;
					if dx2 >= d2_sq {
						continue;
					}
					let jy = 0.08 + 0.84 * hash_cell_jitter(h_base, 2);
					let dy = py - (cy_f + jy);
					let dxy2 = dx2 + dy * dy;
					if dxy2 >= d2_sq {
						continue;
					}
					let jz = 0.08 + 0.84 * hash_cell_jitter(h_base, 3);
					let dz = pz - (cz as f32 + jz);
					let dist_sq = dxy2 + dz * dz;
					if dist_sq < d1_sq {
						d2_sq = d1_sq;
						d1_sq = dist_sq;
						best_hash = h_base;
						best_dx = dx;
						best_dy = dy;
						best_dz = dz;
					} else if dist_sq < d2_sq {
						d2_sq = dist_sq;
					}
				}
			}
		}
	} else {
		for dx_i in -1..=1 {
			let cx = ix + dx_i;
			let cx_f = cx as f32;
			for dy_i in -1..=1 {
				let cy = iy + dy_i;
				let h_base = hash_u64(seed, cx, cy, 0);
				let jx = 0.08 + 0.84 * hash_cell_jitter(h_base, 1);
				let dx = px - (cx_f + jx);
				let dx2 = dx * dx;
				if dx2 >= d2_sq {
					continue;
				}
				let jy = 0.08 + 0.84 * hash_cell_jitter(h_base, 2);
				let dy = py - (cy as f32 + jy);
				let dist_sq = dx2 + dy * dy;
				if dist_sq < d1_sq {
					d2_sq = d1_sq;
					d1_sq = dist_sq;
					best_hash = h_base;
					best_dx = dx;
					best_dy = dy;
					best_dz = 0.0;
				} else if dist_sq < d2_sq {
					d2_sq = dist_sq;
				}
			}
		}
	}

	let d1 = d1_sq.sqrt();
	let d2 = d2_sq.sqrt();
	let edge = d2 - d1;
	let cell_id = (best_hash & 0x7fff_ffff_ffff_ffff) as i64;
	let cell_hash = ((best_hash >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
	(d1, d2, edge, cell_hash, cell_id, best_dx, best_dy, best_dz)
}

/// C ABI entry for JIT-compiled code: `ulam_rand(seed, x, y, z)`.
#[unsafe(no_mangle)]
pub extern "C" fn ulam_rand(seed: u64, x: i64, y: i64, z: i64) -> f32 {
	hash_coords(seed, x, y, z) as f32
}

/// C ABI entry for JIT-compiled code: `ulam_worley(seed, x, y, z, has_z, out)`
/// writes `(d1, d2, edge, hash, dx, dy, dz)` to `out[0..7]` and returns the cell id.
#[unsafe(no_mangle)]
pub extern "C" fn ulam_worley(seed: u64, x: f32, y: f32, z: f32, has_z: i32, out: *mut f32) -> i64 {
	let (d1, d2, edge, hash, id, dx, dy, dz) =
		worley_core(seed, x, y, if has_z != 0 { Some(z) } else { None });
	unsafe {
		*out = d1;
		*out.add(1) = d2;
		*out.add(2) = edge;
		*out.add(3) = hash;
		*out.add(4) = dx;
		*out.add(5) = dy;
		*out.add(6) = dz;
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


pub(super) fn register_noise<'t>(env: &mut Environment<'t>) {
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
			("dx", nospan(f32::expected_type())),
			("dy", nospan(f32::expected_type())),
			("dz", nospan(f32::expected_type())),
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
			let (d1, d2, edge, cell_hash, cell_id, dx, dy, dz) = worley_core(seed, px, py, pz_opt);

			Ok(Value::Record(Rc::new(vec![
				("d1", Value::Float(d1)),
				("d2", Value::Float(d2)),
				("edge", Value::Float(edge)),
				("hash", Value::Float(cell_hash)),
				("id", Value::Integer(cell_id)),
				("dx", Value::Float(dx)),
				("dy", Value::Float(dy)),
				("dz", Value::Float(dz)),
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
}

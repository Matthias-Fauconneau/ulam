//! Sparse cotangent-weighted Bi-Laplacian ARAP surface tension & gravity refinement.

use std::collections::HashMap;
use crate::surface::SubMesh;

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	[a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
	a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	[
		a[1] * b[2] - a[2] * b[1],
		a[2] * b[0] - a[0] * b[2],
		a[0] * b[1] - a[1] * b[0],
	]
}

#[inline]
fn len3(a: [f32; 3]) -> f32 {
	dot3(a, a).sqrt()
}

fn mat3_mul_vec(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
	[
		m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
		m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
		m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
	]
}

/// Fast Müller et al. (2016) quaternion extraction of the closest proper rotation `R in SO(3)`
/// for a 3x3 covariance matrix `S`. Deterministic, allocation-free, handles degenerate cases safely.
fn polar_rotation_so3(s: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
	let mut q = [0.0f64, 0.0f64, 0.0f64, 1.0f64]; // (x, y, z, w)
	let a = [
		[s[0][0] as f64, s[0][1] as f64, s[0][2] as f64],
		[s[1][0] as f64, s[1][1] as f64, s[1][2] as f64],
		[s[2][0] as f64, s[2][1] as f64, s[2][2] as f64],
	];

	let quat_to_mat = |q: [f64; 4]| -> [[f64; 3]; 3] {
		let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
		let xx = x * x;
		let yy = y * y;
		let zz = z * z;
		let xy = x * y;
		let xz = x * z;
		let yz = y * z;
		let wx = w * x;
		let wy = w * y;
		let wz = w * z;
		[
			[1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
			[2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
			[2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
		]
	};

	for _ in 0..8 {
		let r = quat_to_mat(q);
		let mut omega = [0.0f64; 3];
		let mut denom = 0.0f64;
		for col in 0..3 {
			let rc = [r[0][col], r[1][col], r[2][col]];
			let ac = [a[0][col], a[1][col], a[2][col]];
			omega[0] += rc[1] * ac[2] - rc[2] * ac[1];
			omega[1] += rc[2] * ac[0] - rc[0] * ac[2];
			omega[2] += rc[0] * ac[1] - rc[1] * ac[0];
			denom += rc[0] * ac[0] + rc[1] * ac[1] + rc[2] * ac[2];
		}
		let d = denom.abs() + 1e-12;
		let w = [omega[0] / d, omega[1] / d, omega[2] / d];
		let angle = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
		if angle < 1e-9 {
			break;
		}
		let half = 0.5 * angle;
		let s_half = half.sin() / angle;
		let dq = [w[0] * s_half, w[1] * s_half, w[2] * s_half, half.cos()];
		let nq = [
			dq[3] * q[0] + dq[0] * q[3] + dq[1] * q[2] - dq[2] * q[1],
			dq[3] * q[1] - dq[0] * q[2] + dq[1] * q[3] + dq[2] * q[0],
			dq[3] * q[2] + dq[0] * q[1] - dq[1] * q[0] + dq[2] * q[3],
			dq[3] * q[3] - dq[0] * q[0] - dq[1] * q[1] - dq[2] * q[2],
		];
		let nl = (nq[0] * nq[0] + nq[1] * nq[1] + nq[2] * nq[2] + nq[3] * nq[3]).sqrt();
		if nl > 1e-12 {
			q = [nq[0] / nl, nq[1] / nl, nq[2] / nl, nq[3] / nl];
		}
	}

	let r = quat_to_mat(q);
	[
		[r[0][0] as f32, r[0][1] as f32, r[0][2] as f32],
		[r[1][0] as f32, r[1][1] as f32, r[1][2] as f32],
		[r[2][0] as f32, r[2][1] as f32, r[2][2] as f32],
	]
}

fn build_cotangent_adjacency(
	positions: &[[f32; 3]],
	indices: &[[u32; 3]],
) -> (Vec<Vec<(usize, f32)>>, Vec<f32>) {
	let n = positions.len();
	let mut edge_weights: HashMap<(usize, usize), f32> = HashMap::with_capacity(indices.len() * 2);

	let mut add_edge = |a: usize, b: usize, w: f32| {
		let key = if a < b { (a, b) } else { (b, a) };
		*edge_weights.entry(key).or_insert(0.0) += w;
	};

	for tri in indices {
		let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
		if i0 >= n || i1 >= n || i2 >= n || i0 == i1 || i1 == i2 || i0 == i2 {
			continue;
		}
		let p = [positions[i0], positions[i1], positions[i2]];
		let idx = [i0, i1, i2];
		for k in 0..3 {
			let opp = p[k];
			let a = p[(k + 1) % 3];
			let b = p[(k + 2) % 3];
			let u = sub3(a, opp);
			let v = sub3(b, opp);
			let sin_val = len3(cross3(u, v));
			let cos_val = dot3(u, v);
			let cot = if sin_val > 1e-8 {
				(cos_val / sin_val).clamp(0.02, 10.0)
			} else {
				0.02
			};
			add_edge(idx[(k + 1) % 3], idx[(k + 2) % 3], 0.5 * cot);
		}
	}

	let mut adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
	let mut diag = vec![0.0f32; n];
	for ((a, b), w) in edge_weights {
		let w = w.max(0.01);
		adj[a].push((b, w));
		adj[b].push((a, w));
		diag[a] += w;
		diag[b] += w;
	}
	(adj, diag)
}

fn apply_laplacian(adj: &[Vec<(usize, f32)>], diag: &[f32], x: &[f32], out: &mut [f32]) {
	for i in 0..x.len() {
		let mut sum = diag[i] * x[i];
		for &(j, w) in &adj[i] {
			sum -= w * x[j];
		}
		out[i] = sum;
	}
}

/// Applies a sparse cotangent-weighted Bi-Laplacian ARAP tension & gravity solve to `sm`.
///
/// Solves:
/// `((1 + tension) * L + bi_laplacian * L^2 + diag(pin_stiffness * pin)) * x = b_arap + pin_stiffness * pin * x0 + (1 - pin) * g`
/// using Jacobi-preconditioned Conjugate Gradient (PCG) per coordinate axis.
pub fn arap_tension_submesh(
	sm: &mut SubMesh,
	pins: &[f32],
	iterations: usize,
	tension: f32,
	gravity: [f32; 3],
	bi_laplacian: f32,
	floor_y: Option<f32>,
) {
	let n = sm.positions.len();
	if n == 0 || sm.indices.is_empty() || iterations == 0 {
		return;
	}

	let rest = sm.positions.clone();
	let mut curr = rest.clone();
	let (adj, l_diag) = build_cotangent_adjacency(&rest, &sm.indices);

	// Normalize Laplacian scale so `bi_laplacian` and `pin_stiffness` stay resolution-independent.
	let avg_diag = {
		let sum: f32 = l_diag.iter().sum();
		(sum / n.max(1) as f32).max(1e-4)
	};
	let l_scale = 1.0 / avg_diag;
	let tension_coeff = (1.0 + tension.max(0.0)) * l_scale;
	let bi_coeff = bi_laplacian.max(0.0) * l_scale * l_scale;
	let pin_stiffness = 40.0f32;
	let soft_rest_stiffness = 1.0f32;

	// Build Jacobi preconditioner diagonal for A = tension_coeff * L + bi_coeff * L^2 + diag(k_pin * pin + k_soft * (1 - pin))
	let mut a_diag = vec![0.0f32; n];
	for i in 0..n {
		let mut row_sq = l_diag[i] * l_diag[i];
		for &(_, w) in &adj[i] {
			row_sq += w * w;
		}
		let pin_w = pins.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
		let k_i = pin_stiffness * pin_w + soft_rest_stiffness * (1.0 - pin_w);
		a_diag[i] = (tension_coeff * l_diag[i] + bi_coeff * row_sq + k_i).max(1e-5);
	}

	let mut tmp_l = vec![0.0f32; n];
	let mut tmp_l2 = vec![0.0f32; n];
	let apply_a = |x: &[f32], out: &mut [f32], tmp_l: &mut [f32], tmp_l2: &mut [f32]| {
		apply_laplacian(&adj, &l_diag, x, tmp_l);
		if bi_coeff > 1e-6 {
			apply_laplacian(&adj, &l_diag, tmp_l, tmp_l2);
			for i in 0..n {
				let pin_w = pins.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
				let k_i = pin_stiffness * pin_w + soft_rest_stiffness * (1.0 - pin_w);
				out[i] = tension_coeff * tmp_l[i] + bi_coeff * tmp_l2[i] + k_i * x[i];
			}
		} else {
			for i in 0..n {
				let pin_w = pins.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
				let k_i = pin_stiffness * pin_w + soft_rest_stiffness * (1.0 - pin_w);
				out[i] = tension_coeff * tmp_l[i] + k_i * x[i];
			}
		}
	};

	let mut rotations = vec![[[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]; n];
	let mut b_axis = vec![0.0f32; n];
	let mut x_axis = vec![0.0f32; n];
	let mut r = vec![0.0f32; n];
	let mut z = vec![0.0f32; n];
	let mut p = vec![0.0f32; n];
	let mut ap = vec![0.0f32; n];

	// Gravity scaled gently per free vertex so soft tissue settles naturally without collapsing
	let grav_len = len3(gravity);
	let grav_scale = if grav_len > 1e-8 { 1.0 } else { 0.0 };

	for _ in 0..iterations {
		// 1. Local step: closest SO(3) rotation per vertex
		for i in 0..n {
			let mut cov = [[0.0f32; 3]; 3];
			let pi0 = rest[i];
			let pi1 = curr[i];
			for &(j, w) in &adj[i] {
				let e0 = sub3(pi0, rest[j]);
				let e1 = sub3(pi1, curr[j]);
				for row in 0..3 {
					for col in 0..3 {
						cov[row][col] += w * e1[row] * e0[col];
					}
				}
			}
			rotations[i] = polar_rotation_so3(&cov);
		}

		// 2. Global step: solve per coordinate axis with Jacobi-PCG
		for axis in 0..3 {
			// Assemble ARAP RHS: l_scale * sum_j 0.5 * w_ij * (R_i + R_j) * (p_i0 - p_j0) + pin_stiffness * p_i * x0 + (1 - p_i) * g
			for i in 0..n {
				let mut rhs = 0.0f32;
				let pi0 = rest[i];
				for &(j, w) in &adj[i] {
					let e0 = sub3(pi0, rest[j]);
					let ri = mat3_mul_vec(&rotations[i], e0);
					let rj = mat3_mul_vec(&rotations[j], e0);
					rhs += 0.5 * w * (ri[axis] + rj[axis]);
				}
				let pin_w = pins.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
				let free = 1.0 - pin_w;
				let k_i = pin_stiffness * pin_w + soft_rest_stiffness * free;
				b_axis[i] = rhs * l_scale + k_i * rest[i][axis] + free * gravity[axis] * grav_scale;
				x_axis[i] = curr[i][axis];
			}

			apply_a(&x_axis, &mut ap, &mut tmp_l, &mut tmp_l2);
			let mut rz_old = 0.0f32;
			for i in 0..n {
				r[i] = b_axis[i] - ap[i];
				z[i] = r[i] / a_diag[i];
				p[i] = z[i];
				rz_old += r[i] * z[i];
			}

			for _ in 0..28 {
				if rz_old.abs() < 1e-10 {
					break;
				}
				apply_a(&p, &mut ap, &mut tmp_l, &mut tmp_l2);
				let mut pap = 0.0f32;
				for i in 0..n {
					pap += p[i] * ap[i];
				}
				if pap.abs() < 1e-12 {
					break;
				}
				let alpha = rz_old / pap;
				let mut rz_new = 0.0f32;
				for i in 0..n {
					x_axis[i] += alpha * p[i];
					r[i] -= alpha * ap[i];
					z[i] = r[i] / a_diag[i];
					rz_new += r[i] * z[i];
				}
				let beta = rz_new / rz_old;
				for i in 0..n {
					p[i] = z[i] + beta * p[i];
				}
				rz_old = rz_new;
			}

			for i in 0..n {
				curr[i][axis] = x_axis[i];
			}
		}

		if let Some(min_y) = floor_y {
			for p in &mut curr {
				if p[1] < min_y {
					p[1] = min_y;
				}
			}
		}
	}

	sm.positions = curr;
	sm.normals = crate::surface::Surface::compute_smooth_normals(&sm.positions, &sm.indices);
}

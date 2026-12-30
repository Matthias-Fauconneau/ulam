use rayon::prelude::*;

use crate::eval::jit::CompiledClosure;

/// Thin typed adapter around a generic [`CompiledClosure`] for `fn(Vec3) -> float`.
pub struct SdfJit<'a> {
	closure: Option<&'a CompiledClosure>,
	slots: [usize; 3],
	regions: Option<&'a crate::eval::interval::SdfRegionGrid>,
}

impl<'a> SdfJit<'a> {
	pub fn new(closure: &'a CompiledClosure) -> Option<Self> {
		if closure.input_slots() != 3 || closure.float_output_slots() != Some(1) {
			return None;
		}
		let sx = closure.record_float_field_slot(0, "x")?;
		let sy = closure.record_float_field_slot(0, "y")?;
		let sz = closure.record_float_field_slot(0, "z")?;
		Some(Self {
			closure: Some(closure),
			slots: [sx, sy, sz],
			regions: None,
		})
	}

	pub fn with_regions(regions: &'a crate::eval::interval::SdfRegionGrid) -> Option<Self> {
		Some(Self {
			closure: None,
			slots: [0, 1, 2],
			regions: Some(regions),
		})
	}

	#[inline]
	fn eval(&self, p: [f32; 3]) -> f32 {
		if let Some(reg) = self.regions {
			return reg.eval_at(p);
		}
		let closure = self.closure.expect("SdfJit missing closure");
		let mut buf = [0u64; 4];
		buf[self.slots[0]] = p[0].to_bits() as u64;
		buf[self.slots[1]] = p[1].to_bits() as u64;
		buf[self.slots[2]] = p[2].to_bits() as u64;
		closure.call_raw(&mut buf);
		f32::from_bits(buf[0] as u32)
	}
}

/// Local axis-aligned refinement box for `extract_dual_contouring_refined`.
#[derive(Debug, Clone, Copy)]
pub struct SdfRefineBox {
	pub min: [f32; 3],
	pub max: [f32; 3],
	pub scale: usize,
}

/// Output of Dual Contouring before per-vertex material shading.
pub struct SdfMeshData {
	pub positions: Vec<[f32; 3]>,
	pub normals: Vec<[f32; 3]>,
	pub indices: Vec<[u32; 3]>,
	pub grid_res: [usize; 3],
	pub min_voxel: [f32; 3],
	pub max_voxel: [f32; 3],
}

const CUBE_CORNERS: [[usize; 3]; 8] = [
	[0, 0, 0],
	[1, 0, 0],
	[0, 1, 0],
	[1, 1, 0],
	[0, 0, 1],
	[1, 0, 1],
	[0, 1, 1],
	[1, 1, 1],
];

const CUBE_EDGES: [[usize; 2]; 12] = [
	[0, 1], [2, 3], [4, 5], [6, 7], // X edges
	[0, 2], [1, 3], [4, 6], [5, 7], // Y edges
	[0, 4], [1, 5], [2, 6], [3, 7], // Z edges
];

/// 6 cube faces in cyclic corner order `(a, b, c, d)` paired with their
/// corresponding edge indices `(ab, bc, cd, da)` in `CUBE_EDGES`.
const CUBE_FACES: [([usize; 4], [usize; 4]); 6] = [
	([0, 1, 3, 2], [0, 5, 1, 4]),   // -Z
	([4, 5, 7, 6], [2, 7, 3, 6]),   // +Z
	([0, 1, 5, 4], [0, 9, 2, 8]),   // -Y
	([2, 3, 7, 6], [1, 11, 3, 10]), // +Y
	([0, 2, 6, 4], [4, 10, 6, 8]),  // -X
	([1, 3, 7, 5], [5, 11, 7, 9]),  // +X
];

/// Decomposes a cell's sign-changing edges into connected manifold surface sheets
/// using the exact bilinear face asymptotic decider so adjacent cells sharing a
/// saddle face always agree on connectivity.
/// Returns a component ID (`0..num_components`) for each sign-changing edge (`u8::MAX` if inactive).
fn decompose_cell_edge_components(corner_vals: &[f32; 8]) -> ([u8; 12], usize) {
	let mut active = [false; 12];
	let mut parent = [0u8; 12];
	for i in 0..12 {
		parent[i] = i as u8;
		let [e0, e1] = CUBE_EDGES[i];
		active[i] = (corner_vals[e0] < 0.0) != (corner_vals[e1] < 0.0);
	}

	let find = |p: &mut [u8; 12], mut x: usize| -> usize {
		while p[x] as usize != x {
			let px = p[x] as usize;
			p[x] = p[px];
			x = px;
		}
		x
	};
	let union = |p: &mut [u8; 12], a: usize, b: usize| {
		let ra = find(p, a);
		let rb = find(p, b);
		if ra != rb {
			p[rb] = ra as u8;
		}
	};

	for &(corners, edges) in &CUBE_FACES {
		let mut act = [0usize; 4];
		let mut n_act = 0usize;
		for &e in &edges {
			if active[e] {
				act[n_act] = e;
				n_act += 1;
			}
		}
		if n_act == 2 {
			union(&mut parent, act[0], act[1]);
		} else if n_act == 4 {
			// Ambiguous saddle face: exact bilinear asymptotic decider (Nielson & Hamann 1991).
			// Uses the saddle value of the bilinear interpolant so both adjacent cells always agree.
			let va = corner_vals[corners[0]];
			let vb = corner_vals[corners[1]];
			let vc = corner_vals[corners[2]];
			let vd = corner_vals[corners[3]];
			let sa = va < 0.0;
			let denom = va + vc - vb - vd;
			let center_val = if denom.abs() > 1e-12 {
				(va * vc - vb * vd) / denom
			} else {
				0.25 * (va + vb + vc + vd)
			};
			let center_neg = center_val < 0.0;
			if center_neg == sa {
				// Diagonal corners (a, c) share the center sign; isolate b and d.
				union(&mut parent, edges[0], edges[1]);
				union(&mut parent, edges[2], edges[3]);
			} else {
				// Diagonal corners (b, d) share the center sign; isolate a and c.
				union(&mut parent, edges[3], edges[0]);
				union(&mut parent, edges[1], edges[2]);
			}
		}
	}

	let mut comp = [u8::MAX; 12];
	let mut root_to_comp = [u8::MAX; 12];
	let mut num_comp = 0usize;
	for i in 0..12 {
		if active[i] {
			let r = find(&mut parent, i);
			if root_to_comp[r] == u8::MAX {
				root_to_comp[r] = num_comp as u8;
				num_comp += 1;
			}
			comp[i] = root_to_comp[r];
		}
	}
	(comp, num_comp)
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	(vector::vec3::from(a) - vector::vec3::from(b)).into()
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	(vector::vec3::from(a) + vector::vec3::from(b)).into()
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
	vector::dot(vector::vec3::from(a), vector::vec3::from(b))
}

#[inline]
fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
	vector::sq(vector::vec3::from(a) - vector::vec3::from(b))
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
	let v = vector::vec3::from(v);
	let len = vector::norm(v);
	if len > 1e-12 {
		(v / len).into()
	} else {
		[0.0, 1.0, 0.0]
	}
}

/// Solves a regularized 3x3 symmetric linear system `A * x = b` via Gaussian
/// elimination with partial pivoting.
fn solve_3x3(mut a: [[f32; 3]; 3], mut b: [f32; 3]) -> Option<[f32; 3]> {
	for col in 0..3 {
		let mut pivot = col;
		let mut max_val = a[col][col].abs();
		for row in (col + 1)..3 {
			let val = a[row][col].abs();
			if val > max_val {
				max_val = val;
				pivot = row;
			}
		}
		if max_val < 1e-12 {
			return None;
		}
		if pivot != col {
			a.swap(col, pivot);
			b.swap(col, pivot);
		}
		let inv = 1.0 / a[col][col];
		for row in (col + 1)..3 {
			let factor = a[row][col] * inv;
			for k in col..3 {
				a[row][k] -= factor * a[col][k];
			}
			b[row] -= factor * b[col];
		}
	}
	let mut x = [0.0f32; 3];
	for row in (0..3).rev() {
		let mut sum = b[row];
		for k in (row + 1)..3 {
			sum -= a[row][k] * x[k];
		}
		x[row] = sum / a[row][row];
	}
	Some(x)
}

fn eval_gradient<F: FnMut([f32; 3]) -> f32>(f: &mut F, p: [f32; 3], h: f32) -> [f32; 3] {
	let d0 = f([p[0] + h, p[1] - h, p[2] - h]);
	let d1 = f([p[0] - h, p[1] - h, p[2] + h]);
	let d2 = f([p[0] - h, p[1] + h, p[2] - h]);
	let d3 = f([p[0] + h, p[1] + h, p[2] + h]);
	normalize3([
		d0 - d1 - d2 + d3,
		-d0 - d1 + d2 + d3,
		-d0 + d1 - d2 + d3,
	])
}

fn bisect_edge<F: FnMut([f32; 3]) -> f32>(
	f: &mut F,
	mut p0: [f32; 3],
	mut d0: f32,
	mut p1: [f32; 3],
) -> [f32; 3] {
	for _ in 0..5 {
		let mid = [
			0.5 * (p0[0] + p1[0]),
			0.5 * (p0[1] + p1[1]),
			0.5 * (p0[2] + p1[2]),
		];
		let dm = f(mid);
		if (dm < 0.0) == (d0 < 0.0) {
			p0 = mid;
			d0 = dm;
		} else {
			p1 = mid;
		}
	}
	[
		0.5 * (p0[0] + p1[0]),
		0.5 * (p0[1] + p1[1]),
		0.5 * (p0[2] + p1[2]),
	]
}

/// Vertex placement mode for SDF isosurface extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SdfExtractMode {
	/// Dual Contouring: solves a regularized QEF from crossing positions and Hermite normals.
	#[default]
	DualContouring,
	/// Naive Surface Nets: places each cell vertex directly at the edge-crossing centroid.
	SurfaceNets,
}

fn solve_cell_surface_nets(crossings: &[([f32; 3], [f32; 3])]) -> ([f32; 3], [f32; 3]) {
	let mut mass = [0.0f32; 3];
	let mut normal_sum = [0.0f32; 3];
	for &(p, n) in crossings {
		mass = add3(mass, p);
		normal_sum = add3(normal_sum, n);
	}
	let count = crossings.len() as f32;
	([mass[0] / count, mass[1] / count, mass[2] / count], normalize3(normal_sum))
}

fn solve_cell_qef_from_crossings(
	cell_min: [f32; 3],
	cell_max: [f32; 3],
	crossings: &[([f32; 3], [f32; 3])],
) -> ([f32; 3], [f32; 3]) {
	let mut mass = [0.0f32; 3];
	let mut normal_sum = [0.0f32; 3];
	for &(p, n) in crossings {
		mass = add3(mass, p);
		normal_sum = add3(normal_sum, n);
	}

	let count = crossings.len() as f32;
	mass = [mass[0] / count, mass[1] / count, mass[2] / count];
	let avg_n = normalize3(normal_sum);

	// Regularized 3x3 QEF centered at `mass`: (A^T A + lambda I) dx = A^T r
	let lambda = 0.05f32;
	let mut ata = [[lambda, 0.0, 0.0], [0.0, lambda, 0.0], [0.0, 0.0, lambda]];
	let mut atr = [0.0f32; 3];
	for &(p, n) in crossings {
		let diff = sub3(p, mass);
		let proj = dot3(n, diff);
		for i in 0..3 {
			atr[i] += n[i] * proj;
			for j in 0..3 {
				ata[i][j] += n[i] * n[j];
			}
		}
	}

	let pos = match solve_3x3(ata, atr) {
		Some(dx) => {
			let raw = add3(mass, dx);
			[
				raw[0].clamp(cell_min[0], cell_max[0]),
				raw[1].clamp(cell_min[1], cell_max[1]),
				raw[2].clamp(cell_min[2], cell_max[2]),
			]
		}
		None => mass,
	};

	(pos, avg_n)
}

/// Computes isotropic per-axis cell counts `[nx, ny, nz]` from a bounding box
/// and a target resolution along the longest axis.
pub fn isotropic_grid_resolution(min: [f32; 3], max: [f32; 3], res: usize) -> [usize; 3] {
	let extent = [
		(max[0] - min[0]).max(1e-4),
		(max[1] - min[1]).max(1e-4),
		(max[2] - min[2]).max(1e-4),
	];
	let max_ext = extent[0].max(extent[1]).max(extent[2]);
	let res = res.max(4);
	let cell_size = max_ext / res as f32;
	[
		((extent[0] / cell_size).ceil() as usize).max(2),
		((extent[1] / cell_size).ceil() as usize).max(2),
		((extent[2] / cell_size).ceil() as usize).max(2),
	]
}

pub fn build_axis_coords(
	min: f32,
	max: f32,
	base_n: usize,
	axis: usize,
	refine: &[SdfRefineBox],
) -> (Vec<f32>, f32, f32) {
	let base_n = base_n.max(2);
	let extent = (max - min).max(1e-4);
	let step = extent / base_n as f32;
	let mut coords = Vec::with_capacity(base_n + 1);
	let mut min_v = f32::INFINITY;
	let mut max_v = 0.0f32;
	for i in 0..base_n {
		let c0 = min + i as f32 * step;
		let c1 = min + (i + 1) as f32 * step;
		let subdiv = refine
			.iter()
			.filter(|r| r.max[axis] > c0 && r.min[axis] < c1)
			.map(|r| r.scale.clamp(1, 16))
			.max()
			.unwrap_or(1);
		let sub_step = (c1 - c0) / subdiv as f32;
		min_v = min_v.min(sub_step);
		max_v = max_v.max(sub_step);
		for k in 0..subdiv {
			coords.push(c0 + k as f32 * sub_step);
		}
	}
	coords.push(max);
	(coords, min_v, max_v)
}

/// Extracts a watertight triangle mesh from an implicit SDF using block-culled
/// Dual Contouring with QEF vertex placement.
pub fn extract_dual_contouring<F>(
	min: [f32; 3],
	max: [f32; 3],
	res: [usize; 3],
	jit: Option<&SdfJit<'_>>,
	fallback_eval: F,
) -> SdfMeshData
where
	F: FnMut([f32; 3]) -> f32,
{
	extract_dual_contouring_refined(min, max, res, &[], jit, fallback_eval)
}

/// Extracts a watertight triangle mesh with optional axis-aligned local refinement boxes
/// using Dual Contouring (QEF vertex placement).
pub fn extract_dual_contouring_refined<F>(
	min: [f32; 3],
	max: [f32; 3],
	res: [usize; 3],
	refine: &[SdfRefineBox],
	jit: Option<&SdfJit<'_>>,
	fallback_eval: F,
) -> SdfMeshData
where
	F: FnMut([f32; 3]) -> f32,
{
	extract_sdf_mesh_refined(
		min,
		max,
		res,
		refine,
		SdfExtractMode::DualContouring,
		jit,
		fallback_eval,
	)
}

/// Extracts a watertight triangle mesh with optional axis-aligned local refinement boxes
/// using Dual Contouring (QEF vertex placement) and parallel `rayon` evaluation for a `Sync` field.
pub fn extract_dual_contouring_refined_parallel<F>(
	min: [f32; 3],
	max: [f32; 3],
	res: [usize; 3],
	refine: &[SdfRefineBox],
	eval: F,
) -> SdfMeshData
where
	F: Fn([f32; 3]) -> f32 + Sync,
{
	extract_sdf_mesh_refined_parallel(
		min,
		max,
		res,
		refine,
		SdfExtractMode::DualContouring,
		eval,
	)
}

/// Fast zero-isosurface extraction directly from a pre-evaluated rectilinear scalar grid.
///
/// Avoids rebuilding axis coordinates, coarse block culling, binary-search lookups, and
/// iterative edge bisection: along any axis-aligned grid edge, trilinear interpolation is
/// exact linear interpolation between the two endpoint node values.
///
/// When `compute_normals` is `false` and `mode` is `SdfExtractMode::SurfaceNets`, skips
/// per-edge central-difference gradient computation (useful when the caller recomputes
/// smooth vertex normals immediately afterward).
pub fn extract_sdf_mesh_from_grid(
	xs: &[f32],
	ys: &[f32],
	zs: &[f32],
	values: &[f32],
	mode: SdfExtractMode,
	compute_normals: bool,
) -> SdfMeshData {
	let nx = xs.len() - 1;
	let ny = ys.len() - 1;
	let nz = zs.len() - 1;
	let stride_x = (ny + 1) * (nz + 1);
	let stride_y = nz + 1;
	let node_idx = |ix: usize, iy: usize, iz: usize| -> usize {
		ix * stride_x + iy * stride_y + iz
	};
	let node_pos = |ix: usize, iy: usize, iz: usize| -> [f32; 3] {
		[xs[ix], ys[iy], zs[iz]]
	};
	let min_step = |coords: &[f32]| -> f32 {
		coords.windows(2).map(|w| w[1] - w[0]).fold(f32::INFINITY, f32::min)
	};
	let max_step = |coords: &[f32]| -> f32 {
		coords.windows(2).map(|w| w[1] - w[0]).fold(0.0f32, f32::max)
	};
	let (min_dx, max_dx) = (min_step(xs), max_step(xs));
	let (min_dy, max_dy) = (min_step(ys), max_step(ys));
	let (min_dz, max_dz) = (min_step(zs), max_step(zs));

	// Parallel scan across X slices for sign-changing surface cells.
	let surface_cells: Vec<(usize, usize, usize)> = (0..nx)
		.into_par_iter()
		.flat_map_iter(|ix| {
			let mut local = Vec::new();
			for iy in 0..ny {
				for iz in 0..nz {
					let mut any_neg = false;
					let mut any_pos = false;
					let mut all_valid = true;
					for &[cx, cy, cz] in &CUBE_CORNERS {
						let v = values[node_idx(ix + cx, iy + cy, iz + cz)];
						if !v.is_finite() {
							all_valid = false;
							break;
						}
						if v < 0.0 {
							any_neg = true;
						} else {
							any_pos = true;
						}
					}
					if all_valid && any_neg && any_pos {
						local.push((ix, iy, iz));
					}
				}
			}
			local.into_iter()
		})
		.collect();

	// Central-difference gradient directly from adjacent rectilinear grid nodes.
	let grid_grad = |ix: usize, iy: usize, iz: usize| -> [f32; 3] {
		let gx = if ix > 0 && ix < nx {
			(values[node_idx(ix + 1, iy, iz)] - values[node_idx(ix - 1, iy, iz)])
				/ (xs[ix + 1] - xs[ix - 1]).max(1e-8)
		} else if ix < nx {
			(values[node_idx(ix + 1, iy, iz)] - values[node_idx(ix, iy, iz)])
				/ (xs[ix + 1] - xs[ix]).max(1e-8)
		} else {
			(values[node_idx(ix, iy, iz)] - values[node_idx(ix - 1, iy, iz)])
				/ (xs[ix] - xs[ix - 1]).max(1e-8)
		};
		let gy = if iy > 0 && iy < ny {
			(values[node_idx(ix, iy + 1, iz)] - values[node_idx(ix, iy - 1, iz)])
				/ (ys[iy + 1] - ys[iy - 1]).max(1e-8)
		} else if iy < ny {
			(values[node_idx(ix, iy + 1, iz)] - values[node_idx(ix, iy, iz)])
				/ (ys[iy + 1] - ys[iy]).max(1e-8)
		} else {
			(values[node_idx(ix, iy, iz)] - values[node_idx(ix, iy - 1, iz)])
				/ (ys[iy] - ys[iy - 1]).max(1e-8)
		};
		let gz = if iz > 0 && iz < nz {
			(values[node_idx(ix, iy, iz + 1)] - values[node_idx(ix, iy, iz - 1)])
				/ (zs[iz + 1] - zs[iz - 1]).max(1e-8)
		} else if iz < nz {
			(values[node_idx(ix, iy, iz + 1)] - values[node_idx(ix, iy, iz)])
				/ (zs[iz + 1] - zs[iz]).max(1e-8)
		} else {
			(values[node_idx(ix, iy, iz)] - values[node_idx(ix, iy, iz - 1)])
				/ (zs[iz] - zs[iz - 1]).max(1e-8)
		};
		let len = (gx * gx + gy * gy + gz * gz).sqrt();
		if len > 1e-8 { [gx / len, gy / len, gz / len] } else { [0.0, 1.0, 0.0] }
	};

	let need_grads = compute_normals || matches!(mode, SdfExtractMode::DualContouring);
	let cell_components: Vec<([u8; 12], Vec<([f32; 3], [f32; 3])>)> = surface_cells
		.par_iter()
		.map(|&(ix, iy, iz)| {
			let mut corner_vals = [0.0f32; 8];
			for (ci, &[cx, cy, cz]) in CUBE_CORNERS.iter().enumerate() {
				corner_vals[ci] = values[node_idx(ix + cx, iy + cy, iz + cz)];
			}
			let (comp_map, num_comp) = decompose_cell_edge_components(&corner_vals);
			let cmin = [xs[ix], ys[iy], zs[iz]];
			let cmax = [xs[ix + 1], ys[iy + 1], zs[iz + 1]];
			let mut edge_crossings = [([0.0f32; 3], [0.0f32; 3]); 12];
			let mut has_edge = [false; 12];
			for (e_idx, &[e0, e1]) in CUBE_EDGES.iter().enumerate() {
				let d0 = corner_vals[e0];
				let d1 = corner_vals[e1];
				if (d0 < 0.0) != (d1 < 0.0) {
					let c0 = CUBE_CORNERS[e0];
					let c1 = CUBE_CORNERS[e1];
					let t = (d0 / (d0 - d1)).clamp(0.0, 1.0);
					let p0 = node_pos(ix + c0[0], iy + c0[1], iz + c0[2]);
					let p1 = node_pos(ix + c1[0], iy + c1[1], iz + c1[2]);
					let p = [
						p0[0] + (p1[0] - p0[0]) * t,
						p0[1] + (p1[1] - p0[1]) * t,
						p0[2] + (p1[2] - p0[2]) * t,
					];
					let n = if need_grads {
						let g0 = grid_grad(ix + c0[0], iy + c0[1], iz + c0[2]);
						let g1 = grid_grad(ix + c1[0], iy + c1[1], iz + c1[2]);
						let gx = g0[0] + (g1[0] - g0[0]) * t;
						let gy = g0[1] + (g1[1] - g0[1]) * t;
						let gz = g0[2] + (g1[2] - g0[2]) * t;
						let gl = (gx * gx + gy * gy + gz * gz).sqrt();
						if gl > 1e-8 { [gx / gl, gy / gl, gz / gl] } else { [0.0, 1.0, 0.0] }
					} else {
						[0.0, 1.0, 0.0]
					};
					edge_crossings[e_idx] = (p, n);
					has_edge[e_idx] = true;
				}
			}
			let mut verts = Vec::with_capacity(num_comp);
			let mut crossings = Vec::with_capacity(6);
			for c in 0..num_comp {
				crossings.clear();
				for e_idx in 0..12 {
					if has_edge[e_idx] && comp_map[e_idx] as usize == c {
						crossings.push(edge_crossings[e_idx]);
					}
				}
				let v = match mode {
					SdfExtractMode::DualContouring => {
						solve_cell_qef_from_crossings(cmin, cmax, &crossings)
					}
					SdfExtractMode::SurfaceNets => solve_cell_surface_nets(&crossings),
				};
				verts.push(v);
			}
			(comp_map, verts)
		})
		.collect();

	let cell_idx = |ix: usize, iy: usize, iz: usize| -> usize {
		(ix * ny + iy) * nz + iz
	};
	let mut cell_to_active = vec![u32::MAX; nx * ny * nz];
	let mut cell_edge_vtx: Vec<[u32; 12]> = Vec::with_capacity(surface_cells.len());
	let mut positions = Vec::with_capacity(surface_cells.len());
	let mut normals = Vec::with_capacity(surface_cells.len());
	for (&(ix, iy, iz), (comp_map, verts)) in surface_cells.iter().zip(&cell_components) {
		let base_v = positions.len() as u32;
		for &(pos, norm) in verts {
			positions.push(pos);
			normals.push(norm);
		}
		let mut ev = [u32::MAX; 12];
		for e_idx in 0..12 {
			let c = comp_map[e_idx];
			if c != u8::MAX {
				ev[e_idx] = base_v + c as u32;
			}
		}
		let active_id = cell_edge_vtx.len() as u32;
		cell_edge_vtx.push(ev);
		cell_to_active[cell_idx(ix, iy, iz)] = active_id;
	}
	let get_edge_vtx = |ix: usize, iy: usize, iz: usize, local_edge: usize| -> u32 {
		let aid = cell_to_active[cell_idx(ix, iy, iz)];
		if aid == u32::MAX { u32::MAX } else { cell_edge_vtx[aid as usize][local_edge] }
	};

	let mut indices = Vec::with_capacity(surface_cells.len() * 2);
	let mut emit_quad = |q: [u32; 4], flip: bool| {
		if q.iter().any(|&v| v == u32::MAX) {
			return;
		}
		let [a, b, c, d] = if flip { [q[0], q[3], q[2], q[1]] } else { q };
		if dist_sq(positions[a as usize], positions[c as usize])
			<= dist_sq(positions[b as usize], positions[d as usize])
		{
			indices.push([a, b, c]);
			indices.push([a, c, d]);
		} else {
			indices.push([b, c, d]);
			indices.push([b, d, a]);
		}
	};

	for ix in 0..nx {
		for iy in 1..ny {
			for iz in 1..nz {
				let d0 = values[node_idx(ix, iy, iz)];
				let d1 = values[node_idx(ix + 1, iy, iz)];
				if d0.is_finite() && d1.is_finite() && (d0 < 0.0) != (d1 < 0.0) {
					let q = [
						get_edge_vtx(ix, iy - 1, iz - 1, 3),
						get_edge_vtx(ix, iy, iz - 1, 2),
						get_edge_vtx(ix, iy, iz, 0),
						get_edge_vtx(ix, iy - 1, iz, 1),
					];
					emit_quad(q, d0 >= 0.0);
				}
			}
		}
	}
	for ix in 1..nx {
		for iy in 0..ny {
			for iz in 1..nz {
				let d0 = values[node_idx(ix, iy, iz)];
				let d1 = values[node_idx(ix, iy + 1, iz)];
				if d0.is_finite() && d1.is_finite() && (d0 < 0.0) != (d1 < 0.0) {
					let q = [
						get_edge_vtx(ix - 1, iy, iz - 1, 7),
						get_edge_vtx(ix - 1, iy, iz, 5),
						get_edge_vtx(ix, iy, iz, 4),
						get_edge_vtx(ix, iy, iz - 1, 6),
					];
					emit_quad(q, d0 >= 0.0);
				}
			}
		}
	}
	for ix in 1..nx {
		for iy in 1..ny {
			for iz in 0..nz {
				let d0 = values[node_idx(ix, iy, iz)];
				let d1 = values[node_idx(ix, iy, iz + 1)];
				if d0.is_finite() && d1.is_finite() && (d0 < 0.0) != (d1 < 0.0) {
					let q = [
						get_edge_vtx(ix - 1, iy - 1, iz, 11),
						get_edge_vtx(ix, iy - 1, iz, 10),
						get_edge_vtx(ix, iy, iz, 8),
						get_edge_vtx(ix - 1, iy, iz, 9),
					];
					emit_quad(q, d0 >= 0.0);
				}
			}
		}
	}

	SdfMeshData {
		positions,
		normals,
		indices,
		grid_res: [nx, ny, nz],
		min_voxel: [min_dx, min_dy, min_dz],
		max_voxel: [max_dx, max_dy, max_dz],
	}
}

/// Parallel variant of [`extract_sdf_mesh_refined`] for thread-safe (`Sync`) field closures.
/// Uses `rayon` for coarse sampling, active-block evaluation, edge bisection, and gradients.
pub fn extract_sdf_mesh_refined_parallel<F>(
	min: [f32; 3],
	max: [f32; 3],
	res: [usize; 3],
	refine: &[SdfRefineBox],
	mode: SdfExtractMode,
	eval: F,
) -> SdfMeshData
where
	F: Fn([f32; 3]) -> f32 + Sync,
{
	extract_sdf_mesh_refined_inner(
		min,
		max,
		res,
		refine,
		mode,
		None,
		|_| 0.0,
		Some(&eval),
	)
}

/// Extracts a watertight triangle mesh with optional axis-aligned local refinement boxes
/// using either Dual Contouring or Naive Surface Nets vertex placement.
pub fn extract_sdf_mesh_refined<F>(
	min: [f32; 3],
	max: [f32; 3],
	res: [usize; 3],
	refine: &[SdfRefineBox],
	mode: SdfExtractMode,
	jit: Option<&SdfJit<'_>>,
	fallback_eval: F,
) -> SdfMeshData
where
	F: FnMut([f32; 3]) -> f32,
{
	extract_sdf_mesh_refined_inner(min, max, res, refine, mode, jit, fallback_eval, None)
}

#[allow(clippy::too_many_arguments)]
fn extract_sdf_mesh_refined_inner<F>(
	min: [f32; 3],
	max: [f32; 3],
	res: [usize; 3],
	refine: &[SdfRefineBox],
	mode: SdfExtractMode,
	jit: Option<&SdfJit<'_>>,
	mut fallback_eval: F,
	par_eval: Option<&(dyn Fn([f32; 3]) -> f32 + Sync)>,
) -> SdfMeshData
where
	F: FnMut([f32; 3]) -> f32,
{
	let (xs, min_dx, max_dx) = build_axis_coords(min[0], max[0], res[0], 0, refine);
	let (ys, min_dy, max_dy) = build_axis_coords(min[1], max[1], res[1], 1, refine);
	let (zs, min_dz, max_dz) = build_axis_coords(min[2], max[2], res[2], 2, refine);
	let nx = xs.len() - 1;
	let ny = ys.len() - 1;
	let nz = zs.len() - 1;

	let stride_x = (ny + 1) * (nz + 1);
	let stride_y = nz + 1;
	let node_idx = |ix: usize, iy: usize, iz: usize| -> usize {
		ix * stride_x + iy * stride_y + iz
	};
	let node_pos = |ix: usize, iy: usize, iz: usize| -> [f32; 3] {
		[xs[ix], ys[iy], zs[iz]]
	};

	// Coarse 8x8x8 block culling to skip empty space
	const BLOCK: usize = 8;
	let bnx = nx.div_ceil(BLOCK);
	let bny = ny.div_ceil(BLOCK);
	let bnz = nz.div_ceil(BLOCK);

	let total_nodes = (nx + 1) * (ny + 1) * (nz + 1);
	let mut values = vec![f32::NAN; total_nodes];
	let mut active_nodes = vec![false; total_nodes];

	// Evaluate coarse block corners first
	let mut coarse_coords = Vec::with_capacity((bnx + 1) * (bny + 1) * (bnz + 1));
	for bx in 0..=bnx {
		let ix = (bx * BLOCK).min(nx);
		for by in 0..=bny {
			let iy = (by * BLOCK).min(ny);
			for bz in 0..=bnz {
				let iz = (bz * BLOCK).min(nz);
				coarse_coords.push((ix, iy, iz));
			}
		}
	}
	let coarse_vals: Vec<f32> = if let Some(j) = jit {
		coarse_coords.par_iter().map(|&(ix, iy, iz)| j.eval(node_pos(ix, iy, iz))).collect()
	} else if let Some(pe) = par_eval {
		coarse_coords.par_iter().map(|&(ix, iy, iz)| pe(node_pos(ix, iy, iz))).collect()
	} else {
		coarse_coords.iter().map(|&(ix, iy, iz)| fallback_eval(node_pos(ix, iy, iz))).collect()
	};
	for (&(ix, iy, iz), &val) in coarse_coords.iter().zip(&coarse_vals) {
		values[node_idx(ix, iy, iz)] = val;
	}

	// Mark nodes in potentially active blocks
	let c_stride_x = (bny + 1) * (bnz + 1);
	let c_stride_y = bnz + 1;
	let c_idx = |bx: usize, by: usize, bz: usize| -> usize {
		bx * c_stride_x + by * c_stride_y + bz
	};
	for bx in 0..bnx {
		let x0 = bx * BLOCK;
		let x1 = ((bx + 1) * BLOCK).min(nx);
		for by in 0..bny {
			let y0 = by * BLOCK;
			let y1 = ((by + 1) * BLOCK).min(ny);
			for bz in 0..bnz {
				let z0 = bz * BLOCK;
				let z1 = ((bz + 1) * BLOCK).min(nz);
				if let Some(j) = jit {
					if let Some(reg) = j.regions {
						if !reg.box_has_active_region([xs[x0], ys[y0], zs[z0]], [xs[x1], ys[y1], zs[z1]]) {
							continue;
						}
					}
				}
				let mut any_neg = false;
				let mut any_pos = false;
				let mut min_abs = f32::INFINITY;
				for dx_b in 0..=1 {
					for dy_b in 0..=1 {
						for dz_b in 0..=1 {
							let v = coarse_vals[c_idx(bx + dx_b, by + dy_b, bz + dz_b)];
							if v < 0.0 {
								any_neg = true;
							} else {
								any_pos = true;
							}
							min_abs = min_abs.min(v.abs());
						}
					}
				}
				let block_diag = ((xs[x1] - xs[x0]).powi(2)
					+ (ys[y1] - ys[y0]).powi(2)
					+ (zs[z1] - zs[z0]).powi(2))
				.sqrt();
				if (any_neg && any_pos) || min_abs <= block_diag * 1.75 {
					for ix in x0..=x1 {
						for iy in y0..=y1 {
							for iz in z0..=z1 {
								let idx = node_idx(ix, iy, iz);
								if values[idx].is_nan() {
									active_nodes[idx] = true;
								}
							}
						}
					}
				}
			}
		}
	}

	let to_eval: Vec<(usize, usize, usize, usize)> = (0..=nx)
		.flat_map(|ix| {
			(0..=ny).flat_map(move |iy| {
				(0..=nz).map(move |iz| (ix, iy, iz, ix * stride_x + iy * stride_y + iz))
			})
		})
		.filter(|&(_, _, _, idx)| active_nodes[idx])
		.collect();

	let eval_results: Vec<f32> = if let Some(j) = jit {
		to_eval.par_iter().map(|&(ix, iy, iz, _)| j.eval(node_pos(ix, iy, iz))).collect()
	} else if let Some(pe) = par_eval {
		to_eval.par_iter().map(|&(ix, iy, iz, _)| pe(node_pos(ix, iy, iz))).collect()
	} else {
		to_eval.iter().map(|&(ix, iy, iz, _)| fallback_eval(node_pos(ix, iy, iz))).collect()
	};
	for (&(_, _, _, idx), &val) in to_eval.iter().zip(&eval_results) {
		values[idx] = val;
	}

	// Find active surface cells (8 finite corners with mixed signs)
	let mut surface_cells = Vec::new();
	for ix in 0..nx {
		for iy in 0..ny {
			for iz in 0..nz {
				let mut any_neg = false;
				let mut any_pos = false;
				let mut all_valid = true;
				for &[cx, cy, cz] in &CUBE_CORNERS {
					let v = values[node_idx(ix + cx, iy + cy, iz + cz)];
					if !v.is_finite() {
						all_valid = false;
						break;
					}
					if v < 0.0 {
						any_neg = true;
					} else {
						any_pos = true;
					}
				}
				if all_valid && any_neg && any_pos {
					surface_cells.push((ix, iy, iz));
				}
			}
		}
	}

	// Deduplicate sign-changing grid edges across adjacent cells so each
	// crossing bisection and finite-difference gradient is evaluated once
	// instead of up to 4 times.
	struct EdgeTask {
		p0: [f32; 3],
		d0: f32,
		p1: [f32; 3],
		grad_h: f32,
	}
	let mut edge_map: std::collections::HashMap<u64, usize> =
		std::collections::HashMap::with_capacity(surface_cells.len() * 3);
	let mut edge_tasks: Vec<EdgeTask> = Vec::with_capacity(surface_cells.len() * 3);
	let mut cell_edge_indices: Vec<[u32; 12]> = Vec::with_capacity(surface_cells.len());

	for &(ix, iy, iz) in &surface_cells {
		let cell_min = (xs[ix + 1] - xs[ix]).min(ys[iy + 1] - ys[iy]).min(zs[iz + 1] - zs[iz]);
		let grad_h = (cell_min * 0.01).max(1e-5);
		let mut edge_ids = [u32::MAX; 12];
		for (e_idx, &[e0, e1]) in CUBE_EDGES.iter().enumerate() {
			let c0 = CUBE_CORNERS[e0];
			let c1 = CUBE_CORNERS[e1];
			let n0 = node_idx(ix + c0[0], iy + c0[1], iz + c0[2]);
			let n1 = node_idx(ix + c1[0], iy + c1[1], iz + c1[2]);
			let d0 = values[n0];
			let d1 = values[n1];
			if (d0 < 0.0) != (d1 < 0.0) {
				let axis = (e_idx / 4) as u64;
				let key = ((n0 as u64) << 2) | axis;
				let eid = match edge_map.get(&key) {
					Some(&existing) => {
						if grad_h < edge_tasks[existing].grad_h {
							edge_tasks[existing].grad_h = grad_h;
						}
						existing
					}
					None => {
						let id = edge_tasks.len();
						edge_map.insert(key, id);
						edge_tasks.push(EdgeTask {
							p0: node_pos(ix + c0[0], iy + c0[1], iz + c0[2]),
							d0,
							p1: node_pos(ix + c1[0], iy + c1[1], iz + c1[2]),
							grad_h,
						});
						id
					}
				};
				edge_ids[e_idx] = eid as u32;
			}
		}
		cell_edge_indices.push(edge_ids);
	}
	drop(edge_map);

	let edge_crossings: Vec<([f32; 3], [f32; 3])> = if let Some(j) = jit {
		edge_tasks
			.par_iter()
			.map(|task| {
				let mut eval = |p| j.eval(p);
				let p = bisect_edge(&mut eval, task.p0, task.d0, task.p1);
				let n = eval_gradient(&mut eval, p, task.grad_h);
				(p, n)
			})
			.collect()
	} else if let Some(pe) = par_eval {
		edge_tasks
			.par_iter()
			.map(|task| {
				let mut eval = |p| pe(p);
				let p = bisect_edge(&mut eval, task.p0, task.d0, task.p1);
				let n = eval_gradient(&mut eval, p, task.grad_h);
				(p, n)
			})
			.collect()
	} else {
		edge_tasks
			.iter()
			.map(|task| {
				let p = bisect_edge(&mut fallback_eval, task.p0, task.d0, task.p1);
				let n = eval_gradient(&mut fallback_eval, p, task.grad_h);
				(p, n)
			})
			.collect()
	};

	// Manifold cell decomposition: split ambiguous saddle cells into one vertex per
	// connected sign-change component so opposing surface sheets never pinch together.
	let cell_components: Vec<([u8; 12], Vec<([f32; 3], [f32; 3])>)> = surface_cells
		.par_iter()
		.zip(cell_edge_indices.par_iter())
		.map(|(&(ix, iy, iz), edge_ids)| {
			let mut corner_vals = [0.0f32; 8];
			for (ci, &[cx, cy, cz]) in CUBE_CORNERS.iter().enumerate() {
				corner_vals[ci] = values[node_idx(ix + cx, iy + cy, iz + cz)];
			}
			let (comp_map, num_comp) = decompose_cell_edge_components(&corner_vals);
			let cmin = [xs[ix], ys[iy], zs[iz]];
			let cmax = [xs[ix + 1], ys[iy + 1], zs[iz + 1]];
			let mut verts = Vec::with_capacity(num_comp);
			let mut crossings = Vec::with_capacity(6);
			for c in 0..num_comp {
				crossings.clear();
				for e_idx in 0..12 {
					if comp_map[e_idx] as usize == c {
						let eid = edge_ids[e_idx];
						if eid != u32::MAX {
							crossings.push(edge_crossings[eid as usize]);
						}
					}
				}
				let v = match mode {
					SdfExtractMode::DualContouring => {
						solve_cell_qef_from_crossings(cmin, cmax, &crossings)
					}
					SdfExtractMode::SurfaceNets => solve_cell_surface_nets(&crossings),
				};
				verts.push(v);
			}
			(comp_map, verts)
		})
		.collect();

	let cell_idx = |ix: usize, iy: usize, iz: usize| -> usize {
		(ix * ny + iy) * nz + iz
	};
	let mut cell_to_active = vec![u32::MAX; nx * ny * nz];
	let mut cell_edge_vtx: Vec<[u32; 12]> = Vec::with_capacity(surface_cells.len());
	let mut positions = Vec::with_capacity(surface_cells.len());
	let mut normals = Vec::with_capacity(surface_cells.len());
	for (&(ix, iy, iz), (comp_map, verts)) in surface_cells.iter().zip(&cell_components) {
		let base_v = positions.len() as u32;
		for &(pos, norm) in verts {
			positions.push(pos);
			normals.push(norm);
		}
		let mut ev = [u32::MAX; 12];
		for e_idx in 0..12 {
			let c = comp_map[e_idx];
			if c != u8::MAX {
				ev[e_idx] = base_v + c as u32;
			}
		}
		let active_id = cell_edge_vtx.len() as u32;
		cell_edge_vtx.push(ev);
		cell_to_active[cell_idx(ix, iy, iz)] = active_id;
	}
	let get_edge_vtx = |ix: usize, iy: usize, iz: usize, local_edge: usize| -> u32 {
		let aid = cell_to_active[cell_idx(ix, iy, iz)];
		if aid == u32::MAX {
			u32::MAX
		} else {
			cell_edge_vtx[aid as usize][local_edge]
		}
	};

	let mut indices = Vec::with_capacity(surface_cells.len() * 2);
	let mut emit_quad = |q: [u32; 4], flip: bool| {
		if q.iter().any(|&v| v == u32::MAX) {
			return;
		}
		let [a, b, c, d] = if flip { [q[0], q[3], q[2], q[1]] } else { q };
		if dist_sq(positions[a as usize], positions[c as usize])
			<= dist_sq(positions[b as usize], positions[d as usize])
		{
			indices.push([a, b, c]);
			indices.push([a, c, d]);
		} else {
			indices.push([b, c, d]);
			indices.push([b, d, a]);
		}
	};

	// Interior X-edges
	for ix in 0..nx {
		for iy in 1..ny {
			for iz in 1..nz {
				let d0 = values[node_idx(ix, iy, iz)];
				let d1 = values[node_idx(ix + 1, iy, iz)];
				if d0.is_finite() && d1.is_finite() && (d0 < 0.0) != (d1 < 0.0) {
					let q = [
						get_edge_vtx(ix, iy - 1, iz - 1, 3),
						get_edge_vtx(ix, iy, iz - 1, 2),
						get_edge_vtx(ix, iy, iz, 0),
						get_edge_vtx(ix, iy - 1, iz, 1),
					];
					emit_quad(q, d0 >= 0.0);
				}
			}
		}
	}

	// Interior Y-edges
	for ix in 1..nx {
		for iy in 0..ny {
			for iz in 1..nz {
				let d0 = values[node_idx(ix, iy, iz)];
				let d1 = values[node_idx(ix, iy + 1, iz)];
				if d0.is_finite() && d1.is_finite() && (d0 < 0.0) != (d1 < 0.0) {
					let q = [
						get_edge_vtx(ix - 1, iy, iz - 1, 7),
						get_edge_vtx(ix - 1, iy, iz, 5),
						get_edge_vtx(ix, iy, iz, 4),
						get_edge_vtx(ix, iy, iz - 1, 6),
					];
					emit_quad(q, d0 >= 0.0);
				}
			}
		}
	}

	// Interior Z-edges
	for ix in 1..nx {
		for iy in 1..ny {
			for iz in 0..nz {
				let d0 = values[node_idx(ix, iy, iz)];
				let d1 = values[node_idx(ix, iy, iz + 1)];
				if d0.is_finite() && d1.is_finite() && (d0 < 0.0) != (d1 < 0.0) {
					let q = [
						get_edge_vtx(ix - 1, iy - 1, iz, 11),
						get_edge_vtx(ix, iy - 1, iz, 10),
						get_edge_vtx(ix, iy, iz, 8),
						get_edge_vtx(ix - 1, iy, iz, 9),
					];
					emit_quad(q, d0 >= 0.0);
				}
			}
		}
	}

	SdfMeshData {
		positions,
		normals,
		indices,
		grid_res: [nx, ny, nz],
		min_voxel: [min_dx, min_dy, min_dz],
		max_voxel: [max_dx, max_dy, max_dz],
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn test_isotropic_grid_resolution() {
		let counts = isotropic_grid_resolution([-1.0, -0.5, -2.0], [1.0, 0.5, 2.0], 40);
		assert_eq!(counts, [20, 10, 40]);
	}

	#[test]
	fn test_anisotropic_dual_contouring_sphere() {
		let min = [-1.0, -1.0, -1.0];
		let max = [1.0, 1.0, 1.0];
		let sphere = |p: [f32; 3]| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 0.65;

		let low = extract_dual_contouring(min, max, [8, 8, 8], None, sphere);
		let aniso = extract_dual_contouring(min, max, [8, 16, 32], None, sphere);

		assert!(!low.positions.is_empty());
		assert!(!low.indices.is_empty());
		assert!(
			aniso.positions.len() > low.positions.len(),
			"anisotropic higher-res mesh ({}) should have more vertices than isotropic low-res ({})",
			aniso.positions.len(),
			low.positions.len()
		);
		for p in &aniso.positions {
			assert!(p[0] >= min[0] && p[0] <= max[0]);
			assert!(p[1] >= min[1] && p[1] <= max[1]);
			assert!(p[2] >= min[2] && p[2] <= max[2]);
		}
		for n in &aniso.normals {
			let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
			assert!((len - 1.0).abs() < 1e-3, "normal should be unit length, got {len}");
		}
		let vcount = aniso.positions.len() as u32;
		for tri in &aniso.indices {
			assert!(tri[0] < vcount && tri[1] < vcount && tri[2] < vcount);
		}
	}

	#[test]
	fn test_refined_dual_contouring_sphere() {
		let min = [-1.0, -1.0, -1.0];
		let max = [1.0, 1.0, 1.0];
		let sphere = |p: [f32; 3]| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - 0.65;
		let refine = [SdfRefineBox {
			min: [-0.2, -0.2, 0.4],
			max: [0.2, 0.2, 0.8],
			scale: 3,
		}];
		let base = extract_dual_contouring(min, max, [12, 12, 12], None, sphere);
		let fine = extract_dual_contouring_refined(min, max, [12, 12, 12], &refine, None, sphere);

		assert!(fine.positions.len() > base.positions.len());
		assert!(fine.min_voxel[2] < fine.max_voxel[2]);
		assert!(fine.grid_res[2] > 12);
		let vcount = fine.positions.len() as u32;
		for tri in &fine.indices {
			assert!(tri[0] < vcount && tri[1] < vcount && tri[2] < vcount);
		}
	}

	#[test]
	fn test_manifold_surface_nets_diagonal_saddle_is_watertight() {
		// Two diagonally touching spheres force ambiguous saddle cells where standard
		// single-vertex-per-cell Surface Nets emits pinched non-manifold edges.
		let min = [-1.0, -1.0, -1.0];
		let max = [1.0, 1.0, 1.0];
		let two_spheres = |p: [f32; 3]| {
			let d1 = ((p[0] - 0.30).powi(2) + (p[1] - 0.30).powi(2) + (p[2] - 0.30).powi(2)).sqrt() - 0.515;
			let d2 = ((p[0] + 0.30).powi(2) + (p[1] + 0.30).powi(2) + (p[2] + 0.30).powi(2)).sqrt() - 0.515;
			d1.min(d2)
		};
		let mesh = extract_sdf_mesh_refined(
			min,
			max,
			[12, 12, 12],
			&[],
			SdfExtractMode::SurfaceNets,
			None,
			two_spheres,
		);
		let mut edge_counts: std::collections::HashMap<(u32, u32), usize> =
			std::collections::HashMap::new();
		for tri in &mesh.indices {
			for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
				let key = (a.min(b), a.max(b));
				*edge_counts.entry(key).or_insert(0) += 1;
			}
		}
		let boundary = edge_counts.values().filter(|&&c| c == 1).count();
		let non_manifold = edge_counts.values().filter(|&&c| c > 2).count();
		assert_eq!(boundary, 0, "expected 0 boundary edges, got {boundary}");
		assert_eq!(non_manifold, 0, "expected 0 non-manifold edges, got {non_manifold}");
	}
}

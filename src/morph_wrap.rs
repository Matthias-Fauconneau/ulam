//! Narrow-band mesh morphological closing and skin-wrap extraction via separable 3D EDT.
//!
//! Computes an approximate unsigned distance band around any triangle soup (watertight or not),
//! applies a morphological closing (dilate by `r_bridge`, then erode by `r_bridge - thickness`)
//! using the exact Felzenszwalb-Huttenlocher separable 3D squared Euclidean Distance Transform,
//! guarantees `sd <= d_mesh - thickness` inside the narrow band, and extracts a clean triangle
//! surface via Naive Surface Nets with topological non-manifold edge repair.

use rayon::prelude::*;
use crate::{
	remesh::resolve_non_manifold_edges,
	sdf::{extract_sdf_mesh_refined, SdfExtractMode},
	surface::{PbrMaterial, SubMesh, Surface},
};

const INF: f32 = 1e12;

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	[a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
	a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Exact squared Euclidean distance from point `p` to triangle `(a, b, c)` (Ericson, RTCD).
fn dist_sq_point_triangle(p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
	let ab = sub3(b, a);
	let ac = sub3(c, a);
	let ap = sub3(p, a);
	let d1 = dot3(ab, ap);
	let d2 = dot3(ac, ap);
	if d1 <= 0.0 && d2 <= 0.0 {
		return dot3(ap, ap);
	}

	let bp = sub3(p, b);
	let d3 = dot3(ab, bp);
	let d4 = dot3(ac, bp);
	if d3 >= 0.0 && d4 <= d3 {
		return dot3(bp, bp);
	}

	let vc = d1 * d4 - d3 * d2;
	if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
		let v = d1 / (d1 - d3);
		let proj = [a[0] + v * ab[0] - p[0], a[1] + v * ab[1] - p[1], a[2] + v * ab[2] - p[2]];
		return dot3(proj, proj);
	}

	let cp = sub3(p, c);
	let d5 = dot3(ab, cp);
	let d6 = dot3(ac, cp);
	if d6 >= 0.0 && d5 <= d6 {
		return dot3(cp, cp);
	}

	let vb = d5 * d2 - d1 * d6;
	if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
		let w = d2 / (d2 - d6);
		let proj = [a[0] + w * ac[0] - p[0], a[1] + w * ac[1] - p[1], a[2] + w * ac[2] - p[2]];
		return dot3(proj, proj);
	}

	let va = d3 * d6 - d5 * d4;
	if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
		let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
		let bc = sub3(c, b);
		let proj = [b[0] + w * bc[0] - p[0], b[1] + w * bc[1] - p[1], b[2] + w * bc[2] - p[2]];
		return dot3(proj, proj);
	}

	let denom = 1.0 / (va + vb + vc).max(1e-20);
	let v = vb * denom;
	let w = vc * denom;
	let proj = [
		a[0] + ab[0] * v + ac[0] * w - p[0],
		a[1] + ab[1] * v + ac[1] * w - p[1],
		a[2] + ab[2] * v + ac[2] * w - p[2],
	];
	dot3(proj, proj)
}

/// 1D squared Euclidean Distance Transform (Felzenszwalb & Huttenlocher 2012) with spacing `h`.
fn edt_1d(f: &[f32], h: f32, out: &mut [f32], v: &mut Vec<usize>, z: &mut Vec<f32>) {
	let n = f.len();
	let h2 = h * h;
	v.clear();
	z.clear();

	// Find first finite sample
	let mut first = None;
	for (i, &val) in f.iter().enumerate() {
		if val < INF * 0.5 {
			first = Some(i);
			break;
		}
	}
	let Some(start) = first else {
		for o in out.iter_mut() {
			*o = INF;
		}
		return;
	};

	v.push(start);
	z.push(f32::NEG_INFINITY);
	z.push(f32::INFINITY);

	for q in (start + 1)..n {
		if f[q] >= INF * 0.5 {
			continue;
		}
		let qf = q as f32;
		let fq = f[q];
		let mut k = v.len() - 1;
		let s = loop {
			let vk = v[k];
			let vf = vk as f32;
			let num = (fq + qf * qf * h2) - (f[vk] + vf * vf * h2);
			let den = 2.0 * (qf - vf) * h2;
			let intersect = num / den;
			if intersect <= z[k] {
				if k == 0 {
					v.pop();
					z.pop();
					break f32::NEG_INFINITY;
				}
				v.pop();
				z.pop();
				k -= 1;
			} else {
				break intersect;
			}
		};
		if v.is_empty() {
			v.push(q);
			z[0] = f32::NEG_INFINITY;
			z.push(f32::INFINITY);
		} else {
			let last = z.len() - 1;
			z[last] = s;
			v.push(q);
			z.push(f32::INFINITY);
		}
	}

	let mut k = 0usize;
	for q in 0..n {
		let qf = q as f32;
		while z[k + 1] < qf {
			k += 1;
		}
		let vk = v[k];
		let dq = qf - vk as f32;
		out[q] = dq * dq * h2 + f[vk];
	}
}

/// Runs an exact separable 3D squared EDT on a grid of size `(nx, ny, nz)` with spacing `(dx, dy, dz)`.
fn edt_3d(field: &mut [f32], nx: usize, ny: usize, nz: usize, dx: f32, dy: f32, dz: f32) {
	let stride_x = ny * nz;
	let stride_y = nz;

	// Pass 1: Z axis (contiguous rows)
	let mut buf_z = vec![0.0f32; field.len()];
	buf_z
		.par_chunks_mut(nz)
		.zip(field.par_chunks(nz))
		.for_each(|(out_row, in_row)| {
			let mut v = Vec::with_capacity(nz);
			let mut z = Vec::with_capacity(nz + 1);
			edt_1d(in_row, dz, out_row, &mut v, &mut z);
		});

	// Pass 2: Y axis
	let mut buf_y = vec![0.0f32; field.len()];
	buf_y
		.par_chunks_mut(stride_x)
		.enumerate()
		.for_each(|(ix, out_slice)| {
			let base = ix * stride_x;
			let mut col_in = vec![0.0f32; ny];
			let mut col_out = vec![0.0f32; ny];
			let mut v = Vec::with_capacity(ny);
			let mut z = Vec::with_capacity(ny + 1);
			for iz in 0..nz {
				for iy in 0..ny {
					col_in[iy] = buf_z[base + iy * stride_y + iz];
				}
				edt_1d(&col_in, dy, &mut col_out, &mut v, &mut z);
				for iy in 0..ny {
					out_slice[iy * stride_y + iz] = col_out[iy];
				}
			}
		});
	drop(buf_z);

	// Pass 3: X axis
	let yz_total = ny * nz;
	let mut out_x = vec![0.0f32; field.len()];
	let col_results: Vec<(usize, Vec<f32>)> = (0..yz_total)
		.into_par_iter()
		.map(|yz| {
			let mut col_in = vec![0.0f32; nx];
			let mut col_out = vec![0.0f32; nx];
			let mut v = Vec::with_capacity(nx);
			let mut z = Vec::with_capacity(nx + 1);
			for ix in 0..nx {
				col_in[ix] = buf_y[ix * stride_x + yz];
			}
			edt_1d(&col_in, dx, &mut col_out, &mut v, &mut z);
			(yz, col_out)
		})
		.collect();
	for (yz, col_out) in col_results {
		for ix in 0..nx {
			out_x[ix * stride_x + yz] = col_out[ix];
		}
	}
	field.copy_from_slice(&out_x);
}

/// Computes a watertight morphologically closed wrap around `surface` on a 3D grid.
///
/// Dilates the input triangle soup by `r_bridge`, erodes back by `r_bridge - thickness`
/// via exact separable 3D Euclidean Distance Transform, enforces `sd <= d_mesh - thickness`
/// everywhere inside the dilation band, and extracts the zero-isosurface using Naive Surface Nets
/// followed by topological non-manifold edge repair.
pub fn morph_wrap_surface(
	surface: &Surface,
	min: [f32; 3],
	max: [f32; 3],
	res: [usize; 3],
	r_bridge: f32,
	thickness: f32,
	floor_y: Option<f32>,
	color: [f32; 3],
) -> Surface {
	let r_bridge = r_bridge.max(0.002);
	let thickness = thickness.max(0.0005).min(r_bridge * 0.9);
	let r_erode = r_bridge - thickness;

	let nx = res[0].max(8) + 1;
	let ny = res[1].max(8) + 1;
	let nz = res[2].max(8) + 1;
	let dx = (max[0] - min[0]).max(1e-4) / (nx - 1) as f32;
	let dy = (max[1] - min[1]).max(1e-4) / (ny - 1) as f32;
	let dz = (max[2] - min[2]).max(1e-4) / (nz - 1) as f32;
	let stride_x = ny * nz;
	let stride_y = nz;
	let total = nx * ny * nz;

	let pad_r = r_bridge + 0.5 * (dx * dx + dy * dy + dz * dz).sqrt();
	let r_bridge_sq = r_bridge * r_bridge;

	let mut dilated = vec![false; total];
	let mut min_d2 = vec![INF; total];

	for sm in &surface.submeshes {
		for tri in &sm.indices {
			let a = sm.positions[tri[0] as usize];
			let b = sm.positions[tri[1] as usize];
			let c = sm.positions[tri[2] as usize];

			let tmin_x = a[0].min(b[0]).min(c[0]) - pad_r;
			let tmin_y = a[1].min(b[1]).min(c[1]) - pad_r;
			let tmin_z = a[2].min(b[2]).min(c[2]) - pad_r;
			let tmax_x = a[0].max(b[0]).max(c[0]) + pad_r;
			let tmax_y = a[1].max(b[1]).max(c[1]) + pad_r;
			let tmax_z = a[2].max(b[2]).max(c[2]) + pad_r;

			let ix0 = (((tmin_x - min[0]) / dx).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
			let iy0 = (((tmin_y - min[1]) / dy).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
			let iz0 = (((tmin_z - min[2]) / dz).floor() as isize).clamp(0, (nz - 1) as isize) as usize;
			let ix1 = (((tmax_x - min[0]) / dx).ceil() as isize).clamp(0, (nx - 1) as isize) as usize;
			let iy1 = (((tmax_y - min[1]) / dy).ceil() as isize).clamp(0, (ny - 1) as isize) as usize;
			let iz1 = (((tmax_z - min[2]) / dz).ceil() as isize).clamp(0, (nz - 1) as isize) as usize;

			for ix in ix0..=ix1 {
				let px = min[0] + ix as f32 * dx;
				let base_x = ix * stride_x;
				for iy in iy0..=iy1 {
					let py = min[1] + iy as f32 * dy;
					let base_xy = base_x + iy * stride_y;
					for iz in iz0..=iz1 {
						let pz = min[2] + iz as f32 * dz;
						let idx = base_xy + iz;
						let d2 = dist_sq_point_triangle([px, py, pz], a, b, c);
						if d2 < min_d2[idx] {
							min_d2[idx] = d2;
						}
						if d2 <= r_bridge_sq {
							dilated[idx] = true;
						}
					}
				}
			}
		}
	}

	// Flood-fill from the grid boundary over `!dilated` so internal cavities (skull interior,
	// ribcage lumen, hollow pelvis/joints) are sealed solid before running the 3D EDT.
	let mut exterior = vec![false; total];
	let mut queue = Vec::with_capacity(total / 8);
	let push_if_outside = |idx: usize, ext: &mut [bool], q: &mut Vec<usize>| {
		if !dilated[idx] && !ext[idx] {
			ext[idx] = true;
			q.push(idx);
		}
	};
	for ix in 0..nx {
		let bx = ix * stride_x;
		for iy in 0..ny {
			let bxy = bx + iy * stride_y;
			push_if_outside(bxy, &mut exterior, &mut queue);
			push_if_outside(bxy + (nz - 1), &mut exterior, &mut queue);
		}
		for iz in 0..nz {
			push_if_outside(bx + iz, &mut exterior, &mut queue);
			push_if_outside(bx + (ny - 1) * stride_y + iz, &mut exterior, &mut queue);
		}
	}
	for iy in 0..ny {
		let by = iy * stride_y;
		for iz in 0..nz {
			push_if_outside(by + iz, &mut exterior, &mut queue);
			push_if_outside((nx - 1) * stride_x + by + iz, &mut exterior, &mut queue);
		}
	}
	let mut head = 0usize;
	while head < queue.len() {
		let idx = queue[head];
		head += 1;
		let ix = idx / stride_x;
		let rem = idx - ix * stride_x;
		let iy = rem / stride_y;
		let iz = rem - iy * stride_y;
		if ix > 0 {
			push_if_outside(idx - stride_x, &mut exterior, &mut queue);
		}
		if ix + 1 < nx {
			push_if_outside(idx + stride_x, &mut exterior, &mut queue);
		}
		if iy > 0 {
			push_if_outside(idx - stride_y, &mut exterior, &mut queue);
		}
		if iy + 1 < ny {
			push_if_outside(idx + stride_y, &mut exterior, &mut queue);
		}
		if iz > 0 {
			push_if_outside(idx - 1, &mut exterior, &mut queue);
		}
		if iz + 1 < nz {
			push_if_outside(idx + 1, &mut exterior, &mut queue);
		}
	}
	// Mark every non-exterior (enclosed cavity) voxel as solid interior
	for i in 0..total {
		if !exterior[i] {
			dilated[i] = true;
		}
	}

	// Exterior EDT (distance from each solid voxel to nearest true exterior voxel)
	let mut d_out_sq: Vec<f32> = dilated.iter().map(|&in_d| if in_d { INF } else { 0.0 }).collect();
	edt_3d(&mut d_out_sq, nx, ny, nz, dx, dy, dz);

	// Interior EDT (distance from each exterior voxel to nearest solid voxel)
	let mut d_in_sq: Vec<f32> = dilated.iter().map(|&in_d| if in_d { 0.0 } else { INF }).collect();
	edt_3d(&mut d_in_sq, nx, ny, nz, dx, dy, dz);

	// Combine into exact closed signed distance with guaranteed clearance `sd <= d_mesh - thickness`
	let mut sd_grid = vec![0.0f32; total];
	for i in 0..total {
		let d_to_outside = d_out_sq[i].sqrt();
		let d_to_dilated = d_in_sq[i].sqrt();
		let closed_sd = d_to_dilated - d_to_outside + r_erode;
		let d_mesh = min_d2[i].sqrt();
		let guaranteed = closed_sd.min(d_mesh - thickness);
		sd_grid[i] = if let Some(fy) = floor_y {
			let iy = (i / stride_y) % ny;
			let py = min[1] + iy as f32 * dy;
			guaranteed.max(-(py - fy))
		} else {
			guaranteed
		};
	}

	// Trilinear sample closure for existing SurfaceNets extractor
	let sample_sd = |p: [f32; 3]| -> f32 {
		let fx = ((p[0] - min[0]) / dx).clamp(0.0, (nx - 1) as f32);
		let fy = ((p[1] - min[1]) / dy).clamp(0.0, (ny - 1) as f32);
		let fz = ((p[2] - min[2]) / dz).clamp(0.0, (nz - 1) as f32);
		let x0 = (fx.floor() as usize).min(nx - 2);
		let y0 = (fy.floor() as usize).min(ny - 2);
		let z0 = (fz.floor() as usize).min(nz - 2);
		let tx = fx - x0 as f32;
		let ty = fy - y0 as f32;
		let tz = fz - z0 as f32;
		let at = |ix: usize, iy: usize, iz: usize| sd_grid[ix * stride_x + iy * stride_y + iz];
		let c000 = at(x0, y0, z0);
		let c001 = at(x0, y0, z0 + 1);
		let c010 = at(x0, y0 + 1, z0);
		let c011 = at(x0, y0 + 1, z0 + 1);
		let c100 = at(x0 + 1, y0, z0);
		let c101 = at(x0 + 1, y0, z0 + 1);
		let c110 = at(x0 + 1, y0 + 1, z0);
		let c111 = at(x0 + 1, y0 + 1, z0 + 1);
		let c00 = c000 + (c001 - c000) * tz;
		let c01 = c010 + (c011 - c010) * tz;
		let c10 = c100 + (c101 - c100) * tz;
		let c11 = c110 + (c111 - c110) * tz;
		let c0 = c00 + (c01 - c00) * ty;
		let c1 = c10 + (c11 - c10) * ty;
		c0 + (c1 - c0) * tx
	};

	let extracted = extract_sdf_mesh_refined(
		min,
		max,
		[res[0].max(8), res[1].max(8), res[2].max(8)],
		&[],
		SdfExtractMode::SurfaceNets,
		None,
		sample_sd,
	);

	let vert_count = extracted.positions.len();
	let mut sm = SubMesh {
		positions: extracted.positions,
		normals: extracted.normals,
		tangents: Vec::new(),
		colors: vec![color; vert_count],
		uvs: Vec::new(),
		biome_weights: Vec::new(),
		joints: Vec::new(),
		weights: Vec::new(),
		skin_index: None,
		indices: extracted.indices,
		material: PbrMaterial::default(),
		texture: None,
		sdf_info: None,
		instance_transforms: Vec::new(),
		instance_colors: Vec::new(),
		instance_normals: Vec::new(),
		instance_joints: Vec::new(),
		instance_weights: Vec::new(),
		zones: Vec::new(),
	};
	resolve_non_manifold_edges(&mut sm);
	sm.normals = Surface::compute_smooth_normals(&sm.positions, &sm.indices);

	Surface {
		submeshes: vec![sm],
		placements: Vec::new(),
		joints: Vec::new(),
		skins: Vec::new(),
	}
}

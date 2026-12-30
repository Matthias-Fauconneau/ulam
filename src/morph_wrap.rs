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
	sdf::{build_axis_coords, extract_sdf_mesh_from_grid, SdfExtractMode, SdfRefineBox},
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

/// Exact squared Euclidean distance from point `p` to triangle `(a, b, c)` (Ericson, RTCD)
/// using precomputed edge vectors `ab = b - a`, `ac = c - a`, `bc = c - b`.
#[inline]
fn dist_sq_point_triangle_precomputed(
	p: [f32; 3],
	a: [f32; 3],
	b: [f32; 3],
	c: [f32; 3],
	ab: [f32; 3],
	ac: [f32; 3],
	bc: [f32; 3],
) -> f32 {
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

/// 1D squared Euclidean Distance Transform (Felzenszwalb & Huttenlocher 2012)
/// over arbitrary strictly increasing rectilinear coordinates `coords`.
fn edt_1d(f: &[f32], coords: &[f32], out: &mut [f32], v: &mut Vec<usize>, z: &mut Vec<f32>) {
	let n = f.len();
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
		let xq = coords[q];
		let fq = f[q];
		let mut k = v.len() - 1;
		let s = loop {
			let vk = v[k];
			let xv = coords[vk];
			let num = (fq + xq * xq) - (f[vk] + xv * xv);
			let den = 2.0 * (xq - xv);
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
		let xq = coords[q];
		while z[k + 1] < xq {
			k += 1;
		}
		let vk = v[k];
		let dx = xq - coords[vk];
		out[q] = dx * dx + f[vk];
	}
}

/// Runs an exact separable 3D squared EDT on a rectilinear grid with axis coordinates `(xs, ys, zs)`.
fn edt_3d(field: &mut [f32], xs: &[f32], ys: &[f32], zs: &[f32]) {
	let nx = xs.len();
	let ny = ys.len();
	let nz = zs.len();
	let stride_x = ny * nz;
	let stride_y = nz;

	// Pass 1: Z axis (contiguous rows) — reuse per-worker scratch vectors via `for_each_init`.
	let mut buf_z = vec![0.0f32; field.len()];
	buf_z
		.par_chunks_mut(nz)
		.zip(field.par_chunks(nz))
		.for_each_init(
			|| (Vec::with_capacity(nz), Vec::with_capacity(nz + 1)),
			|(v, z), (out_row, in_row)| {
				edt_1d(in_row, zs, out_row, v, z);
			},
		);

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
				edt_1d(&col_in, ys, &mut col_out, &mut v, &mut z);
				for iy in 0..ny {
					out_slice[iy * stride_y + iz] = col_out[iy];
				}
			}
		});
	drop(buf_z);

	// Pass 3: X axis — write directly back into `field` at disjoint `ix * stride_x + yz`
	// indices, reusing per-worker scratch vectors instead of allocating per-column Vecs.
	// SAFETY: each parallel iteration owns a unique `yz` in `0..yz_total`, so
	// `(0..nx).map(|ix| ix * stride_x + yz)` writes strictly disjoint elements of `field`.
	#[derive(Clone, Copy)]
	struct DisjointMutPtr(*mut f32);
	unsafe impl Send for DisjointMutPtr {}
	unsafe impl Sync for DisjointMutPtr {}
	impl DisjointMutPtr {
		#[inline]
		unsafe fn write_at(self, idx: usize, val: f32) {
			unsafe { *self.0.add(idx) = val };
		}
	}
	let yz_total = ny * nz;
	let field_ptr = DisjointMutPtr(field.as_mut_ptr());
	(0..yz_total).into_par_iter().for_each_init(
		|| {
			(
				vec![0.0f32; nx],
				vec![0.0f32; nx],
				Vec::with_capacity(nx),
				Vec::with_capacity(nx + 1),
			)
		},
		|(col_in, col_out, v, z), yz| {
			for ix in 0..nx {
				col_in[ix] = buf_y[ix * stride_x + yz];
			}
			edt_1d(col_in, xs, col_out, v, z);
			for ix in 0..nx {
				unsafe {
					field_ptr.write_at(ix * stride_x + yz, col_out[ix]);
				}
			}
		},
	);
}

#[inline]
fn range_indices(coords: &[f32], lo: f32, hi: f32) -> (usize, usize) {
	let last = coords.len() - 1;
	let i0 = coords.partition_point(|&c| c < lo).saturating_sub(1);
	let i1 = coords.partition_point(|&c| c <= hi).min(last);
	(i0.min(last), i1.min(last))
}

/// Computes a watertight morphologically closed wrap around `surface` on a 3D rectilinear grid.
///
/// Dilates the input triangle soup by `r_bridge` (or spatially varying `r_bridge_fn(pos)`),
/// erodes back by `r_local - thickness` via exact separable 3D Euclidean Distance Transform,
/// supports optional axis-aligned local refinement boxes (`refine`), enforces
/// `sd <= d_mesh - thickness_local` everywhere inside the dilation band, and extracts a single
/// watertight zero-isosurface using Naive Surface Nets with topological non-manifold edge repair.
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
	morph_wrap_surface_adaptive(surface, min, max, res, r_bridge, thickness, floor_y, color, &[], None)
}

/// Adaptive variant of [`morph_wrap_surface`] supporting axis-aligned local refinement boxes
/// and an optional spatially varying morphological closing radius callback `r_bridge_fn(pos)`.
#[allow(clippy::too_many_arguments)]
pub fn morph_wrap_surface_adaptive(
	surface: &Surface,
	min: [f32; 3],
	max: [f32; 3],
	res: [usize; 3],
	r_bridge: f32,
	thickness: f32,
	floor_y: Option<f32>,
	color: [f32; 3],
	refine: &[SdfRefineBox],
	r_bridge_fn: Option<&(dyn Fn([f32; 3]) -> f32 + Sync)>,
) -> Surface {
	let r_bridge_default = r_bridge.max(0.002);
	let thickness_default = thickness.max(0.0005);
	let base_res = [res[0].max(8), res[1].max(8), res[2].max(8)];

	let (xs, _min_dx, max_dx) = build_axis_coords(min[0], max[0], base_res[0], 0, refine);
	let (ys, _min_dy, max_dy) = build_axis_coords(min[1], max[1], base_res[1], 1, refine);
	let (zs, _min_dz, max_dz) = build_axis_coords(min[2], max[2], base_res[2], 2, refine);
	let nx = xs.len();
	let ny = ys.len();
	let nz = zs.len();
	let stride_x = ny * nz;
	let stride_y = nz;
	let total = nx * ny * nz;

	// Evaluate per-voxel bridge radius in parallel across X slabs when supplied.
	let t_phase = std::time::Instant::now();
	let (r_local, max_r_bridge): (Option<Vec<f32>>, f32) = if let Some(eval_r) = r_bridge_fn {
		let mut vals = vec![r_bridge_default; total];
		let r_max = vals
			.par_chunks_mut(stride_x)
			.enumerate()
			.map(|(ix, slice)| {
				let px = xs[ix];
				let mut local_max = 0.002f32;
				for iy in 0..ny {
					let py = ys[iy];
					let row = iy * stride_y;
					for iz in 0..nz {
						let pz = zs[iz];
						let r = eval_r([px, py, pz]).max(0.002);
						slice[row + iz] = r;
						if r > local_max {
							local_max = r;
						}
					}
				}
				local_max
			})
			.reduce(|| 0.002f32, f32::max);
		(Some(vals), r_max)
	} else {
		(None, r_bridge_default)
	};

	let pad_r = max_r_bridge + 0.5 * (max_dx * max_dx + max_dy * max_dy + max_dz * max_dz).sqrt();
	crate::eval::trace::log_stage_done("morph_wrap::r_local", t_phase.elapsed());
	let t_phase = std::time::Instant::now();
	let r_bridge_default_sq = r_bridge_default * r_bridge_default;

	let mut dilated = vec![false; total];
	let mut min_d2 = vec![INF; total];

	// Bin triangles into disjoint X slabs so each Rayon worker rasterizes into its own
	// exclusive `min_d2` / `dilated` slice with zero locks, atomics, or duplicate voxel buffers.
	struct RasterTri {
		a: [f32; 3],
		b: [f32; 3],
		c: [f32; 3],
		ab: [f32; 3],
		ac: [f32; 3],
		bc: [f32; 3],
		normal: [f32; 3],
		has_normal: bool,
		ix0: usize,
		ix1: usize,
		iy0: usize,
		iy1: usize,
		iz0: usize,
		iz1: usize,
	}
	let num_slabs = (rayon::current_num_threads() * 4).clamp(1, nx.max(1));
	let slab_w = nx.div_ceil(num_slabs).max(1);
	let actual_slabs = nx.div_ceil(slab_w);
	let mut slab_bins: Vec<Vec<RasterTri>> = (0..actual_slabs).map(|_| Vec::new()).collect();
	for sm in &surface.submeshes {
		for tri in &sm.indices {
			let a = sm.positions[tri[0] as usize];
			let b = sm.positions[tri[1] as usize];
			let c = sm.positions[tri[2] as usize];
			let ab = sub3(b, a);
			let ac = sub3(c, a);
			let bc = sub3(c, b);
			let nx_v = ab[1] * ac[2] - ab[2] * ac[1];
			let ny_v = ab[2] * ac[0] - ab[0] * ac[2];
			let nz_v = ab[0] * ac[1] - ab[1] * ac[0];
			let n_len = (nx_v * nx_v + ny_v * ny_v + nz_v * nz_v).sqrt();
			let (normal, has_normal) = if n_len > 1e-12 {
				([nx_v / n_len, ny_v / n_len, nz_v / n_len], true)
			} else {
				([0.0; 3], false)
			};

			let tmin_x = a[0].min(b[0]).min(c[0]) - pad_r;
			let tmin_y = a[1].min(b[1]).min(c[1]) - pad_r;
			let tmin_z = a[2].min(b[2]).min(c[2]) - pad_r;
			let tmax_x = a[0].max(b[0]).max(c[0]) + pad_r;
			let tmax_y = a[1].max(b[1]).max(c[1]) + pad_r;
			let tmax_z = a[2].max(b[2]).max(c[2]) + pad_r;

			let (ix0, ix1) = range_indices(&xs, tmin_x, tmax_x);
			let (iy0, iy1) = range_indices(&ys, tmin_y, tmax_y);
			let (iz0, iz1) = range_indices(&zs, tmin_z, tmax_z);

			let s0 = ix0 / slab_w;
			let s1 = ix1 / slab_w;
			for slab in slab_bins.iter_mut().take(s1 + 1).skip(s0) {
				slab.push(RasterTri { a, b, c, ab, ac, bc, normal, has_normal, ix0, ix1, iy0, iy1, iz0, iz1 });
			}
		}
	}

	let slab_elems = slab_w * stride_x;
	min_d2
		.par_chunks_mut(slab_elems)
		.zip(dilated.par_chunks_mut(slab_elems))
		.zip(slab_bins.par_iter())
		.enumerate()
		.for_each(|(slab_idx, ((d2_slice, dil_slice), tris))| {
			let x_start = slab_idx * slab_w;
			let x_end = ((slab_idx + 1) * slab_w).min(nx);
			let rl_slice = r_local.as_ref().map(|rl| {
				let lo = x_start * stride_x;
				let hi = x_end * stride_x;
				&rl[lo..hi]
			});
			for rt in tris {
				let lo_x = rt.ix0.max(x_start);
				let hi_x = rt.ix1.min(x_end - 1);
				for ix in lo_x..=hi_x {
					let px = xs[ix];
					let dx_n = (px - rt.a[0]) * rt.normal[0];
					let local_base_x = (ix - x_start) * stride_x;
					for iy in rt.iy0..=rt.iy1 {
						let py = ys[iy];
						let dxy_n = dx_n + (py - rt.a[1]) * rt.normal[1];
						let local_base_xy = local_base_x + iy * stride_y;
						for iz in rt.iz0..=rt.iz1 {
							let pz = zs[iz];
							let lidx = local_base_xy + iz;
							let cur_d2 = d2_slice[lidx];
							let thresh_sq = if let Some(rl) = rl_slice {
								let r = rl[lidx];
								r * r
							} else {
								r_bridge_default_sq
							};
							if rt.has_normal {
								let d_plane = dxy_n + (pz - rt.a[2]) * rt.normal[2];
								let dp2 = d_plane * d_plane;
								if dp2 >= cur_d2 && dp2 > thresh_sq {
									continue;
								}
							}
							let d2 = dist_sq_point_triangle_precomputed(
								[px, py, pz],
								rt.a,
								rt.b,
								rt.c,
								rt.ab,
								rt.ac,
								rt.bc,
							);
							if d2 < cur_d2 {
								d2_slice[lidx] = d2;
							}
							if d2 <= thresh_sq {
								dil_slice[lidx] = true;
							}
						}
					}
				}
			}
		});
	drop(slab_bins);

	// Flood-fill from the grid boundary over `!dilated` so internal cavities (skull interior,
	// ribcage lumen, hollow pelvis/joints) are sealed solid before running the 3D EDT.
	crate::eval::trace::log_stage_done("morph_wrap::rasterize", t_phase.elapsed());
	let t_phase = std::time::Instant::now();
	let mut exterior = vec![false; total];
	if nx <= u16::MAX as usize && ny <= u16::MAX as usize && nz <= u16::MAX as usize {
		let mut queue: Vec<[u16; 3]> = Vec::with_capacity(total / 8);
		let push_if_outside = |ix: usize, iy: usize, iz: usize, ext: &mut [bool], q: &mut Vec<[u16; 3]>| {
			let idx = ix * stride_x + iy * stride_y + iz;
			if !dilated[idx] && !ext[idx] {
				ext[idx] = true;
				q.push([ix as u16, iy as u16, iz as u16]);
			}
		};
		for ix in 0..nx {
			for iy in 0..ny {
				push_if_outside(ix, iy, 0, &mut exterior, &mut queue);
				push_if_outside(ix, iy, nz - 1, &mut exterior, &mut queue);
			}
			for iz in 0..nz {
				push_if_outside(ix, 0, iz, &mut exterior, &mut queue);
				push_if_outside(ix, ny - 1, iz, &mut exterior, &mut queue);
			}
		}
		for iy in 0..ny {
			for iz in 0..nz {
				push_if_outside(0, iy, iz, &mut exterior, &mut queue);
				push_if_outside(nx - 1, iy, iz, &mut exterior, &mut queue);
			}
		}
		let mut head = 0usize;
		while head < queue.len() {
			let [ix16, iy16, iz16] = queue[head];
			head += 1;
			let ix = ix16 as usize;
			let iy = iy16 as usize;
			let iz = iz16 as usize;
			let idx = ix * stride_x + iy * stride_y + iz;
			if ix > 0 {
				let nidx = idx - stride_x;
				if !dilated[nidx] && !exterior[nidx] {
					exterior[nidx] = true;
					queue.push([ix16 - 1, iy16, iz16]);
				}
			}
			if ix + 1 < nx {
				let nidx = idx + stride_x;
				if !dilated[nidx] && !exterior[nidx] {
					exterior[nidx] = true;
					queue.push([ix16 + 1, iy16, iz16]);
				}
			}
			if iy > 0 {
				let nidx = idx - stride_y;
				if !dilated[nidx] && !exterior[nidx] {
					exterior[nidx] = true;
					queue.push([ix16, iy16 - 1, iz16]);
				}
			}
			if iy + 1 < ny {
				let nidx = idx + stride_y;
				if !dilated[nidx] && !exterior[nidx] {
					exterior[nidx] = true;
					queue.push([ix16, iy16 + 1, iz16]);
				}
			}
			if iz > 0 {
				let nidx = idx - 1;
				if !dilated[nidx] && !exterior[nidx] {
					exterior[nidx] = true;
					queue.push([ix16, iy16, iz16 - 1]);
				}
			}
			if iz + 1 < nz {
				let nidx = idx + 1;
				if !dilated[nidx] && !exterior[nidx] {
					exterior[nidx] = true;
					queue.push([ix16, iy16, iz16 + 1]);
				}
			}
		}
	} else {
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
			if ix > 0 { push_if_outside(idx - stride_x, &mut exterior, &mut queue); }
			if ix + 1 < nx { push_if_outside(idx + stride_x, &mut exterior, &mut queue); }
			if iy > 0 { push_if_outside(idx - stride_y, &mut exterior, &mut queue); }
			if iy + 1 < ny { push_if_outside(idx + stride_y, &mut exterior, &mut queue); }
			if iz > 0 { push_if_outside(idx - 1, &mut exterior, &mut queue); }
			if iz + 1 < nz { push_if_outside(idx + 1, &mut exterior, &mut queue); }
		}
	}
	// Mark every non-exterior (enclosed cavity) voxel as solid interior
	dilated
		.par_iter_mut()
		.zip(exterior.par_iter())
		.for_each(|(d, &ext)| {
			if !ext {
				*d = true;
			}
		});
	drop(exterior);
	crate::eval::trace::log_stage_done("morph_wrap::flood_fill", t_phase.elapsed());
	let t_phase = std::time::Instant::now();

	// Sub-voxel boundary distance seeding eliminates binary-mask voxel stair-stepping
	// and outward rounding puffing on shallow-curved domes (e.g., lateral temples/cranium).
	// On each side of a sign change in `d_mesh - r_b`, estimate the exact perpendicular
	// distance to the continuous zero-isosurface from the minimum edge-interpolated crossing
	// along the 6 cardinal neighbors.
	let r_at = |idx: usize| -> f32 {
		r_local.as_ref().map(|rl| rl[idx]).unwrap_or(r_bridge_default)
	};
	let mut d_out_sq = vec![INF; total];
	let mut d_in_sq = vec![INF; total];
	let max_half_diag = 0.5 * (max_dx + max_dy + max_dz);
	d_out_sq
		.par_chunks_mut(stride_x)
		.zip(d_in_sq.par_chunks_mut(stride_x))
		.enumerate()
		.for_each(|(ix, (out_slice, in_slice))| {
			let base_x = ix * stride_x;
			for iy in 0..ny {
				let base_xy = base_x + iy * stride_y;
				let local_row = iy * stride_y;
				for iz in 0..nz {
					let idx = base_xy + iz;
					let is_solid = dilated[idx];
					let s_self = min_d2[idx].sqrt() - r_at(idx);
					let mut min_dist = INF;
					let mut found_cross = false;

					let mut check_neighbor = |nidx: usize, step: f32| {
						if dilated[nidx] == is_solid {
							return;
						}
						found_cross = true;
						let s_nbr = min_d2[nidx].sqrt() - r_at(nidx);
						let denom = (s_nbr - s_self).abs();
						let frac = if denom > 1e-6 && s_self.is_finite() && s_nbr.is_finite() {
							(s_self.abs() / denom).clamp(0.0, 1.0)
						} else {
							0.5
						};
						let dist = frac * step;
						if dist < min_dist {
							min_dist = dist;
						}
					};

					if ix > 0 {
						check_neighbor(idx - stride_x, xs[ix] - xs[ix - 1]);
					}
					if ix + 1 < nx {
						check_neighbor(idx + stride_x, xs[ix + 1] - xs[ix]);
					}
					if iy > 0 {
						check_neighbor(idx - stride_y, ys[iy] - ys[iy - 1]);
					}
					if iy + 1 < ny {
						check_neighbor(idx + stride_y, ys[iy + 1] - ys[iy]);
					}
					if iz > 0 {
						check_neighbor(idx - 1, zs[iz] - zs[iz - 1]);
					}
					if iz + 1 < nz {
						check_neighbor(idx + 1, zs[iz + 1] - zs[iz]);
					}

					let lidx = local_row + iz;
					if found_cross {
						// For a true distance field (||∇d_mesh|| = 1), `|s_self|` equals the exact
						// perpendicular distance to the dilated boundary; clamping against `min_dist`
						// avoids overestimating diagonal crossings while staying safe across varying `r_b`.
						let d_perp = if s_self.is_finite() { s_self.abs() } else { min_dist };
						let d = min_dist.min(d_perp).min(max_half_diag).max(0.0);
						let d2 = d * d;
						if is_solid {
							out_slice[lidx] = d2;
							in_slice[lidx] = 0.0;
						} else {
							in_slice[lidx] = d2;
							out_slice[lidx] = 0.0;
						}
					} else if is_solid {
						in_slice[lidx] = 0.0;
					} else {
						out_slice[lidx] = 0.0;
					}
				}
			}
		});
	drop(dilated);
	crate::eval::trace::log_stage_done("morph_wrap::seed_boundary", t_phase.elapsed());
	let t_phase = std::time::Instant::now();

	// Exterior EDT (distance from each solid voxel to continuous dilated boundary)
	edt_3d(&mut d_out_sq, &xs, &ys, &zs);
	crate::eval::trace::log_stage_done("morph_wrap::edt_out", t_phase.elapsed());
	let t_phase = std::time::Instant::now();

	// Interior EDT (distance from each exterior voxel to continuous dilated boundary)
	edt_3d(&mut d_in_sq, &xs, &ys, &zs);
	crate::eval::trace::log_stage_done("morph_wrap::edt_in", t_phase.elapsed());
	let t_phase = std::time::Instant::now();

	// Combine into exact closed signed distance in-place inside `d_out_sq`
	// with guaranteed clearance `sd <= d_mesh - thickness_local`.
	d_out_sq
		.par_iter_mut()
		.enumerate()
		.for_each(|(i, out_val)| {
			let r_b = r_at(i);
			let thick = thickness_default.min(r_b * 0.9);
			let r_erode = r_b - thick;
			let d_to_outside = out_val.sqrt();
			let d_to_dilated = d_in_sq[i].sqrt();
			let closed_sd = d_to_dilated - d_to_outside + r_erode;
			let d_mesh = min_d2[i].sqrt();
			let guaranteed = closed_sd.min(d_mesh - thick);
			*out_val = if let Some(fy) = floor_y {
				let iy = (i / stride_y) % ny;
				let py = ys[iy];
				guaranteed.max(-(py - fy))
			} else {
				guaranteed
			};
		});
	drop(d_in_sq);
	drop(min_d2);
	drop(r_local);
	let sd_grid = d_out_sq;
	crate::eval::trace::log_stage_done("morph_wrap::combine", t_phase.elapsed());
	let t_phase = std::time::Instant::now();

	let extracted = extract_sdf_mesh_from_grid(&xs, &ys, &zs, &sd_grid, SdfExtractMode::SurfaceNets, false);
	crate::eval::trace::log_stage_done("morph_wrap::extract", t_phase.elapsed());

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

#[cfg(test)]
mod tests {
	use super::*;

	fn make_uv_sphere(radius: f32, nu: usize, nv: usize) -> Surface {
		let mut positions = Vec::new();
		let mut indices = Vec::new();
		for j in 0..=nv {
			let v = j as f32 / nv as f32;
			let phi = v * std::f32::consts::PI;
			let sp = phi.sin();
			let cp = phi.cos();
			for i in 0..=nu {
				let u = i as f32 / nu as f32;
				let theta = u * 2.0 * std::f32::consts::PI;
				positions.push([radius * sp * theta.cos(), radius * cp, radius * sp * theta.sin()]);
			}
		}
		let row = nu + 1;
		for j in 0..nv {
			for i in 0..nu {
				let a = (j * row + i) as u32;
				let b = a + 1;
				let c = a + row as u32;
				let d = c + 1;
				if j > 0 {
					indices.push([a, c, b]);
				}
				if j + 1 < nv {
					indices.push([b, c, d]);
				}
			}
		}
		let normals = Surface::compute_smooth_normals(&positions, &indices);
		let colors = vec![[1.0; 3]; positions.len()];
		Surface {
			submeshes: vec![SubMesh {
				positions,
				normals,
				tangents: Vec::new(),
				colors,
				uvs: Vec::new(),
				biome_weights: Vec::new(),
				joints: Vec::new(),
				weights: Vec::new(),
				skin_index: None,
				indices,
				material: PbrMaterial::default(),
				texture: None,
				sdf_info: None,
				instance_transforms: Vec::new(),
				instance_colors: Vec::new(),
				instance_normals: Vec::new(),
				instance_joints: Vec::new(),
				instance_weights: Vec::new(),
				zones: Vec::new(),
			}],
			placements: Vec::new(),
			joints: Vec::new(),
			skins: Vec::new(),
		}
	}

	#[test]
	fn test_morph_wrap_sphere_radius_and_smoothness() {
		let r = 0.080f32;
		let r_bridge = 0.012f32;
		let thickness = 0.006f32;
		let expected = r + thickness;
		let sphere = make_uv_sphere(r, 40, 24);
		let wrapped = morph_wrap_surface(
			&sphere,
			[-0.12, -0.12, -0.12],
			[0.12, 0.12, 0.12],
			[40, 40, 40],
			r_bridge,
			thickness,
			None,
			[1.0; 3],
		);
		let sm = &wrapped.submeshes[0];
		assert!(!sm.positions.is_empty());
		let mut sum = 0.0f64;
		let mut max_err = 0.0f32;
		let mut radii = Vec::with_capacity(sm.positions.len());
		for p in &sm.positions {
			let rad = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
			radii.push(rad);
			sum += rad as f64;
			let err = (rad - expected).abs();
			if err > max_err {
				max_err = err;
			}
		}
		let mean = (sum / radii.len() as f64) as f32;
		let var: f32 = radii.iter().map(|&rad| (rad - mean) * (rad - mean)).sum::<f32>() / radii.len() as f32;
		let std_dev = var.sqrt();
		eprintln!(
			"sphere wrap: expected={:.5} mean={:.5} (bias={:+.2} mm) std={:.2} mm max_err={:.2} mm",
			expected,
			mean,
			(mean - expected) * 1000.0,
			std_dev * 1000.0,
			max_err * 1000.0
		);
		assert!(
			(mean - expected).abs() < 0.0012,
			"mean radius {:.5} drifted too far from expected {:.5}",
			mean,
			expected
		);
		assert!(
			std_dev < 0.0012,
			"radial std dev {:.4} too high (binary-mask stepping)",
			std_dev
		);
	}
}

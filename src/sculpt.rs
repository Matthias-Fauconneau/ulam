//! BVH-accelerated surface queries (`parry3d`), curve sculpting, and surface projection.

use std::rc::Rc;
use parry3d::{
	math::Vector,
	query::PointQueryWithLocation,
	shape::{TriMesh, TrianglePointLocation},
};
use crate::{
	cubic_path::CubicPath,
	subdivide::{StrokeSegment, SubdivStroke, closest_segment_dist_sq, subdivide_submesh_near_strokes},
	surface::Surface,
};

/// Result of a closest-point query on a [`SurfaceQuery`].
#[derive(Debug, Clone, Copy)]
pub struct SurfaceHit {
	pub point: [f32; 3],
	pub normal: [f32; 3],
	pub distance: f32,
}

/// BVH-accelerated triangle-mesh query wrapper backed by `parry3d::shape::TriMesh`.
pub struct SurfaceQuery {
	mesh: TriMesh,
	vertex_normals: Vec<[f32; 3]>,
}

impl SurfaceQuery {
	/// Builds a BVH-backed [`SurfaceQuery`] from all triangles in `surface`.
	/// Returns `None` if the surface has no valid triangles.
	pub fn from_surface(surface: &Surface) -> Option<Self> {
		let mut vertices = Vec::new();
		let mut vertex_normals = Vec::new();
		let mut indices = Vec::new();

		for sm in &surface.submeshes {
			let base = vertices.len() as u32;
			let computed_normals;
			let source_normals: &[[f32; 3]] = if sm.normals.len() == sm.positions.len() {
				&sm.normals
			} else if !sm.indices.is_empty() {
				computed_normals = Surface::compute_smooth_normals(&sm.positions, &sm.indices);
				&computed_normals
			} else {
				&[]
			};
			let has_normals = source_normals.len() == sm.positions.len();
			for (i, p) in sm.positions.iter().enumerate() {
				vertices.push(Vector::new(p[0], p[1], p[2]));
				vertex_normals.push(if has_normals { source_normals[i] } else { [0.0, 1.0, 0.0] });
			}
			let pos_len = sm.positions.len();
			for tri in &sm.indices {
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				if i0 < pos_len && i1 < pos_len && i2 < pos_len && i0 != i1 && i1 != i2 && i0 != i2 {
					let a = sm.positions[i0];
					let b = sm.positions[i1];
					let c = sm.positions[i2];
					let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
					let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
					let area2 = (e1[1] * e2[2] - e1[2] * e2[1]).powi(2)
						+ (e1[2] * e2[0] - e1[0] * e2[2]).powi(2)
						+ (e1[0] * e2[1] - e1[1] * e2[0]).powi(2);
					if area2 > 1e-18 {
						indices.push([base + tri[0], base + tri[1], base + tri[2]]);
					}
				}
			}
		}

		if indices.is_empty() {
			return None;
		}
		let mesh = TriMesh::new(vertices, indices).ok()?;
		Some(Self { mesh, vertex_normals })
	}

	/// Projects `query` onto the closest point on the triangle mesh and returns
	/// the hit position, interpolated smooth normal (falling back to face normal),
	/// and Euclidean distance.
	pub fn closest_point(&self, query: [f32; 3]) -> SurfaceHit {
		let q = Vector::new(query[0], query[1], query[2]);
		let (proj, (tri_idx, loc)) = self.mesh.project_local_point_and_get_location(q, false);
		let pt = [proj.point.x, proj.point.y, proj.point.z];
		let dx = pt[0] - query[0];
		let dy = pt[1] - query[1];
		let dz = pt[2] - query[2];
		let distance = (dx * dx + dy * dy + dz * dz).sqrt();

		let tri_ids = self.mesh.indices()[tri_idx as usize];
		let n0 = self.vertex_normals[tri_ids[0] as usize];
		let n1 = self.vertex_normals[tri_ids[1] as usize];
		let n2 = self.vertex_normals[tri_ids[2] as usize];
		let raw_n = match loc {
			TrianglePointLocation::OnVertex(k) => self.vertex_normals[tri_ids[k as usize] as usize],
			TrianglePointLocation::OnEdge(edge_id, bcoords) => {
				let (ia, ib) = match edge_id {
					0 => (n0, n1),
					1 => (n1, n2),
					_ => (n2, n0),
				};
				[
					ia[0] * bcoords[0] + ib[0] * bcoords[1],
					ia[1] * bcoords[0] + ib[1] * bcoords[1],
					ia[2] * bcoords[0] + ib[2] * bcoords[1],
				]
			},
			TrianglePointLocation::OnFace(_, bcoords) => [
				n0[0] * bcoords[0] + n1[0] * bcoords[1] + n2[0] * bcoords[2],
				n0[1] * bcoords[0] + n1[1] * bcoords[1] + n2[1] * bcoords[2],
				n0[2] * bcoords[0] + n1[2] * bcoords[1] + n2[2] * bcoords[2],
			],
			TrianglePointLocation::OnSolid => [0.0, 1.0, 0.0],
		};
		let len = (raw_n[0] * raw_n[0] + raw_n[1] * raw_n[1] + raw_n[2] * raw_n[2]).sqrt();
		let normal = if len > 1e-8 {
			[raw_n[0] / len, raw_n[1] / len, raw_n[2] / len]
		} else {
			let tri = self.mesh.triangle(tri_idx);
			tri.normal().map(|v| [v.x, v.y, v.z]).unwrap_or([0.0, 1.0, 0.0])
		};
		SurfaceHit { point: pt, normal, distance }
	}
}

/// Parameters for a single stroke passed to [`sculpt_curves_on_surface`].
pub struct CurveStrokeSpec {
	pub curve: Rc<CubicPath>,
	pub width: f32,
	pub depth: f32,
	pub samples: usize,
	pub max_dist: f32,
	pub mirror_x: bool,
	pub end_taper: f32,
	/// Maximum conforming subdivision passes near this stroke (default: 2).
	pub max_subdiv: usize,
	/// Optional explicit target edge length for subdivision (default: `width * 0.75`).
	pub target_edge: Option<f32>,
}

struct ProjectedStroke {
	segs: Vec<StrokeSegment>,
	t_ranges: Vec<(f32, f32)>,
	bmin: [f32; 3],
	bmax: [f32; 3],
	width: f32,
	depth: f32,
	end_taper: f32,
	max_subdiv: usize,
	target_edge: f32,
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
	let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
	t * t * (3.0 - 2.0 * t)
}

/// Projects 3D curve strokes onto `surface` via `parry3d`, runs local adaptive
/// conforming subdivision near narrow strokes, displaces vertices along their
/// normals, and optionally recomputes smooth vertex normals.
pub fn sculpt_curves_on_surface(
	surface: &Surface,
	specs: &[CurveStrokeSpec],
	recompute_normals: bool,
) -> Surface {
	let Some(query) = SurfaceQuery::from_surface(surface) else {
		return surface.clone();
	};

	let mut strokes = Vec::new();
	for spec in specs {
		let sides: &[f32] = if spec.mirror_x { &[1.0, -1.0] } else { &[1.0] };
		for &sx in sides {
			let mut hits = Vec::with_capacity(spec.samples + 1);
			for i in 0..=spec.samples {
				let t = i as f32 / spec.samples as f32;
				let raw = spec.curve.eval(t).0;
				let hit = query.closest_point([raw[0] * sx, raw[1], raw[2]]);
				if hit.distance <= spec.max_dist {
					hits.push((hit.point, hit.normal, t));
				}
			}
			if hits.len() < 2 {
				continue;
			}
			let support = spec.width * 2.5;
			let mut bmin = [f32::INFINITY; 3];
			let mut bmax = [f32::NEG_INFINITY; 3];
			let mut segs = Vec::with_capacity(hits.len() - 1);
			let mut t_ranges = Vec::with_capacity(hits.len() - 1);
			for win in hits.windows(2) {
				let (pa, na, t0) = win[0];
				let (pb, nb, t1) = win[1];
				for axis in 0..3 {
					bmin[axis] = bmin[axis].min(pa[axis].min(pb[axis]) - support);
					bmax[axis] = bmax[axis].max(pa[axis].max(pb[axis]) + support);
				}
				let nx = na[0] + nb[0];
				let ny = na[1] + nb[1];
				let nz = na[2] + nb[2];
				let len = (nx * nx + ny * ny + nz * nz).sqrt();
				let normal = if len > 1e-8 { [nx / len, ny / len, nz / len] } else { na };
				segs.push(StrokeSegment { a: pa, b: pb, normal });
				t_ranges.push((t0, t1));
			}
			let target_edge = spec.target_edge.unwrap_or(spec.width * 0.75).max(1e-5);
			strokes.push(ProjectedStroke {
				segs,
				t_ranges,
				bmin,
				bmax,
				width: spec.width,
				depth: spec.depth,
				end_taper: spec.end_taper,
				max_subdiv: spec.max_subdiv,
				target_edge,
			});
		}
	}

	let subdiv_strokes: Vec<SubdivStroke<'_>> = strokes
		.iter()
		.filter_map(|st| SubdivStroke::new(&st.segs, st.width * 1.6, st.target_edge, st.max_subdiv))
		.collect();

	let mut out = surface.clone();
	for sm in &mut out.submeshes {
		sm.ensure_normals();
		if sm.normals.len() != sm.positions.len() {
			sm.normals = vec![[0.0, 1.0, 0.0]; sm.positions.len()];
		}
		subdivide_submesh_near_strokes(sm, &subdiv_strokes);

		let orig_pos = sm.positions.clone();
		let orig_norm = sm.normals.clone();
		for vi in 0..orig_pos.len() {
			let p = orig_pos[vi];
			let vn = orig_norm[vi];
			let mut disp = 0.0f32;
			for st in &strokes {
				if p[0] < st.bmin[0]
					|| p[0] > st.bmax[0]
					|| p[1] < st.bmin[1]
					|| p[1] > st.bmax[1]
					|| p[2] < st.bmin[2]
					|| p[2] > st.bmax[2]
				{
					continue;
				}
				let mut best_d_sq = f32::INFINITY;
				let mut best_t = 0.5f32;
				let mut best_n = [0.0f32, 1.0, 0.0];
				for (seg, &(t0, t1)) in st.segs.iter().zip(st.t_ranges.iter()) {
					let (d_sq, u) = closest_segment_dist_sq(p, seg);
					if d_sq < best_d_sq {
						best_d_sq = d_sq;
						best_t = t0 + (t1 - t0) * u;
						best_n = seg.normal;
					}
				}
				let support = st.width * 2.5;
				if best_d_sq >= support * support {
					continue;
				}
				let facing = smoothstep(
					0.0,
					0.35,
					vn[0] * best_n[0] + vn[1] * best_n[1] + vn[2] * best_n[2],
				);
				if facing <= 0.0 {
					continue;
				}
				let taper = if st.end_taper > 0.0 {
					smoothstep(0.0, st.end_taper, best_t) * smoothstep(0.0, st.end_taper, 1.0 - best_t)
				} else {
					1.0
				};
				let falloff = (-(best_d_sq / (st.width * st.width))).exp();
				disp += st.depth * falloff * taper * facing;
			}
			if disp != 0.0 {
				sm.positions[vi] = [
					p[0] + vn[0] * disp,
					p[1] + vn[1] * disp,
					p[2] + vn[2] * disp,
				];
			}
		}

		if recompute_normals {
			let mut acc = vec![[0.0f32; 3]; sm.positions.len()];
			for tri in &sm.indices {
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				if i0 >= sm.positions.len() || i1 >= sm.positions.len() || i2 >= sm.positions.len() {
					continue;
				}
				let a = sm.positions[i0];
				let b = sm.positions[i1];
				let c = sm.positions[i2];
				let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
				let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
				let nx = e1[1] * e2[2] - e1[2] * e2[1];
				let ny = e1[2] * e2[0] - e1[0] * e2[2];
				let nz = e1[0] * e2[1] - e1[1] * e2[0];
				for idx in [i0, i1, i2] {
					acc[idx][0] += nx;
					acc[idx][1] += ny;
					acc[idx][2] += nz;
				}
			}
			for (n, a) in sm.normals.iter_mut().zip(acc.into_iter()) {
				let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
				if len > 1e-8 {
					*n = [a[0] / len, a[1] / len, a[2] / len];
				}
			}
		}
	}
	out
}

fn recompute_submesh_normals(sm: &mut crate::surface::SubMesh) {
	sm.normals = Surface::compute_smooth_normals(&sm.positions, &sm.indices);
}

/// Projects vertices of `surface` within `max_dist` onto `target` along `target`'s
/// outward normal by `offset`, using `parry3d` BVH closest-point queries.
///
/// When `preserve_thickness` is true, each submesh is shifted along its local target
/// normals relative to its closest signed distance so closed 3D volumes (such as
/// eyebrows, straps, or armor plates) retain their thickness instead of flattening.
pub fn smooth_surface(surface: &Surface, iterations: usize, strength: f32) -> Surface {
	smooth_surface_weighted(surface, iterations, strength, None)
}

pub fn smooth_surface_weighted(
	surface: &Surface,
	iterations: usize,
	strength: f32,
	weights_per_submesh: Option<&[Vec<f32>]>,
) -> Surface {
	let mut out = surface.clone();
	if iterations == 0 || strength <= 0.0 {
		return out;
	}
	let lambda = strength.clamp(0.0, 0.8);
	// Classic Taubin negative pass coefficient (mu < -lambda) prevents volume shrinkage.
	let mu = -lambda * 1.04;
	for (sm_idx, sm) in out.submeshes.iter_mut().enumerate() {
		let nv = sm.positions.len();
		if nv == 0 || sm.indices.is_empty() {
			continue;
		}
		let sm_weights = weights_per_submesh.and_then(|list| list.get(sm_idx));
		let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); nv];
		let mut edge_count: std::collections::HashMap<(usize, usize), usize> =
			std::collections::HashMap::with_capacity(sm.indices.len() * 2);
		for &[a, b, c] in &sm.indices {
			for (u, v) in [
				(a as usize, b as usize),
				(b as usize, c as usize),
				(c as usize, a as usize),
			] {
				if u < nv && v < nv && u != v {
					neighbors[u].push(v);
					neighbors[v].push(u);
					let key = if u < v { (u, v) } else { (v, u) };
					*edge_count.entry(key).or_insert(0) += 1;
				}
			}
		}
		for list in &mut neighbors {
			list.sort_unstable();
			list.dedup();
		}
		let mut is_boundary = vec![false; nv];
		for (&(u, v), &count) in &edge_count {
			if count == 1 {
				is_boundary[u] = true;
				is_boundary[v] = true;
			}
		}

		let mut next_positions = sm.positions.clone();
		for _ in 0..iterations {
			for factor in [lambda, mu] {
				for vi in 0..nv {
					if is_boundary[vi] || neighbors[vi].is_empty() {
						next_positions[vi] = sm.positions[vi];
						continue;
					}
					let w = sm_weights
						.and_then(|ws| ws.get(vi).copied())
						.unwrap_or(1.0)
						.clamp(0.0, 1.0);
					if w <= 1e-5 {
						next_positions[vi] = sm.positions[vi];
						continue;
					}
					let p = sm.positions[vi];
					let mut avg = [0.0f32; 3];
					for &ni in &neighbors[vi] {
						avg[0] += sm.positions[ni][0];
						avg[1] += sm.positions[ni][1];
						avg[2] += sm.positions[ni][2];
					}
					let inv = 1.0 / neighbors[vi].len() as f32;
					let scaled_factor = factor * w;
					next_positions[vi] = [
						p[0] + scaled_factor * (avg[0] * inv - p[0]),
						p[1] + scaled_factor * (avg[1] * inv - p[1]),
						p[2] + scaled_factor * (avg[2] * inv - p[2]),
					];
				}
				std::mem::swap(&mut sm.positions, &mut next_positions);
			}
		}
		recompute_submesh_normals(sm);
	}
	out
}

pub fn project_surface_onto(
	surface: &Surface,
	target: &Surface,
	offset: f32,
	max_dist: f32,
	preserve_thickness: bool,
	recompute_normals: bool,
	relax: usize,
	relax_strength: f32,
) -> Surface {
	let Some(query) = SurfaceQuery::from_surface(target) else {
		return surface.clone();
	};
	let mut out = surface.clone();
	for sm in &mut out.submeshes {
		if preserve_thickness {
			let hits: Vec<Option<(SurfaceHit, f32)>> = sm
				.positions
				.iter()
				.map(|&p| {
					let hit = query.closest_point(p);
					if hit.distance <= max_dist {
						let sd = (p[0] - hit.point[0]) * hit.normal[0]
							+ (p[1] - hit.point[1]) * hit.normal[1]
							+ (p[2] - hit.point[2]) * hit.normal[2];
						Some((hit, sd))
					} else {
						None
					}
				})
				.collect();
			let min_sd = hits
				.iter()
				.filter_map(|h| h.map(|(_, sd)| sd))
				.fold(f32::INFINITY, f32::min);
			if min_sd.is_finite() {
				let shift = offset - min_sd;
				for (p, h) in sm.positions.iter_mut().zip(hits.into_iter()) {
					if let Some((hit, _)) = h {
						*p = [
							p[0] + hit.normal[0] * shift,
							p[1] + hit.normal[1] * shift,
							p[2] + hit.normal[2] * shift,
						];
					}
				}
			}
		} else {
			// Skip vertices belonging exclusively to `recess` zone triangles so inset-extruded
			// cavities (mouth slits, eye sockets, nostrils, vents) are never flattened onto `target`.
			let nv = sm.positions.len();
			let mut touched_recess = vec![false; nv];
			let mut touched_outer = vec![false; nv];
			let mut tri_is_recess = vec![false; sm.indices.len()];
			for zone in &sm.zones {
				if zone.name == "recess" {
					for &[start, end] in &zone.ranges {
						let hi = end.min(tri_is_recess.len());
						for flag in &mut tri_is_recess[start.min(hi)..hi] {
							*flag = true;
						}
					}
				}
			}
			for (ti, &[a, b, c]) in sm.indices.iter().enumerate() {
				let is_r = tri_is_recess[ti];
				for vi in [a as usize, b as usize, c as usize] {
					if vi < nv {
						if is_r {
							touched_recess[vi] = true;
						} else {
							touched_outer[vi] = true;
						}
					}
				}
			}
			let is_recess_only: Vec<bool> = (0..nv)
				.map(|vi| touched_recess[vi] && !touched_outer[vi])
				.collect();

			// Project all outer vertices continuously onto `target` and record smooth target normals
			// so tangential relaxation operates in the target's tangent plane rather than the cage's.
			let mut target_normals = vec![[0.0f32, 1.0, 0.0]; nv];
			for (vi, p) in sm.positions.iter_mut().enumerate() {
				if is_recess_only[vi] {
					continue;
				}
				let hit = query.closest_point(*p);
				if hit.distance <= max_dist {
					*p = [
						hit.point[0] + hit.normal[0] * offset,
						hit.point[1] + hit.normal[1] * offset,
						hit.point[2] + hit.normal[2] * offset,
					];
					target_normals[vi] = hit.normal;
				}
			}

			// Optional tangential Laplacian relaxation + re-projection: equalizes vertex spacing
			// along the smooth target tangent plane without shrinking volume or blurring silhouettes.
			if relax > 0 && relax_strength > 0.0 {
				let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); nv];
				for &[a, b, c] in &sm.indices {
					for (u, v) in [(a as usize, b as usize), (b as usize, c as usize), (c as usize, a as usize)] {
						if u < nv && v < nv && u != v {
							neighbors[u].push(v);
							neighbors[v].push(u);
						}
					}
				}
				for list in &mut neighbors {
					list.sort_unstable();
					list.dedup();
				}
				// Detect open boundary vertices so we keep neck/open edges pinned cleanly.
				let mut edge_count: std::collections::HashMap<(usize, usize), usize> =
					std::collections::HashMap::with_capacity(sm.indices.len() * 2);
				for &[a, b, c] in &sm.indices {
					for (u, v) in [(a as usize, b as usize), (b as usize, c as usize), (c as usize, a as usize)] {
						let key = if u < v { (u, v) } else { (v, u) };
						*edge_count.entry(key).or_insert(0) += 1;
					}
				}
				let mut is_boundary = vec![false; nv];
				for (&(u, v), &count) in &edge_count {
					if count == 1 && u < nv && v < nv {
						is_boundary[u] = true;
						is_boundary[v] = true;
					}
				}

				let step = relax_strength.clamp(0.0, 1.0);
				for _ in 0..relax {
					let mut next_positions = sm.positions.clone();
					let mut next_normals = target_normals.clone();
					for vi in 0..nv {
						if is_boundary[vi] || is_recess_only[vi] || neighbors[vi].is_empty() {
							continue;
						}
						let p = sm.positions[vi];
						let n = target_normals[vi];
						let mut avg = [0.0f32; 3];
						for &ni in &neighbors[vi] {
							avg[0] += sm.positions[ni][0];
							avg[1] += sm.positions[ni][1];
							avg[2] += sm.positions[ni][2];
						}
						let inv = 1.0 / neighbors[vi].len() as f32;
						let dx = avg[0] * inv - p[0];
						let dy = avg[1] * inv - p[1];
						let dz = avg[2] * inv - p[2];
						let dn = dx * n[0] + dy * n[1] + dz * n[2];
						let candidate = [
							p[0] + step * (dx - dn * n[0]),
							p[1] + step * (dy - dn * n[1]),
							p[2] + step * (dz - dn * n[2]),
						];
						let hit = query.closest_point(candidate);
						if hit.distance <= max_dist {
							next_positions[vi] = [
								hit.point[0] + hit.normal[0] * offset,
								hit.point[1] + hit.normal[1] * offset,
								hit.point[2] + hit.normal[2] * offset,
							];
							next_normals[vi] = hit.normal;
						} else {
							next_positions[vi] = candidate;
						}
					}
					sm.positions = next_positions;
					target_normals = next_normals;
				}
			}
		}
		if recompute_normals {
			recompute_submesh_normals(sm);
		}
	}
	out
}

/// Ensures each closed submesh in `surface` has outward-facing triangle winding
/// by checking signed volume; submeshes with negative signed volume have their
/// triangle winding flipped and vertex normals/tangent handedness negated.
pub fn orient_surface_outward(surface: &Surface) -> Surface {
	let mut out = surface.clone();
	for sm in &mut out.submeshes {
		let pos_len = sm.positions.len();
		let mut signed_volume = 0.0f64;
		for tri in &sm.indices {
			let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
			if i0 >= pos_len || i1 >= pos_len || i2 >= pos_len {
				continue;
			}
			let a = sm.positions[i0];
			let b = sm.positions[i1];
			let c = sm.positions[i2];
			let (ax, ay, az) = (a[0] as f64, a[1] as f64, a[2] as f64);
			let (bx, by, bz) = (b[0] as f64, b[1] as f64, b[2] as f64);
			let (cx, cy, cz) = (c[0] as f64, c[1] as f64, c[2] as f64);
			signed_volume += (ax * (by * cz - bz * cy)
				+ ay * (bz * cx - bx * cz)
				+ az * (bx * cy - by * cx))
				/ 6.0;
		}
		if signed_volume < 0.0 {
			for tri in &mut sm.indices {
				tri.swap(1, 2);
			}
			for n in &mut sm.normals {
				*n = [-n[0], -n[1], -n[2]];
			}
			for t in &mut sm.tangents {
				t[3] = -t[3];
			}
		}
	}
	out
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::surface::{PbrMaterial, SubMesh};

	fn plane_surface(z: f32) -> Surface {
		let sm = SubMesh {
			positions: vec![
				[-1.0, -1.0, z],
				[1.0, -1.0, z],
				[1.0, 1.0, z],
				[-1.0, 1.0, z],
			],
			normals: vec![[0.0, 0.0, 1.0]; 4],
			tangents: vec![],
			colors: vec![],
			uvs: vec![],
			biome_weights: vec![],
			joints: vec![],
			weights: vec![],
			skin_index: None,
			indices: vec![[0, 1, 2], [0, 2, 3]],
			material: PbrMaterial::default(),
			texture: None,
			sdf_info: None,
			instance_transforms: vec![],
			instance_colors: vec![],
			instance_normals: vec![],
			instance_joints: vec![],
			instance_weights: vec![],
			zones: vec![],
		};
		Surface {
			submeshes: vec![sm],
			joints: vec![],
			skins: vec![],
			placements: vec![],
		}
	}

	#[test]
	fn surface_query_finds_closest_point_and_normal() {
		let target = plane_surface(0.5);
		let q = SurfaceQuery::from_surface(&target).unwrap();
		let hit = q.closest_point([0.25, -0.1, 0.9]);
		assert!((hit.point[0] - 0.25).abs() < 1e-4);
		assert!((hit.point[1] + 0.1).abs() < 1e-4);
		assert!((hit.point[2] - 0.5).abs() < 1e-4);
		assert!((hit.distance - 0.4).abs() < 1e-4);
		assert!((hit.normal[2] - 1.0).abs() < 1e-4);
	}

	#[test]
	fn project_surface_onto_snaps_with_offset() {
		let target = plane_surface(0.0);
		let floating = plane_surface(0.2);
		let snapped = project_surface_onto(&floating, &target, 0.05, 1.0, false, false, 0, 0.0);
		for p in &snapped.submeshes[0].positions {
			assert!((p[2] - 0.05).abs() < 1e-4);
		}
	}

	#[test]
	fn project_surface_onto_preserves_thickness() {
		let target = plane_surface(0.0);
		let mut slab = plane_surface(0.2);
		slab.submeshes[0].positions.push([0.0, 0.0, 0.5]);
		let shifted = project_surface_onto(&slab, &target, 0.05, 1.0, true, false, 0, 0.0);
		let zs: Vec<f32> = shifted.submeshes[0].positions.iter().map(|p| p[2]).collect();
		assert!((zs[0] - 0.05).abs() < 1e-4);
		assert!((zs[4] - 0.35).abs() < 1e-4);
	}

	#[test]
	fn orient_surface_outward_flips_negative_volume() {
		let mut surf = Surface {
			submeshes: vec![SubMesh {
				positions: vec![
					[0.0, 0.0, 0.0],
					[1.0, 0.0, 0.0],
					[0.0, 1.0, 0.0],
					[0.0, 0.0, 1.0],
				],
				normals: vec![[0.0, 0.0, -1.0]; 4],
				tangents: vec![[1.0, 0.0, 0.0, 1.0]; 4],
				colors: vec![],
				uvs: vec![],
				biome_weights: vec![],
				joints: vec![],
				weights: vec![],
				skin_index: None,
				// Deliberately inverted tetrahedron winding
				indices: vec![[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]],
				material: PbrMaterial::default(),
				texture: None,
				sdf_info: None,
				instance_transforms: vec![],
				instance_colors: vec![],
				instance_normals: vec![],
				instance_joints: vec![],
				instance_weights: vec![],
				zones: vec![],
			}],
			joints: vec![],
			skins: vec![],
			placements: vec![],
		};
		surf = orient_surface_outward(&surf);
		assert!(surf.submeshes[0].normals[0][2] > 0.0);
		assert!((surf.submeshes[0].tangents[0][3] + 1.0).abs() < 1e-6);
		let mut vol = 0.0f32;
		for tri in &surf.submeshes[0].indices {
			let a = surf.submeshes[0].positions[tri[0] as usize];
			let b = surf.submeshes[0].positions[tri[1] as usize];
			let c = surf.submeshes[0].positions[tri[2] as usize];
			vol += (a[0] * (b[1] * c[2] - b[2] * c[1])
				+ a[1] * (b[2] * c[0] - b[0] * c[2])
				+ a[2] * (b[0] * c[1] - b[1] * c[0]))
				/ 6.0;
		}
		assert!(vol > 0.0);
	}
}

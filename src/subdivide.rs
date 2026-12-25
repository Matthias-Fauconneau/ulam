//! Adaptive local conforming triangle subdivision for [`SubMesh`].
//!
//! Performs up to `max_passes` iterations of edge-midpoint splitting on triangles
//! near active stroke segments whose edges exceed the stroke's target edge length.
//! Every split triangle uses a conforming 1-to-2, 1-to-3, or 1-to-4 pattern keyed
//! by canonical edge `(min(a, b), max(a, b))`, preserving watertight connectivity
//! with zero T-junctions.
//!
//! All aligned per-vertex attributes (`normals`, `tangents`, `colors`, `uvs`,
//! `biome_weights`, `joints`/`weights`) are interpolated when new midpoints are
//! created, with skinning weights blended and renormalized to the top 4 joints.

use std::collections::HashMap;
use crate::surface::SubMesh;

/// A single projected polyline segment used to drive local subdivision or sculpting.
#[derive(Debug, Clone, Copy)]
pub struct StrokeSegment {
	pub a: [f32; 3],
	pub b: [f32; 3],
	pub normal: [f32; 3],
}

/// Subdivision parameters for a single stroke polyline.
#[derive(Debug, Clone, Copy)]
pub struct SubdivStroke<'a> {
	pub segments: &'a [StrokeSegment],
	pub bmin: [f32; 3],
	pub bmax: [f32; 3],
	pub support_sq: f32,
	pub target_edge_sq: f32,
	pub max_subdiv: usize,
}

impl<'a> SubdivStroke<'a> {
	/// Builds a [`SubdivStroke`] with precomputed AABB covering `support` around every segment.
	pub fn new(
		segments: &'a [StrokeSegment],
		support: f32,
		target_edge: f32,
		max_subdiv: usize,
	) -> Option<Self> {
		if segments.is_empty() || max_subdiv == 0 {
			return None;
		}
		let mut bmin = [f32::INFINITY; 3];
		let mut bmax = [f32::NEG_INFINITY; 3];
		for seg in segments {
			for axis in 0..3 {
				bmin[axis] = bmin[axis].min(seg.a[axis].min(seg.b[axis]) - support);
				bmax[axis] = bmax[axis].max(seg.a[axis].max(seg.b[axis]) + support);
			}
		}
		let safe_target = target_edge.max(1e-5);
		Some(Self {
			segments,
			bmin,
			bmax,
			support_sq: support * support,
			target_edge_sq: safe_target * safe_target,
			max_subdiv,
		})
	}
}

/// Closest squared distance from point `p` to segment `(seg.a, seg.b)`, plus segment normal.
#[inline]
pub fn closest_segment_dist_sq(p: [f32; 3], seg: &StrokeSegment) -> (f32, f32) {
	let abx = seg.b[0] - seg.a[0];
	let aby = seg.b[1] - seg.a[1];
	let abz = seg.b[2] - seg.a[2];
	let apx = p[0] - seg.a[0];
	let apy = p[1] - seg.a[1];
	let apz = p[2] - seg.a[2];
	let denom = (abx * abx + aby * aby + abz * abz).max(1e-8);
	let u = ((apx * abx + apy * aby + apz * abz) / denom).clamp(0.0, 1.0);
	let rx = apx - abx * u;
	let ry = apy - aby * u;
	let rz = apz - abz * u;
	(rx * rx + ry * ry + rz * rz, u)
}

#[inline]
fn point_in_aabb(p: [f32; 3], bmin: [f32; 3], bmax: [f32; 3]) -> bool {
	p[0] >= bmin[0]
		&& p[0] <= bmax[0]
		&& p[1] >= bmin[1]
		&& p[1] <= bmax[1]
		&& p[2] >= bmin[2]
		&& p[2] <= bmax[2]
}

fn interpolate_skin_weights(
	ja: [u16; 4],
	wa: [f32; 4],
	jb: [u16; 4],
	wb: [f32; 4],
) -> ([u16; 4], [f32; 4]) {
	let mut combined: Vec<(u16, f32)> = Vec::with_capacity(8);
	for (j, w) in ja.iter().zip(wa.iter()).chain(jb.iter().zip(wb.iter())) {
		if *w > 0.0 {
			if let Some(entry) = combined.iter_mut().find(|(ej, _)| *ej == *j) {
				entry.1 += 0.5 * *w;
			} else {
				combined.push((*j, 0.5 * *w));
			}
		}
	}
	combined.sort_by(|x, y| y.1.total_cmp(&x.1));
	let mut out_j = [0u16; 4];
	let mut out_w = [0.0f32; 4];
	let mut wsum = 0.0f32;
	for (i, &(j, w)) in combined.iter().take(4).enumerate() {
		out_j[i] = j;
		out_w[i] = w;
		wsum += w;
	}
	if wsum > 1e-8 {
		for w in &mut out_w {
			*w /= wsum;
		}
	}
	(out_j, out_w)
}

/// Subdivision parameters for an axis-aligned region.
#[derive(Debug, Clone, Copy)]
pub struct SubdivRegion {
	pub bmin: [f32; 3],
	pub bmax: [f32; 3],
	pub target_edge_sq: f32,
	pub max_subdiv: usize,
}

impl SubdivRegion {
	/// Builds a [`SubdivRegion`] handling swapped min/max corners cleanly.
	pub fn new(min: [f32; 3], max: [f32; 3], target_edge: f32, max_subdiv: usize) -> Option<Self> {
		if max_subdiv == 0 {
			return None;
		}
		let safe_target = target_edge.max(1e-5);
		Some(Self {
			bmin: [min[0].min(max[0]), min[1].min(max[1]), min[2].min(max[2])],
			bmax: [min[0].max(max[0]), min[1].max(max[1]), min[2].max(max[2])],
			target_edge_sq: safe_target * safe_target,
			max_subdiv,
		})
	}
}

/// Adaptively subdivides edges of `sm` that lie within any active stroke's support
/// volume and exceed that stroke's target edge length.
///
/// Out-of-bounds triangle indices are passed through unchanged without panicking.
pub fn subdivide_submesh_near_strokes(sm: &mut SubMesh, strokes: &[SubdivStroke<'_>]) {
	if strokes.is_empty() {
		return;
	}
	let max_passes = strokes.iter().map(|s| s.max_subdiv).max().unwrap_or(0);
	if max_passes == 0 {
		return;
	}
	let mut all_bmin = [f32::INFINITY; 3];
	let mut all_bmax = [f32::NEG_INFINITY; 3];
	let mut min_target_edge_sq = f32::INFINITY;
	for st in strokes {
		for axis in 0..3 {
			all_bmin[axis] = all_bmin[axis].min(st.bmin[axis]);
			all_bmax[axis] = all_bmax[axis].max(st.bmax[axis]);
		}
		min_target_edge_sq = min_target_edge_sq.min(st.target_edge_sq);
	}
	subdivide_submesh_with_predicate(
		sm,
		all_bmin,
		all_bmax,
		min_target_edge_sq,
		max_passes,
		|pass, mid_p, mid_n, edge_len_sq| {
			for st in strokes {
				if pass >= st.max_subdiv || edge_len_sq <= st.target_edge_sq {
					continue;
				}
				if !point_in_aabb(mid_p, st.bmin, st.bmax) {
					continue;
				}
				let mut best_d_sq = f32::INFINITY;
				let mut best_n = [0.0f32, 1.0, 0.0];
				for seg in st.segments {
					let (d_sq, _) = closest_segment_dist_sq(mid_p, seg);
					if d_sq < best_d_sq {
						best_d_sq = d_sq;
						best_n = seg.normal;
					}
				}
				if best_d_sq < st.support_sq {
					let dot = mid_n[0] * best_n[0] + mid_n[1] * best_n[1] + mid_n[2] * best_n[2];
					if dot > 0.0 {
						return true;
					}
				}
			}
			false
		},
	);
}

/// Adaptively subdivides edges of `sm` that lie inside any region AABB and exceed
/// that region's target edge length.
pub fn subdivide_submesh_in_regions(sm: &mut SubMesh, regions: &[SubdivRegion]) {
	if regions.is_empty() {
		return;
	}
	let max_passes = regions.iter().map(|r| r.max_subdiv).max().unwrap_or(0);
	if max_passes == 0 {
		return;
	}
	let mut all_bmin = [f32::INFINITY; 3];
	let mut all_bmax = [f32::NEG_INFINITY; 3];
	let mut min_target_edge_sq = f32::INFINITY;
	for r in regions {
		for axis in 0..3 {
			all_bmin[axis] = all_bmin[axis].min(r.bmin[axis]);
			all_bmax[axis] = all_bmax[axis].max(r.bmax[axis]);
		}
		min_target_edge_sq = min_target_edge_sq.min(r.target_edge_sq);
	}
	subdivide_submesh_with_predicate(
		sm,
		all_bmin,
		all_bmax,
		min_target_edge_sq,
		max_passes,
		|pass, mid_p, _mid_n, edge_len_sq| {
			regions.iter().any(|r| {
				pass < r.max_subdiv
					&& edge_len_sq > r.target_edge_sq
					&& point_in_aabb(mid_p, r.bmin, r.bmax)
			})
		},
	);
}

fn subdivide_submesh_with_predicate<F>(
	sm: &mut SubMesh,
	all_bmin: [f32; 3],
	all_bmax: [f32; 3],
	min_target_edge_sq: f32,
	max_passes: usize,
	should_split: F,
) where
	F: Fn(usize, [f32; 3], [f32; 3], f32) -> bool,
{
	if sm.indices.is_empty() || sm.positions.is_empty() {
		return;
	}
	if sm.normals.len() != sm.positions.len() {
		sm.normals = vec![[0.0, 1.0, 0.0]; sm.positions.len()];
	}

	for pass in 0..max_passes {
		let mut edge_mid: HashMap<(u32, u32), u32> = HashMap::new();
		let mut split_edge = |a: u32, b: u32, sm: &mut SubMesh| -> Option<u32> {
			let key = if a < b { (a, b) } else { (b, a) };
			if let Some(&mid) = edge_mid.get(&key) {
				return Some(mid);
			}
			let pa = sm.positions[a as usize];
			let pb = sm.positions[b as usize];
			let dx = pb[0] - pa[0];
			let dy = pb[1] - pa[1];
			let dz = pb[2] - pa[2];
			let edge_len_sq = dx * dx + dy * dy + dz * dz;
			if edge_len_sq <= min_target_edge_sq {
				return None;
			}
			let mid_p = [
				0.5 * (pa[0] + pb[0]),
				0.5 * (pa[1] + pb[1]),
				0.5 * (pa[2] + pb[2]),
			];
			if !point_in_aabb(mid_p, all_bmin, all_bmax) {
				return None;
			}
			let na = sm.normals[a as usize];
			let nb = sm.normals[b as usize];
			let mn = [na[0] + nb[0], na[1] + nb[1], na[2] + nb[2]];
			let mn_len = (mn[0] * mn[0] + mn[1] * mn[1] + mn[2] * mn[2]).sqrt();
			let mid_n = if mn_len > 1e-8 {
				[mn[0] / mn_len, mn[1] / mn_len, mn[2] / mn_len]
			} else {
				na
			};

			if !should_split(pass, mid_p, mid_n, edge_len_sq) {
				return None;
			}

			let new_idx = sm.positions.len() as u32;
			sm.positions.push(mid_p);
			sm.normals.push(mid_n);
			if sm.tangents.len() == new_idx as usize {
				let ta = sm.tangents[a as usize];
				let tb = sm.tangents[b as usize];
				let tx = ta[0] + tb[0];
				let ty = ta[1] + tb[1];
				let tz = ta[2] + tb[2];
				let tlen = (tx * tx + ty * ty + tz * tz).sqrt();
				sm.tangents.push(if tlen > 1e-8 {
					[tx / tlen, ty / tlen, tz / tlen, ta[3]]
				} else {
					ta
				});
			}
			if sm.colors.len() == new_idx as usize {
				let ca = sm.colors[a as usize];
				let cb = sm.colors[b as usize];
				sm.colors.push([
					0.5 * (ca[0] + cb[0]),
					0.5 * (ca[1] + cb[1]),
					0.5 * (ca[2] + cb[2]),
				]);
			}
			if sm.uvs.len() == new_idx as usize {
				let ua = sm.uvs[a as usize];
				let ub = sm.uvs[b as usize];
				sm.uvs.push([0.5 * (ua[0] + ub[0]), 0.5 * (ua[1] + ub[1])]);
			}
			if sm.biome_weights.len() == new_idx as usize {
				sm.biome_weights.push(0.5 * (sm.biome_weights[a as usize] + sm.biome_weights[b as usize]));
			}
			if sm.joints.len() == new_idx as usize && sm.weights.len() == new_idx as usize {
				let (j, w) = interpolate_skin_weights(
					sm.joints[a as usize],
					sm.weights[a as usize],
					sm.joints[b as usize],
					sm.weights[b as usize],
				);
				sm.joints.push(j);
				sm.weights.push(w);
			}
			edge_mid.insert(key, new_idx);
			Some(new_idx)
		};

		let orig_tris = sm.indices.clone();
		let mut new_tris = Vec::with_capacity(orig_tris.len());
		let mut any_split = false;
		for tri in orig_tris {
			let (v0, v1, v2) = (tri[0], tri[1], tri[2]);
			let pos_len = sm.positions.len();
			if v0 as usize >= pos_len || v1 as usize >= pos_len || v2 as usize >= pos_len {
				new_tris.push([v0, v1, v2]);
				continue;
			}
			let p0 = sm.positions[v0 as usize];
			let p1 = sm.positions[v1 as usize];
			let p2 = sm.positions[v2 as usize];
			let tmin_x = p0[0].min(p1[0]).min(p2[0]);
			let tmax_x = p0[0].max(p1[0]).max(p2[0]);
			let tmin_y = p0[1].min(p1[1]).min(p2[1]);
			let tmax_y = p0[1].max(p1[1]).max(p2[1]);
			let tmin_z = p0[2].min(p1[2]).min(p2[2]);
			let tmax_z = p0[2].max(p1[2]).max(p2[2]);
			if tmax_x < all_bmin[0]
				|| tmin_x > all_bmax[0]
				|| tmax_y < all_bmin[1]
				|| tmin_y > all_bmax[1]
				|| tmax_z < all_bmin[2]
				|| tmin_z > all_bmax[2]
			{
				new_tris.push([v0, v1, v2]);
				continue;
			}
			let m01 = split_edge(v0, v1, sm);
			let m12 = split_edge(v1, v2, sm);
			let m20 = split_edge(v2, v0, sm);
			match (m01, m12, m20) {
				(None, None, None) => new_tris.push([v0, v1, v2]),
				(Some(a), None, None) => {
					any_split = true;
					new_tris.push([v0, a, v2]);
					new_tris.push([a, v1, v2]);
				},
				(None, Some(b), None) => {
					any_split = true;
					new_tris.push([v0, v1, b]);
					new_tris.push([v0, b, v2]);
				},
				(None, None, Some(c)) => {
					any_split = true;
					new_tris.push([v0, v1, c]);
					new_tris.push([c, v1, v2]);
				},
				(Some(a), Some(b), None) => {
					any_split = true;
					new_tris.push([v0, a, v2]);
					new_tris.push([a, b, v2]);
					new_tris.push([a, v1, b]);
				},
				(None, Some(b), Some(c)) => {
					any_split = true;
					new_tris.push([v0, v1, c]);
					new_tris.push([c, v1, b]);
					new_tris.push([c, b, v2]);
				},
				(Some(a), None, Some(c)) => {
					any_split = true;
					new_tris.push([v0, a, c]);
					new_tris.push([a, v1, v2]);
					new_tris.push([a, v2, c]);
				},
				(Some(a), Some(b), Some(c)) => {
					any_split = true;
					new_tris.push([v0, a, c]);
					new_tris.push([a, v1, b]);
					new_tris.push([c, b, v2]);
					new_tris.push([a, b, c]);
				},
			}
		}
		sm.indices = new_tris;
		if !any_split {
			break;
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::surface::PbrMaterial;

	fn two_tri_quad() -> SubMesh {
		SubMesh {
			positions: vec![
				[0.0, 0.0, 0.0],
				[1.0, 0.0, 0.0],
				[1.0, 1.0, 0.0],
				[0.0, 1.0, 0.0],
			],
			normals: vec![[0.0, 0.0, 1.0]; 4],
			tangents: vec![],
			colors: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]],
			uvs: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
			biome_weights: vec![],
			joints: vec![[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]],
			weights: vec![[1.0, 0.0, 0.0, 0.0]; 4],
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
		}
	}

	#[test]
	fn subdivides_near_stroke_and_interpolates_attributes() {
		let mut sm = two_tri_quad();
		let segs = [StrokeSegment {
			a: [0.0, 0.5, 0.0],
			b: [1.0, 0.5, 0.0],
			normal: [0.0, 0.0, 1.0],
		}];
		let stroke = SubdivStroke::new(&segs, 0.25, 0.4, 1).unwrap();
		subdivide_submesh_near_strokes(&mut sm, &[stroke]);

		assert!(sm.indices.len() > 2);
		assert_eq!(sm.normals.len(), sm.positions.len());
		assert_eq!(sm.colors.len(), sm.positions.len());
		assert_eq!(sm.uvs.len(), sm.positions.len());
		assert_eq!(sm.joints.len(), sm.positions.len());
		assert_eq!(sm.weights.len(), sm.positions.len());
		// Verify skinning weights stay normalized on newly created vertices.
		for w in &sm.weights {
			let sum: f32 = w.iter().sum();
			assert!((sum - 1.0).abs() < 1e-5);
		}
	}

	#[test]
	fn ignores_distant_stroke_and_out_of_bounds_indices() {
		let mut sm = two_tri_quad();
		sm.indices.push([0, 1, 999]);
		let segs = [StrokeSegment {
			a: [10.0, 10.0, 0.0],
			b: [11.0, 10.0, 0.0],
			normal: [0.0, 0.0, 1.0],
		}];
		let stroke = SubdivStroke::new(&segs, 0.1, 0.05, 2).unwrap();
		subdivide_submesh_near_strokes(&mut sm, &[stroke]);
		assert_eq!(sm.indices.len(), 3);
		assert_eq!(sm.positions.len(), 4);
	}
}

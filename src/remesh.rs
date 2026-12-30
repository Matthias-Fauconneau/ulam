//! Botsch-Kobbelt isotropic (and optional curvature-adaptive) triangle remeshing.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use crate::{
	sculpt::SurfaceQuery,
	surface::{SubMesh, Surface},
};

#[derive(Default)]
struct FxHasher {
	state: u64,
}

impl Hasher for FxHasher {
	#[inline]
	fn finish(&self) -> u64 {
		self.state
	}
	#[inline]
	fn write(&mut self, bytes: &[u8]) {
		for chunk in bytes.chunks_exact(8) {
			let word = u64::from_ne_bytes(chunk.try_into().unwrap());
			self.state = (self.state.rotate_left(5) ^ word).wrapping_mul(0x517cc1b727220a95);
		}
		for &b in bytes.chunks_exact(8).remainder() {
			self.state = (self.state.rotate_left(5) ^ b as u64).wrapping_mul(0x517cc1b727220a95);
		}
	}
	#[inline]
	fn write_u64(&mut self, i: u64) {
		self.state = (self.state.rotate_left(5) ^ i).wrapping_mul(0x517cc1b727220a95);
	}
}

type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;
type FxHashSet<T> = HashSet<T, BuildHasherDefault<FxHasher>>;

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	[a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	[a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
	[a[0] * s, a[1] * s, a[2] * s]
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

#[inline]
fn norm3(a: [f32; 3]) -> [f32; 3] {
	let l = len3(a);
	if l > 1e-12 {
		[a[0] / l, a[1] / l, a[2] / l]
	} else {
		[0.0, 1.0, 0.0]
	}
}

#[inline]
fn edge_key_u64(a: u32, b: u32) -> u64 {
	let (u, v) = if a < b { (a, b) } else { (b, a) };
	((u as u64) << 32) | (v as u64)
}

#[derive(Clone, Copy)]
struct EdgeInc {
	key: u64,
	tri: u32,
	opp: u32,
}

fn build_sorted_edges(indices: &[[u32; 3]]) -> Vec<EdgeInc> {
	let mut edges = Vec::with_capacity(indices.len() * 3);
	for (ti, tri) in indices.iter().enumerate() {
		let ti = ti as u32;
		let e = [(tri[0], tri[1], tri[2]), (tri[1], tri[2], tri[0]), (tri[2], tri[0], tri[1])];
		for (u, v, opp) in e {
			if u != v {
				edges.push(EdgeInc { key: edge_key_u64(u, v), tri: ti, opp });
			}
		}
	}
	edges.sort_unstable_by_key(|e| e.key);
	edges
}

#[inline]
fn for_each_edge_group(edges: &[EdgeInc], mut f: impl FnMut(u32, u32, &[EdgeInc])) {
	let mut i = 0;
	while i < edges.len() {
		let key = edges[i].key;
		let mut j = i + 1;
		while j < edges.len() && edges[j].key == key {
			j += 1;
		}
		let u = (key >> 32) as u32;
		let v = key as u32;
		f(u, v, &edges[i..j]);
		i = j;
	}
}

fn build_boundary_mask(n: usize, edges: &[EdgeInc]) -> Vec<bool> {
	let mut boundary = vec![false; n];
	for_each_edge_group(edges, |u, v, group| {
		if group.len() == 1 {
			if (u as usize) < n {
				boundary[u as usize] = true;
			}
			if (v as usize) < n {
				boundary[v as usize] = true;
			}
		}
	});
	boundary
}

fn compute_local_target_edges(
	positions: &[[f32; 3]],
	indices: &[[u32; 3]],
	target_edge: f32,
	adaptivity: f32,
) -> Vec<f32> {
	let n = positions.len();
	if adaptivity <= 1e-5 || n == 0 || indices.is_empty() {
		return vec![target_edge; n];
	}

	let mut neighbor_sum = vec![[0.0f32; 3]; n];
	let mut neighbor_count = vec![0u32; n];
	for tri in indices {
		for k in 0..3 {
			let a = tri[k] as usize;
			let b = tri[(k + 1) % 3] as usize;
			if a < n && b < n && a != b {
				neighbor_sum[a] = add3(neighbor_sum[a], positions[b]);
				neighbor_count[a] += 1;
				neighbor_sum[b] = add3(neighbor_sum[b], positions[a]);
				neighbor_count[b] += 1;
			}
		}
	}

	let mut curv = vec![0.0f32; n];
	for i in 0..n {
		if neighbor_count[i] > 0 {
			let avg = scale3(neighbor_sum[i], 1.0 / neighbor_count[i] as f32);
			curv[i] = len3(sub3(avg, positions[i])) / target_edge.max(1e-6);
		}
	}

	let mut sorted = curv.clone();
	sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
	let ref_curv = sorted[(n * 9 / 10).min(n - 1)].max(0.05);

	let min_edge = target_edge * 0.45;
	let max_edge = target_edge * 1.75;
	curv.into_iter()
		.map(|c| {
			let norm_c = (c / ref_curv).clamp(0.0, 2.5);
			let h = target_edge / (1.0 + adaptivity * norm_c);
			h.clamp(min_edge, max_edge)
		})
		.collect()
}

fn split_long_edges(sm: &mut SubMesh, target_edges: &mut Vec<f32>, preserve_bounds: bool) {
	let edges = build_sorted_edges(&sm.indices);
	let mut split_map: FxHashMap<u64, u32> = FxHashMap::default();
	let has_uvs = sm.uvs.len() == sm.positions.len();
	let has_colors = sm.colors.len() == sm.positions.len();
	let has_normals = sm.normals.len() == sm.positions.len();

	for_each_edge_group(&edges, |u, v, group| {
		if preserve_bounds && group.len() == 1 {
			return;
		}
		let pu = sm.positions[u as usize];
		let pv = sm.positions[v as usize];
		let local_h = 0.5 * (target_edges[u as usize] + target_edges[v as usize]);
		let len = len3(sub3(pv, pu));
		if len > (4.0 / 3.0) * local_h {
			let mid_idx = sm.positions.len() as u32;
			sm.positions.push(scale3(add3(pu, pv), 0.5));
			target_edges.push(local_h);
			if has_normals {
				sm.normals.push(norm3(add3(sm.normals[u as usize], sm.normals[v as usize])));
			}
			if has_uvs {
				let uu = sm.uvs[u as usize];
				let uv = sm.uvs[v as usize];
				sm.uvs.push([0.5 * (uu[0] + uv[0]), 0.5 * (uu[1] + uv[1])]);
			}
			if has_colors {
				let cu = sm.colors[u as usize];
				let cv = sm.colors[v as usize];
				sm.colors.push([
					0.5 * (cu[0] + cv[0]),
					0.5 * (cu[1] + cv[1]),
					0.5 * (cu[2] + cv[2]),
				]);
			}
			split_map.insert(edge_key_u64(u, v), mid_idx);
		}
	});

	if split_map.is_empty() {
		return;
	}

	let old_indices = std::mem::take(&mut sm.indices);
	let mut new_indices = Vec::with_capacity(old_indices.len() + split_map.len() * 2);

	for tri in old_indices {
		let [v0, v1, v2] = tri;
		let m01 = split_map.get(&edge_key_u64(v0, v1)).copied();
		let m12 = split_map.get(&edge_key_u64(v1, v2)).copied();
		let m20 = split_map.get(&edge_key_u64(v2, v0)).copied();

		match (m01, m12, m20) {
			(None, None, None) => new_indices.push([v0, v1, v2]),
			(Some(a), None, None) => {
				new_indices.push([v0, a, v2]);
				new_indices.push([a, v1, v2]);
			}
			(None, Some(b), None) => {
				new_indices.push([v0, v1, b]);
				new_indices.push([v0, b, v2]);
			}
			(None, None, Some(c)) => {
				new_indices.push([v0, v1, c]);
				new_indices.push([c, v1, v2]);
			}
			(Some(a), Some(b), None) => {
				new_indices.push([a, v1, b]);
				new_indices.push([v0, a, b]);
				new_indices.push([v0, b, v2]);
			}
			(None, Some(b), Some(c)) => {
				new_indices.push([c, b, v2]);
				new_indices.push([v0, v1, b]);
				new_indices.push([v0, b, c]);
			}
			(Some(a), None, Some(c)) => {
				new_indices.push([v0, a, c]);
				new_indices.push([a, v1, v2]);
				new_indices.push([a, v2, c]);
			}
			(Some(a), Some(b), Some(c)) => {
				new_indices.push([v0, a, c]);
				new_indices.push([a, v1, b]);
				new_indices.push([c, b, v2]);
				new_indices.push([a, b, c]);
			}
		}
	}

	sm.indices = new_indices;
}

fn collapse_short_edges(sm: &mut SubMesh, target_edges: &[f32], preserve_bounds: bool) {
	let n = sm.positions.len();
	let edges = build_sorted_edges(&sm.indices);
	let boundary = if preserve_bounds {
		build_boundary_mask(n, &edges)
	} else {
		vec![false; n]
	};

	let mut candidates: Vec<(u32, u32, f32)> = Vec::new();
	for_each_edge_group(&edges, |u, v, group| {
		if group.len() != 2 {
			return;
		}
		if boundary[u as usize] || boundary[v as usize] {
			return;
		}
		let local_h = 0.5 * (target_edges[u as usize] + target_edges[v as usize]);
		let len = len3(sub3(sm.positions[v as usize], sm.positions[u as usize]));
		if len < (4.0 / 5.0) * local_h {
			candidates.push((u, v, len));
		}
	});
	drop(edges);
	candidates.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));

	// Build vertex-to-triangle adjacency
	let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); n];
	for (ti, tri) in sm.indices.iter().enumerate() {
		vert_tris[tri[0] as usize].push(ti);
		vert_tris[tri[1] as usize].push(ti);
		vert_tris[tri[2] as usize].push(ti);
	}

	let mut remap: Vec<u32> = (0..n as u32).collect();
	let mut touched = vec![false; n];
	let mut dead_tri = vec![false; sm.indices.len()];
	let mut neighbors_u: Vec<u32> = Vec::with_capacity(16);
	let mut neighbors_v: Vec<u32> = Vec::with_capacity(16);

	for (u, v, _) in candidates {
		let ui = u as usize;
		let vi = v as usize;
		if touched[ui] || touched[vi] {
			continue;
		}
		let pu = sm.positions[ui];
		let pv = sm.positions[vi];
		let mid = scale3(add3(pu, pv), 0.5);

		// Check link condition (manifoldness guard) and that collapsing u and v to midpoint
		// does not flip any incident non-degenerate triangle.
		let mut flips = false;
		let mut shared_count = 0usize;
		neighbors_u.clear();
		neighbors_v.clear();
		let mut live_u = 0usize;
		let mut live_v = 0usize;
		for &ti in &vert_tris[ui] {
			if dead_tri[ti] {
				continue;
			}
			live_u += 1;
			let tri = sm.indices[ti];
			for &w in &tri {
				if w != u && !neighbors_u.contains(&w) {
					neighbors_u.push(w);
				}
			}
		}
		for &ti in &vert_tris[vi] {
			if dead_tri[ti] {
				continue;
			}
			live_v += 1;
			let tri = sm.indices[ti];
			for &w in &tri {
				if w != v && !neighbors_v.contains(&w) {
					neighbors_v.push(w);
				}
			}
		}
		let shared_neighbors = neighbors_u.iter().filter(|w| neighbors_v.contains(w)).count();
		if shared_neighbors != 2 || live_u + live_v <= 6 {
			continue;
		}
		for &ti in vert_tris[ui].iter().chain(vert_tris[vi].iter()) {
			if dead_tri[ti] {
				continue;
			}
			let tri = sm.indices[ti];
			let has_u = tri.contains(&u);
			let has_v = tri.contains(&v);
			if has_u && has_v {
				shared_count += 1;
				continue;
			}
			let a = sm.positions[tri[0] as usize];
			let b = sm.positions[tri[1] as usize];
			let c = sm.positions[tri[2] as usize];
			let old_n = cross3(sub3(b, a), sub3(c, a));
			let old_len = len3(old_n);
			if old_len < 1e-12 {
				continue;
			}
			let na = if tri[0] == u || tri[0] == v { mid } else { a };
			let nb = if tri[1] == u || tri[1] == v { mid } else { b };
			let nc = if tri[2] == u || tri[2] == v { mid } else { c };
			let new_n = cross3(sub3(nb, na), sub3(nc, na));
			if dot3(old_n, new_n) <= 0.1 * old_len * old_len.max(1e-12) {
				flips = true;
				break;
			}
		}
		// Each shared triangle appears twice in the chained iterator (once in vert_tris[u], once in vert_tris[v]).
		if flips || shared_count != 4 {
			continue;
		}

		// Perform collapse: move u to midpoint, remap v -> u, mark affected triangles
		sm.positions[ui] = mid;
		if sm.normals.len() == n {
			sm.normals[ui] = norm3(add3(sm.normals[ui], sm.normals[vi]));
		}
		if sm.uvs.len() == n {
			sm.uvs[ui] = [
				0.5 * (sm.uvs[ui][0] + sm.uvs[vi][0]),
				0.5 * (sm.uvs[ui][1] + sm.uvs[vi][1]),
			];
		}
		if sm.colors.len() == n {
			sm.colors[ui] = [
				0.5 * (sm.colors[ui][0] + sm.colors[vi][0]),
				0.5 * (sm.colors[ui][1] + sm.colors[vi][1]),
				0.5 * (sm.colors[ui][2] + sm.colors[vi][2]),
			];
		}
		remap[vi] = u;
		touched[ui] = true;
		touched[vi] = true;
		for &ti in &vert_tris[vi] {
			if dead_tri[ti] {
				continue;
			}
			let tri = &mut sm.indices[ti];
			if tri.contains(&u) {
				dead_tri[ti] = true;
			} else {
				for idx in tri.iter_mut() {
					if *idx == v {
						*idx = u;
					}
				}
			}
		}
		for &ti in &vert_tris[ui] {
			let tri = sm.indices[ti];
			if tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] {
				dead_tri[ti] = true;
			}
		}
	}

	sm.indices = sm
		.indices
		.iter()
		.enumerate()
		.filter(|(ti, tri)| !dead_tri[*ti] && tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0])
		.map(|(_, tri)| [remap[tri[0] as usize], remap[tri[1] as usize], remap[tri[2] as usize]])
		.filter(|tri| tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0])
		.collect();
}

fn flip_edges_for_valence(sm: &mut SubMesh, preserve_bounds: bool) {
	let n = sm.positions.len();
	let edges = build_sorted_edges(&sm.indices);
	let boundary = if preserve_bounds {
		build_boundary_mask(n, &edges)
	} else {
		vec![false; n]
	};

	let mut valence = vec![0i32; n];
	let mut existing_edges: FxHashSet<u64> = FxHashSet::default();
	for_each_edge_group(&edges, |u, v, _| {
		valence[u as usize] += 1;
		valence[v as usize] += 1;
		existing_edges.insert(edge_key_u64(u, v));
	});

	let mut touched_tri = vec![false; sm.indices.len()];

	for_each_edge_group(&edges, |u, v, group| {
		if group.len() != 2 {
			return;
		}
		let (t0, opp0) = (group[0].tri as usize, group[0].opp);
		let (t1, opp1) = (group[1].tri as usize, group[1].opp);
		if touched_tri[t0] || touched_tri[t1] || opp0 == opp1 {
			return;
		}
		if existing_edges.contains(&edge_key_u64(opp0, opp1)) {
			return;
		}

		let target = |idx: u32| if boundary[idx as usize] { 4 } else { 6 };
		let dev_before = (valence[u as usize] - target(u)).pow(2)
			+ (valence[v as usize] - target(v)).pow(2)
			+ (valence[opp0 as usize] - target(opp0)).pow(2)
			+ (valence[opp1 as usize] - target(opp1)).pow(2);
		let dev_after = (valence[u as usize] - 1 - target(u)).pow(2)
			+ (valence[v as usize] - 1 - target(v)).pow(2)
			+ (valence[opp0 as usize] + 1 - target(opp0)).pow(2)
			+ (valence[opp1 as usize] + 1 - target(opp1)).pow(2);

		if dev_after >= dev_before {
			return;
		}

		// Preserve triangle winding orientation
		let tri0 = sm.indices[t0];
		let (a, b) = if (tri0[0] == u && tri0[1] == v)
			|| (tri0[1] == u && tri0[2] == v)
			|| (tri0[2] == u && tri0[0] == v)
		{
			(u, v)
		} else {
			(v, u)
		};

		let pa = sm.positions[a as usize];
		let pb = sm.positions[b as usize];
		let pc = sm.positions[opp0 as usize];
		let pd = sm.positions[opp1 as usize];
		let n0_old = cross3(sub3(pb, pa), sub3(pc, pa));
		let n1_old = cross3(sub3(pa, pb), sub3(pd, pb));
		let n0_new = cross3(sub3(pd, pc), sub3(pb, pc));
		let n1_new = cross3(sub3(pc, pd), sub3(pa, pd));
		if dot3(n0_new, add3(n0_old, n1_old)) <= 0.0 || dot3(n1_new, add3(n0_old, n1_old)) <= 0.0 {
			return;
		}

		sm.indices[t0] = [a, pd_idx(opp1), opp0];
		sm.indices[t1] = [b, opp0, pd_idx(opp1)];
		existing_edges.remove(&edge_key_u64(u, v));
		existing_edges.insert(edge_key_u64(opp0, opp1));
		valence[u as usize] -= 1;
		valence[v as usize] -= 1;
		valence[opp0 as usize] += 1;
		valence[opp1 as usize] += 1;
		touched_tri[t0] = true;
		touched_tri[t1] = true;
	});
}

#[inline]
fn pd_idx(v: u32) -> u32 {
	v
}

fn tangential_smooth_and_project(
	sm: &mut SubMesh,
	query: Option<&SurfaceQuery>,
	preserve_bounds: bool,
) {
	let n = sm.positions.len();
	if n == 0 || sm.indices.is_empty() {
		return;
	}
	let normals = Surface::compute_smooth_normals(&sm.positions, &sm.indices);
	let boundary = if preserve_bounds {
		let edges = build_sorted_edges(&sm.indices);
		build_boundary_mask(n, &edges)
	} else {
		vec![false; n]
	};

	let mut neighbor_sum = vec![[0.0f32; 3]; n];
	let mut neighbor_count = vec![0u32; n];
	for tri in &sm.indices {
		for k in 0..3 {
			let a = tri[k] as usize;
			let b = tri[(k + 1) % 3] as usize;
			if a < n && b < n && a != b {
				neighbor_sum[a] = add3(neighbor_sum[a], sm.positions[b]);
				neighbor_count[a] += 1;
				neighbor_sum[b] = add3(neighbor_sum[b], sm.positions[a]);
				neighbor_count[b] += 1;
			}
		}
	}

	let strength = 0.5f32;
	let mut updated = sm.positions.clone();
	let positions = sm.positions.as_slice();
	{
		use rayon::prelude::*;
		updated
			.par_iter_mut()
			.enumerate()
			.for_each(|(i, dst)| {
				if boundary[i] || neighbor_count[i] == 0 {
					return;
				}
				let p = positions[i];
				let avg = scale3(neighbor_sum[i], 1.0 / neighbor_count[i] as f32);
				let delta = sub3(avg, p);
				let norm = normals[i];
				let tang = sub3(delta, scale3(norm, dot3(delta, norm)));
				let moved = add3(p, scale3(tang, strength));
				*dst = if let Some(q) = query {
					q.closest_point(moved).point
				} else {
					moved
				};
			});
	}
	sm.positions = updated;
}

fn compact_unused_vertices(sm: &mut SubMesh) {
	let n = sm.positions.len();
	let mut used = vec![false; n];
	for tri in &sm.indices {
		for &v in tri {
			if (v as usize) < n {
				used[v as usize] = true;
			}
		}
	}
	let mut remap = vec![0u32; n];
	let mut new_positions = Vec::with_capacity(n);
	let has_normals = sm.normals.len() == n;
	let has_uvs = sm.uvs.len() == n;
	let has_colors = sm.colors.len() == n;
	let mut new_normals = if has_normals { Vec::with_capacity(n) } else { Vec::new() };
	let mut new_uvs = if has_uvs { Vec::with_capacity(n) } else { Vec::new() };
	let mut new_colors = if has_colors { Vec::with_capacity(n) } else { Vec::new() };

	for i in 0..n {
		if used[i] {
			remap[i] = new_positions.len() as u32;
			new_positions.push(sm.positions[i]);
			if has_normals {
				new_normals.push(sm.normals[i]);
			}
			if has_uvs {
				new_uvs.push(sm.uvs[i]);
			}
			if has_colors {
				new_colors.push(sm.colors[i]);
			}
		}
	}

	sm.positions = new_positions;
	if has_normals {
		sm.normals = new_normals;
	}
	if has_uvs {
		sm.uvs = new_uvs;
	}
	if has_colors {
		sm.colors = new_colors;
	}
	for tri in &mut sm.indices {
		tri[0] = remap[tri[0] as usize];
		tri[1] = remap[tri[1] as usize];
		tri[2] = remap[tri[2] as usize];
	}
}

/// Splits any non-manifold edge (> 2 incident triangles) by cloning its endpoints for the
/// excess triangles and nudging them slightly along the excess fan's average normal so the
/// separated sheets remain manifold even after position-based vertex welding.
pub(crate) fn resolve_non_manifold_edges(sm: &mut SubMesh) {
	let eps = 1.5e-4f32;
	for _pass in 0..4 {
		let edges = build_sorted_edges(&sm.indices);
		let mut bad_edges: Vec<(u32, u32, Vec<usize>)> = Vec::new();
		for_each_edge_group(&edges, |u, v, group| {
			if group.len() > 2 {
				bad_edges.push((u, v, group.iter().map(|e| e.tri as usize).collect()));
			}
		});
		if bad_edges.is_empty() {
			break;
		}
		let has_normals = sm.normals.len() == sm.positions.len();
		let has_uvs = sm.uvs.len() == sm.positions.len();
		let has_colors = sm.colors.len() == sm.positions.len();

		for (u, v, tris) in bad_edges {
			// Re-verify the edge still has > 2 incident triangles containing both u and v
			let live_tris: Vec<usize> = tris
				.into_iter()
				.filter(|&ti| {
					let t = sm.indices[ti];
					t.contains(&u) && t.contains(&v)
				})
				.collect();
			if live_tris.len() <= 2 {
				continue;
			}
			let excess = &live_tris[2..];
			let mut avg_n = [0.0f32; 3];
			for &ti in excess {
				let t = sm.indices[ti];
				let a = sm.positions[t[0] as usize];
				let b = sm.positions[t[1] as usize];
				let c = sm.positions[t[2] as usize];
				avg_n = add3(avg_n, norm3(cross3(sub3(b, a), sub3(c, a))));
			}
			let nudge = scale3(norm3(avg_n), eps);

			let clone_vertex = |sm: &mut SubMesh, idx: u32| -> u32 {
				let new_idx = sm.positions.len() as u32;
				let p = add3(sm.positions[idx as usize], nudge);
				sm.positions.push(p);
				if has_normals {
					sm.normals.push(sm.normals[idx as usize]);
				}
				if has_uvs {
					sm.uvs.push(sm.uvs[idx as usize]);
				}
				if has_colors {
					sm.colors.push(sm.colors[idx as usize]);
				}
				new_idx
			};

			let new_u = clone_vertex(sm, u);
			let new_v = clone_vertex(sm, v);
			for &ti in excess {
				let t = &mut sm.indices[ti];
				for vert in t.iter_mut() {
					if *vert == u {
						*vert = new_u;
					} else if *vert == v {
						*vert = new_v;
					}
				}
			}
		}
	}
}

/// Applies Botsch-Kobbelt isotropic (or curvature-adaptive when `adaptivity > 0.0`)
/// remeshing to every submesh of `surface`, re-projecting smoothed vertices back onto
/// the original surface via BVH closest-point queries.
pub fn remesh_isotropic_surface(
	surface: &Surface,
	target_edge: f32,
	iterations: usize,
	adaptivity: f32,
	preserve_bounds: bool,
) -> Surface {
	let target_edge = target_edge.max(0.0005);
	let adaptivity = adaptivity.clamp(0.0, 4.0);
	let mut out = surface.clone();
	if iterations == 0 {
		return out;
	}

	for sm in &mut out.submeshes {
		if sm.positions.is_empty() || sm.indices.is_empty() {
			continue;
		}
		let ref_surface = Surface {
			submeshes: vec![sm.clone()],
			placements: Vec::new(),
			joints: Vec::new(),
			skins: Vec::new(),
		};
		let query = SurfaceQuery::from_surface(&ref_surface);
		resolve_non_manifold_edges(sm);

		for _ in 0..iterations {
			let mut target_edges = compute_local_target_edges(
				&sm.positions,
				&sm.indices,
				target_edge,
				adaptivity,
			);
			split_long_edges(sm, &mut target_edges, preserve_bounds);
			collapse_short_edges(sm, &target_edges, preserve_bounds);
			compact_unused_vertices(sm);
			flip_edges_for_valence(sm, preserve_bounds);
			tangential_smooth_and_project(sm, query.as_ref(), preserve_bounds);
		}
		resolve_non_manifold_edges(sm);
		sm.normals = Surface::compute_smooth_normals(&sm.positions, &sm.indices);
	}

	out
}

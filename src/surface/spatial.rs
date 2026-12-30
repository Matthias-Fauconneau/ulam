use super::*;

/// Displacement diagnostics returned by [`Surface::ensure_clearance_against`].
#[derive(Debug, Clone, Default)]
pub struct EnsureClearanceStats {
	pub total_vertices: usize,
	pub moved_vertices: usize,
	pub max_push: f32,
	pub p95_push: f32,
	pub clamped_vertices: usize,
	pub worst_target_part: String,
	pub worst_vertex_index: usize,
}

impl Surface {
	#[cfg(not(feature = "full"))]
	pub fn simplify(
		&self,
		_target_ratio: f32,
		_target_tris: usize,
		_max_error: f32,
		_lock_border: bool,
	) -> std::result::Result<Self, String> {
		Err("`simplify` is not available in `scene`-only builds".to_string())
	}

	/// Simplifies each submesh using `meshoptimizer-rs`, preserving all vertex attributes
	/// (`normals`, `tangents`, `colors`, `uvs`, `biome_weights`, `joints`, `weights`) by
	/// compacting only the surviving referenced vertices.
	#[cfg(feature = "full")]
	pub fn simplify(
		&self,
		target_ratio: f32,
		target_tris: usize,
		max_error: f32,
		lock_border: bool,
	) -> std::result::Result<Self, String> {
		use meshoptimizer_rs::{
			Positions, SimplifyOptions, SimplifySettings, Workspace, simplify as meshopt_simplify,
		};
		let mut workspace = Workspace::default();
		let mut out_submeshes = Vec::with_capacity(self.submeshes.len());
		let options = if lock_border {
			SimplifyOptions::LOCK_BORDER
		} else {
			SimplifyOptions::EMPTY
		};
		let ratio = target_ratio.clamp(0.0, 1.0);
		let error_limit = max_error.max(0.0);

		for sm in &self.submeshes {
			if sm.indices.is_empty() || sm.positions.is_empty() {
				out_submeshes.push(sm.clone());
				continue;
			}
			let flat_indices: Vec<u32> = sm.indices.iter().flat_map(|tri| *tri).collect();
			let target_index_count = if target_tris > 0 {
				(target_tris.saturating_mul(3)).min(flat_indices.len())
			} else {
				let desired_tris = ((sm.indices.len() as f32) * ratio).round() as usize;
				(desired_tris.max(1).saturating_mul(3)).min(flat_indices.len())
			};
			if target_index_count >= flat_indices.len() {
				out_submeshes.push(sm.clone());
				continue;
			}
			let settings = SimplifySettings {
				target_index_count,
				target_error: error_limit,
				options,
			};
			let simplified = meshopt_simplify(
				&flat_indices,
				Positions::from_packed(&sm.positions),
				settings,
				&mut workspace,
			)
			.map_err(|err| format!("meshoptimizer-rs simplify failed: {err:?}"))?;

			let mut remap = vec![u32::MAX; sm.positions.len()];
			let mut new_positions = Vec::new();
			let has_normals = sm.normals.len() == sm.positions.len();
			let has_tangents = sm.tangents.len() == sm.positions.len();
			let has_colors = sm.colors.len() == sm.positions.len();
			let has_uvs = sm.uvs.len() == sm.positions.len();
			let has_biome = sm.biome_weights.len() == sm.positions.len();
			let has_joints = sm.joints.len() == sm.positions.len();
			let has_weights = sm.weights.len() == sm.positions.len();
			let mut new_normals = Vec::new();
			let mut new_tangents = Vec::new();
			let mut new_colors = Vec::new();
			let mut new_uvs = Vec::new();
			let mut new_biome = Vec::new();
			let mut new_joints = Vec::new();
			let mut new_weights = Vec::new();
			let mut new_indices = Vec::with_capacity(simplified.indices.len() / 3);

			for tri in simplified.indices.chunks_exact(3) {
				let mut out_tri = [0u32; 3];
				for k in 0..3 {
					let old_idx = tri[k] as usize;
					if remap[old_idx] == u32::MAX {
						let new_idx = new_positions.len() as u32;
						remap[old_idx] = new_idx;
						new_positions.push(sm.positions[old_idx]);
						if has_normals {
							new_normals.push(sm.normals[old_idx]);
						}
						if has_tangents {
							new_tangents.push(sm.tangents[old_idx]);
						}
						if has_colors {
							new_colors.push(sm.colors[old_idx]);
						}
						if has_uvs {
							new_uvs.push(sm.uvs[old_idx]);
						}
						if has_biome {
							new_biome.push(sm.biome_weights[old_idx]);
						}
						if has_joints {
							new_joints.push(sm.joints[old_idx]);
						}
						if has_weights {
							new_weights.push(sm.weights[old_idx]);
						}
					}
					out_tri[k] = remap[old_idx];
				}
				new_indices.push(out_tri);
			}

			out_submeshes.push(SubMesh {
				positions: new_positions,
				normals: new_normals,
				tangents: new_tangents,
				colors: new_colors,
				uvs: new_uvs,
				biome_weights: new_biome,
				joints: new_joints,
				weights: new_weights,
				skin_index: sm.skin_index,
				indices: new_indices,
				material: sm.material.clone(),
				texture: sm.texture.clone(),
				sdf_info: None,
				instance_transforms: sm.instance_transforms.clone(),
				instance_colors: sm.instance_colors.clone(),
				instance_normals: sm.instance_normals.clone(),
				instance_joints: sm.instance_joints.clone(),
				instance_weights: sm.instance_weights.clone(),
				zones: sm.zones.clone(),
			});
		}

		Ok(Self {
			submeshes: out_submeshes,
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		})
	}

	/// Blends vertices of `self` within `radius` of `base` by flaring a smooth fillet
	/// along `base`'s tangent plane and blending vertex colors toward `base`.
	pub fn blend_seam(&self, base: &Surface, radius: f32, flare: f32) -> Self {
		if radius <= 0.0 {
			return self.clone();
		}
		let (bmin, bmax) = base.bounds();
		if bmin[0] > bmax[0] {
			return self.clone();
		}

		let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
		let add = |a: [f32; 3], b: [f32; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
		let mul = |a: [f32; 3], s: f32| [a[0] * s, a[1] * s, a[2] * s];
		let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
		let cross = |a: [f32; 3], b: [f32; 3]| {
			[
				a[1] * b[2] - a[2] * b[1],
				a[2] * b[0] - a[0] * b[2],
				a[0] * b[1] - a[1] * b[0],
			]
		};

		let r_sq = radius * radius;
		let new_submeshes = self
			.submeshes
			.iter()
			.map(|sm| {
				let mut out = sm.clone();
				let mut v_normals = vec![[0.0f32; 3]; sm.positions.len()];
				for tri in &sm.indices {
					let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
					if i0 >= sm.positions.len() || i1 >= sm.positions.len() || i2 >= sm.positions.len() {
						continue;
					}
					let fn_dir = cross(
						sub(sm.positions[i1], sm.positions[i0]),
						sub(sm.positions[i2], sm.positions[i0]),
					);
					for idx in [i0, i1, i2] {
						v_normals[idx] = add(v_normals[idx], fn_dir);
					}
				}
				for n in &mut v_normals {
					let len = dot(*n, *n).sqrt();
					if len > 1e-8 {
						*n = mul(*n, 1.0 / len);
					}
				}

				for (vi, p) in sm.positions.iter().copied().enumerate() {
					if p[0] < bmin[0] - radius
						|| p[0] > bmax[0] + radius
						|| p[1] < bmin[1] - radius
						|| p[1] > bmax[1] + radius
						|| p[2] < bmin[2] - radius
						|| p[2] > bmax[2] + radius
					{
						continue;
					}

					let mut best_dist_sq = r_sq;
					let mut best_pt = p;
					let mut best_normal = [0.0, 1.0, 0.0];
					let mut best_col: Option<[f32; 3]> = None;

					for bsm in &base.submeshes {
						let has_cols = bsm.colors.len() == bsm.positions.len();
						for tri in &bsm.indices {
							let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
							if i0 >= bsm.positions.len() || i1 >= bsm.positions.len() || i2 >= bsm.positions.len() {
								continue;
							}
							let (a, b, c) = (bsm.positions[i0], bsm.positions[i1], bsm.positions[i2]);
							// Quick triangle AABB reject
							let tmin_x = a[0].min(b[0]).min(c[0]) - radius;
							let tmax_x = a[0].max(b[0]).max(c[0]) + radius;
							if p[0] < tmin_x || p[0] > tmax_x {
								continue;
							}
							let tmin_y = a[1].min(b[1]).min(c[1]) - radius;
							let tmax_y = a[1].max(b[1]).max(c[1]) + radius;
							if p[1] < tmin_y || p[1] > tmax_y {
								continue;
							}
							let tmin_z = a[2].min(b[2]).min(c[2]) - radius;
							let tmax_z = a[2].max(b[2]).max(c[2]) + radius;
							if p[2] < tmin_z || p[2] > tmax_z {
								continue;
							}

							// Closest point on triangle (barycentric via snap_to logic)
							let ab = sub(b, a);
							let ac = sub(c, a);
							let ap = sub(p, a);
							let d1 = dot(ab, ap);
							let d2 = dot(ac, ap);
							let (q, b0, b1, b2) = if d1 <= 0.0 && d2 <= 0.0 {
								(a, 1.0, 0.0, 0.0)
							} else {
								let bp = sub(p, b);
								let d3 = dot(ab, bp);
								let d4 = dot(ac, bp);
								if d3 >= 0.0 && d4 <= d3 {
									(b, 0.0, 1.0, 0.0)
								} else {
									let vc = d1 * d4 - d3 * d2;
									if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
										let v = d1 / (d1 - d3);
										(add(a, mul(ab, v)), 1.0 - v, v, 0.0)
									} else {
										let cp = sub(p, c);
										let d5 = dot(ab, cp);
										let d6 = dot(ac, cp);
										if d6 >= 0.0 && d5 <= d6 {
											(c, 0.0, 0.0, 1.0)
										} else {
											let vb = d5 * d2 - d1 * d6;
											if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
												let w = d2 / (d2 - d6);
												(add(a, mul(ac, w)), 1.0 - w, 0.0, w)
											} else {
												let va = d3 * d6 - d5 * d4;
												if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
													let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
													(add(b, mul(sub(c, b), w)), 0.0, 1.0 - w, w)
												} else {
													let denom = 1.0 / (va + vb + vc);
													let v = vb * denom;
													let w = vc * denom;
													(add(a, add(mul(ab, v), mul(ac, w))), 1.0 - v - w, v, w)
												}
											}
										}
									}
								}
							};

							let delta = sub(q, p);
							let dist_sq = dot(delta, delta);
							if dist_sq < best_dist_sq {
								best_dist_sq = dist_sq;
								best_pt = q;
								let n = cross(ab, ac);
								let len = dot(n, n).sqrt();
								if len > 1e-8 {
									best_normal = mul(n, 1.0 / len);
								}
								if has_cols {
									let ca = bsm.colors[i0];
									let cb = bsm.colors[i1];
									let cc = bsm.colors[i2];
									best_col = Some([
										ca[0] * b0 + cb[0] * b1 + cc[0] * b2,
										ca[1] * b0 + cb[1] * b1 + cc[1] * b2,
										ca[2] * b0 + cb[2] * b1 + cc[2] * b2,
									]);
								}
							}
						}
					}

					if best_dist_sq < r_sq {
						let d = best_dist_sq.sqrt();
						let t = (d / radius).clamp(0.0, 1.0);
						let w = 1.0 - (t * t * (3.0 - 2.0 * t));

						if vi < out.colors.len()
							&& let Some(bc) = best_col
						{
							let cw = w * 0.85;
							let oc = out.colors[vi];
							out.colors[vi] = [
								oc[0] + (bc[0] - oc[0]) * cw,
								oc[1] + (bc[1] - oc[1]) * cw,
								oc[2] + (bc[2] - oc[2]) * cw,
							];
						}

						if flare != 0.0 && dot(sub(p, best_pt), best_normal) > -radius * 0.25 {
							let vn = v_normals[vi];
							let tang = sub(vn, mul(best_normal, dot(vn, best_normal)));
							let tlen = dot(tang, tang).sqrt();
							if tlen > 1e-6 {
								let tang_dir = mul(tang, 1.0 / tlen);
								out.positions[vi] = add(p, mul(tang_dir, w * w * flare));
							}
						}
					}
				}
				out
			})
			.collect();

		Self { submeshes: new_submeshes, joints: self.joints.clone(), skins: self.skins.clone(), placements: self.placements.clone() }
	}

	/// Computes area-weighted smooth vertex normals for a triangle mesh.
	pub fn compute_smooth_normals(positions: &[[f32; 3]], indices: &[[u32; 3]]) -> Vec<[f32; 3]> {
		let mut normals = vec![[0.0f32; 3]; positions.len()];
		for tri in indices {
			let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
			if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
				continue;
			}
			let a = positions[i0];
			let b = positions[i1];
			let c = positions[i2];
			let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
			let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
			let fn_dir = [
				ab[1] * ac[2] - ab[2] * ac[1],
				ab[2] * ac[0] - ab[0] * ac[2],
				ab[0] * ac[1] - ab[1] * ac[0],
			];
			for idx in [i0, i1, i2] {
				normals[idx][0] += fn_dir[0];
				normals[idx][1] += fn_dir[1];
				normals[idx][2] += fn_dir[2];
			}
		}
		for n in &mut normals {
			let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
			if len > 1e-8 {
				n[0] /= len;
				n[1] /= len;
				n[2] /= len;
			} else {
				*n = [0.0, 1.0, 0.0];
			}
		}
		normals
	}

	/// Result of a directional ray-surface intersection query.
	pub fn raycast(&self, origin: [f32; 3], dir: [f32; 3], max_dist: f32) -> Option<RaycastHit> {
		self.raycast_filtered(origin, dir, max_dist, None)
	}

	/// Casts a directional ray against triangles of `self`, optionally restricted to a named
	/// material/part (`part_filter`). Returns the closest hit within `max_dist`.
	/// Uses a thread-local BVH cache keyed by `Weak<Surface>` so repeated raycasts against
	/// the same `Rc<Surface>` avoid linear triangle scans.
	pub fn raycast_rc_filtered(
		surface: &Rc<Self>,
		origin: [f32; 3],
		dir: [f32; 3],
		max_dist: f32,
		part_filter: Option<&str>,
	) -> Option<RaycastHit> {
		use std::cell::RefCell;
		use std::rc::Weak;

		struct RayBvhNode {
			min: [f32; 3],
			max: [f32; 3],
			left: usize,
			right: usize,
			tri_start: usize,
			tri_end: usize,
		}

		struct RayTriRef {
			submesh_idx: usize,
			tri_idx: usize,
			min: [f32; 3],
			max: [f32; 3],
		}

		struct RayBvh {
			tris: Vec<RayTriRef>,
			nodes: Vec<RayBvhNode>,
		}

		impl RayBvh {
			fn build(surface: &Surface) -> Option<Self> {
				let mut tris = Vec::new();
				for (submesh_idx, mesh) in surface.submeshes.iter().enumerate() {
					let pos_len = mesh.positions.len();
					for (tri_idx, tri) in mesh.indices.iter().enumerate() {
						let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
						if i0 >= pos_len || i1 >= pos_len || i2 >= pos_len {
							continue;
						}
						let v0 = mesh.positions[i0];
						let v1 = mesh.positions[i1];
						let v2 = mesh.positions[i2];
						let min = [
							v0[0].min(v1[0]).min(v2[0]),
							v0[1].min(v1[1]).min(v2[1]),
							v0[2].min(v1[2]).min(v2[2]),
						];
						let max = [
							v0[0].max(v1[0]).max(v2[0]),
							v0[1].max(v1[1]).max(v2[1]),
							v0[2].max(v1[2]).max(v2[2]),
						];
						tris.push(RayTriRef { submesh_idx, tri_idx, min, max });
					}
				}
				if tris.is_empty() {
					return None;
				}
				let mut nodes = Vec::with_capacity(tris.len().max(1));
				let count = tris.len();
				Self::build_node(&mut tris, &mut nodes, 0, count);
				Some(Self { tris, nodes })
			}

			fn build_node(tris: &mut [RayTriRef], nodes: &mut Vec<RayBvhNode>, start: usize, end: usize) -> usize {
				let mut mn = [f32::INFINITY; 3];
				let mut mx = [f32::NEG_INFINITY; 3];
				for t in &tris[start..end] {
					for a in 0..3 {
						mn[a] = mn[a].min(t.min[a]);
						mx[a] = mx[a].max(t.max[a]);
					}
				}
				let node_idx = nodes.len();
				nodes.push(RayBvhNode {
					min: mn,
					max: mx,
					left: usize::MAX,
					right: usize::MAX,
					tri_start: start,
					tri_end: end,
				});
				if end - start <= 8 {
					return node_idx;
				}
				let ext = [mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]];
				let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
					0
				} else if ext[1] >= ext[2] {
					1
				} else {
					2
				};
				let mid = (start + end) / 2;
				tris[start..end].select_nth_unstable_by(mid - start, |a, b| {
					let ca = a.min[axis] + a.max[axis];
					let cb = b.min[axis] + b.max[axis];
					ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
				});
				let left = Self::build_node(tris, nodes, start, mid);
				let right = Self::build_node(tris, nodes, mid, end);
				nodes[node_idx].left = left;
				nodes[node_idx].right = right;
				node_idx
			}

			#[inline]
			fn hit_aabb(min: [f32; 3], max: [f32; 3], origin: [f32; 3], inv_d: [f32; 3], max_t: f32) -> bool {
				let mut tmin = 0.0f32;
				let mut tmax = max_t;
				for a in 0..3 {
					let t0 = (min[a] - origin[a]) * inv_d[a];
					let t1 = (max[a] - origin[a]) * inv_d[a];
					let (lo, hi) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
					tmin = tmin.max(lo);
					tmax = tmax.min(hi);
					if tmax < tmin {
						return false;
					}
				}
				true
			}

			fn query(
				&self,
				surface: &Surface,
				origin: [f32; 3],
				d: [f32; 3],
				max_dist: f32,
				part_filter: Option<&str>,
			) -> Option<RaycastHit> {
				let inv_d = [
					if d[0].abs() > 1e-12 { 1.0 / d[0] } else { f32::INFINITY * d[0].signum() },
					if d[1].abs() > 1e-12 { 1.0 / d[1] } else { f32::INFINITY * d[1].signum() },
					if d[2].abs() > 1e-12 { 1.0 / d[2] } else { f32::INFINITY * d[2].signum() },
				];
				let mut best_t = max_dist.max(0.0);
				let mut best_hit: Option<(usize, usize, f32, f32, f32)> = None;
				let cross = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
					[
						a[1] * b[2] - a[2] * b[1],
						a[2] * b[0] - a[0] * b[2],
						a[0] * b[1] - a[1] * b[0],
					]
				};
				let dot = |a: [f32; 3], b: [f32; 3]| -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] };
				let sub = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] };
				let norm = |a: [f32; 3]| -> [f32; 3] {
					let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
					if l > 1e-8 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 1.0, 0.0] }
				};
				let filter = part_filter.filter(|f| !f.is_empty());

				let mut stack = [0usize; 64];
				let mut sp = 1usize;
				stack[0] = 0;
				while sp > 0 {
					sp -= 1;
					let node = &self.nodes[stack[sp]];
					if !Self::hit_aabb(node.min, node.max, origin, inv_d, best_t) {
						continue;
					}
					if node.left == usize::MAX {
						for tr in &self.tris[node.tri_start..node.tri_end] {
							let mesh = &surface.submeshes[tr.submesh_idx];
							if let Some(f_name) = filter {
								let part_name = mesh.material.name.as_deref().unwrap_or("");
								if part_name != f_name {
									continue;
								}
							}
							let tri = mesh.indices[tr.tri_idx];
							let v0 = mesh.positions[tri[0] as usize];
							let v1 = mesh.positions[tri[1] as usize];
							let v2 = mesh.positions[tri[2] as usize];
							let e1 = sub(v1, v0);
							let e2 = sub(v2, v0);
							let h = cross(d, e2);
							let a = dot(e1, h);
							if a.abs() < 1e-8 {
								continue;
							}
							let f = 1.0 / a;
							let s = sub(origin, v0);
							let u = f * dot(s, h);
							if !(0.0..=1.0).contains(&u) {
								continue;
							}
							let q = cross(s, e1);
							let v = f * dot(d, q);
							if v < 0.0 || u + v > 1.0 {
								continue;
							}
							let t = f * dot(e2, q);
							if t > 1e-6 && t < best_t {
								best_t = t;
								best_hit = Some((tr.submesh_idx, tr.tri_idx, t, u, v));
							}
						}
					} else if sp + 2 <= stack.len() {
						stack[sp] = node.left;
						stack[sp + 1] = node.right;
						sp += 2;
					}
				}

				let (submesh_idx, tri_idx, t, u, v) = best_hit?;
				let mesh = &surface.submeshes[submesh_idx];
				let tri = mesh.indices[tri_idx];
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				let w = 1.0 - u - v;
				let position = [
					origin[0] + d[0] * t,
					origin[1] + d[1] * t,
					origin[2] + d[2] * t,
				];
				let normal = if mesh.normals.len() == mesh.positions.len() {
					let n0 = mesh.normals[i0];
					let n1 = mesh.normals[i1];
					let n2 = mesh.normals[i2];
					norm([
						n0[0] * w + n1[0] * u + n2[0] * v,
						n0[1] * w + n1[1] * u + n2[1] * v,
						n0[2] * w + n1[2] * u + n2[2] * v,
					])
				} else {
					let v0 = mesh.positions[i0];
					let v1 = mesh.positions[i1];
					let v2 = mesh.positions[i2];
					norm(cross(sub(v1, v0), sub(v2, v0)))
				};
				let uv = if mesh.uvs.len() == mesh.positions.len() {
					let t0 = mesh.uvs[i0];
					let t1 = mesh.uvs[i1];
					let t2 = mesh.uvs[i2];
					[t0[0] * w + t1[0] * u + t2[0] * v, t0[1] * w + t1[1] * u + t2[1] * v]
				} else {
					[0.0, 0.0]
				};
				let part = mesh.material.name.as_deref().unwrap_or("").to_string();
				Some(RaycastHit { position, normal, uv, distance: t, part })
			}
		}

		let dir_len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
		if dir_len <= 1e-8 || !dir_len.is_finite() {
			return None;
		}
		let d = [dir[0] / dir_len, dir[1] / dir_len, dir[2] / dir_len];

		thread_local! {
			static CACHE: RefCell<Vec<(Weak<Surface>, RayBvh)>> = RefCell::new(Vec::new());
		}
		let weak_key = Rc::downgrade(surface);
		CACHE.with(|cache| {
			let mut cache = cache.borrow_mut();
			cache.retain(|(w, _)| w.strong_count() > 0);
			if let Some(pos) = cache.iter().position(|(w, _)| Weak::ptr_eq(w, &weak_key)) {
				return cache[pos].1.query(surface, origin, d, max_dist, part_filter);
			}
			let bvh = RayBvh::build(surface)?;
			let hit = bvh.query(surface, origin, d, max_dist, part_filter);
			if cache.len() >= 8 {
				cache.remove(0);
			}
			cache.push((weak_key, bvh));
			hit
		})
	}

	/// Casts a directional ray against triangles of `self`, optionally restricted to a named
	/// material/part (`part_filter`). Returns the closest hit within `max_dist`.
	pub fn raycast_filtered(
		&self,
		origin: [f32; 3],
		dir: [f32; 3],
		max_dist: f32,
		part_filter: Option<&str>,
	) -> Option<RaycastHit> {
		let dir_len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
		if dir_len <= 1e-8 || !dir_len.is_finite() {
			return None;
		}
		let d = [dir[0] / dir_len, dir[1] / dir_len, dir[2] / dir_len];
		let mut best_t = max_dist.max(0.0);
		let mut best: Option<RaycastHit> = None;

		let cross = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
			[
				a[1] * b[2] - a[2] * b[1],
				a[2] * b[0] - a[0] * b[2],
				a[0] * b[1] - a[1] * b[0],
			]
		};
		let dot = |a: [f32; 3], b: [f32; 3]| -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] };
		let sub = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] };
		let norm = |a: [f32; 3]| -> [f32; 3] {
			let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
			if l > 1e-8 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 1.0, 0.0] }
		};

		for mesh in &self.submeshes {
			let part_name = mesh.material.name.as_deref().unwrap_or("");
			if let Some(filter) = part_filter && !filter.is_empty() && part_name != filter {
				continue;
			}
			let has_normals = mesh.normals.len() == mesh.positions.len();
			let has_uvs = mesh.uvs.len() == mesh.positions.len();
			for tri in &mesh.indices {
				let i0 = tri[0] as usize;
				let i1 = tri[1] as usize;
				let i2 = tri[2] as usize;
				let v0 = mesh.positions[i0];
				let v1 = mesh.positions[i1];
				let v2 = mesh.positions[i2];
				let e1 = sub(v1, v0);
				let e2 = sub(v2, v0);
				let h = cross(d, e2);
				let a = dot(e1, h);
				if a.abs() < 1e-8 {
					continue;
				}
				let f = 1.0 / a;
				let s = sub(origin, v0);
				let u = f * dot(s, h);
				if !(0.0..=1.0).contains(&u) {
					continue;
				}
				let q = cross(s, e1);
				let v = f * dot(d, q);
				if v < 0.0 || u + v > 1.0 {
					continue;
				}
				let t = f * dot(e2, q);
				if t > 1e-6 && t < best_t {
					best_t = t;
					let w = 1.0 - u - v;
					let position = [
						origin[0] + d[0] * t,
						origin[1] + d[1] * t,
						origin[2] + d[2] * t,
					];
					let normal = if has_normals {
						let n0 = mesh.normals[i0];
						let n1 = mesh.normals[i1];
						let n2 = mesh.normals[i2];
						norm([
							n0[0] * w + n1[0] * u + n2[0] * v,
							n0[1] * w + n1[1] * u + n2[1] * v,
							n0[2] * w + n1[2] * u + n2[2] * v,
						])
					} else {
						norm(cross(e1, e2))
					};
					let uv = if has_uvs {
						let t0 = mesh.uvs[i0];
						let t1 = mesh.uvs[i1];
						let t2 = mesh.uvs[i2];
						[t0[0] * w + t1[0] * u + t2[0] * v, t0[1] * w + t1[1] * u + t2[1] * v]
					} else {
						[0.0, 0.0]
					};
					best = Some(RaycastHit {
						position,
						normal,
						uv,
						distance: t,
						part: part_name.to_string(),
					});
				}
			}
		}
		best
	}

	/// Casts a directional ray against triangles of `self` and returns all hits within `max_dist`,
	/// sorted by increasing distance. Optionally filters by material/part name.
	pub fn raycast_all(
		&self,
		origin: [f32; 3],
		dir: [f32; 3],
		max_dist: f32,
		part_filter: Option<&str>,
	) -> Vec<RaycastHit> {
		let dir_len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
		if dir_len <= 1e-8 || !dir_len.is_finite() {
			return Vec::new();
		}
		let d = [dir[0] / dir_len, dir[1] / dir_len, dir[2] / dir_len];
		let limit = max_dist.max(0.0);
		let mut hits = Vec::new();

		let cross = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
			[
				a[1] * b[2] - a[2] * b[1],
				a[2] * b[0] - a[0] * b[2],
				a[0] * b[1] - a[1] * b[0],
			]
		};
		let dot = |a: [f32; 3], b: [f32; 3]| -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] };
		let sub = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] };
		let norm = |a: [f32; 3]| -> [f32; 3] {
			let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
			if l > 1e-8 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 1.0, 0.0] }
		};

		for mesh in &self.submeshes {
			let part_name = mesh.material.name.as_deref().unwrap_or("");
			if let Some(filter) = part_filter && !filter.is_empty() && part_name != filter {
				continue;
			}
			let has_normals = mesh.normals.len() == mesh.positions.len();
			let has_uvs = mesh.uvs.len() == mesh.positions.len();
			for tri in &mesh.indices {
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				let (v0, v1, v2) = (mesh.positions[i0], mesh.positions[i1], mesh.positions[i2]);
				let e1 = sub(v1, v0);
				let e2 = sub(v2, v0);
				let h = cross(d, e2);
				let a = dot(e1, h);
				if a.abs() < 1e-8 {
					continue;
				}
				let f = 1.0 / a;
				let s = sub(origin, v0);
				let u = f * dot(s, h);
				if !(0.0..=1.0).contains(&u) {
					continue;
				}
				let q = cross(s, e1);
				let v = f * dot(d, q);
				if v < 0.0 || u + v > 1.0 {
					continue;
				}
				let t = f * dot(e2, q);
				if t > 1e-6 && t <= limit {
					let w = 1.0 - u - v;
					let position = [
						origin[0] + d[0] * t,
						origin[1] + d[1] * t,
						origin[2] + d[2] * t,
					];
					let normal = if has_normals {
						let (n0, n1, n2) = (mesh.normals[i0], mesh.normals[i1], mesh.normals[i2]);
						norm([
							n0[0] * w + n1[0] * u + n2[0] * v,
							n0[1] * w + n1[1] * u + n2[1] * v,
							n0[2] * w + n1[2] * u + n2[2] * v,
						])
					} else {
						norm(cross(e1, e2))
					};
					let uv = if has_uvs {
						let (t0, t1, t2) = (mesh.uvs[i0], mesh.uvs[i1], mesh.uvs[i2]);
						[t0[0] * w + t1[0] * u + t2[0] * v, t0[1] * w + t1[1] * u + t2[1] * v]
					} else {
						[0.0, 0.0]
					};
					hits.push(RaycastHit {
						position,
						normal,
						uv,
						distance: t,
						part: part_name.to_string(),
					});
				}
			}
		}
		hits.sort_by(|a, b| a.distance.total_cmp(&b.distance));
		hits
	}

	/// Finds the closest point on any triangle of `self` to `point` within `max_dist`,
	/// optionally restricted to a named material/part (`part_filter`).
	pub fn closest_point(
		&self,
		point: [f32; 3],
		max_dist: f32,
		part_filter: Option<&str>,
	) -> Option<RaycastHit> {
		let dot = |a: [f32; 3], b: [f32; 3]| -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] };
		let sub = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] };
		let cross = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
			[
				a[1] * b[2] - a[2] * b[1],
				a[2] * b[0] - a[0] * b[2],
				a[0] * b[1] - a[1] * b[0],
			]
		};
		let norm = |a: [f32; 3]| -> [f32; 3] {
			let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
			if l > 1e-8 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 1.0, 0.0] }
		};

		// Exact point-to-triangle barycentric coordinates (Ericson, Real-Time Collision Detection).
		let closest_bary = |p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]| -> [f32; 3] {
			let ab = sub(b, a);
			let ac = sub(c, a);
			let ap = sub(p, a);
			let d1 = dot(ab, ap);
			let d2 = dot(ac, ap);
			if d1 <= 0.0 && d2 <= 0.0 {
				return [1.0, 0.0, 0.0];
			}
			let bp = sub(p, b);
			let d3 = dot(ab, bp);
			let d4 = dot(ac, bp);
			if d3 >= 0.0 && d4 <= d3 {
				return [0.0, 1.0, 0.0];
			}
			let vc = d1 * d4 - d3 * d2;
			if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
				let v = d1 / (d1 - d3);
				return [1.0 - v, v, 0.0];
			}
			let cp = sub(p, c);
			let d5 = dot(ab, cp);
			let d6 = dot(ac, cp);
			if d6 >= 0.0 && d5 <= d6 {
				return [0.0, 0.0, 1.0];
			}
			let vb = d5 * d2 - d1 * d6;
			if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
				let w = d2 / (d2 - d6);
				return [1.0 - w, 0.0, w];
			}
			let va = d3 * d6 - d5 * d4;
			if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
				let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
				return [0.0, 1.0 - w, w];
			}
			let denom = 1.0 / (va + vb + vc);
			let v = vb * denom;
			let w = vc * denom;
			[1.0 - v - w, v, w]
		};

		let mut best_dist_sq = max_dist.max(0.0) * max_dist.max(0.0);
		let mut best: Option<RaycastHit> = None;

		for mesh in &self.submeshes {
			let part_name = mesh.material.name.as_deref().unwrap_or("");
			if let Some(filter) = part_filter && !filter.is_empty() && part_name != filter {
				continue;
			}
			let has_normals = mesh.normals.len() == mesh.positions.len();
			let has_uvs = mesh.uvs.len() == mesh.positions.len();
			for tri in &mesh.indices {
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				let (a, b, c) = (mesh.positions[i0], mesh.positions[i1], mesh.positions[i2]);
				let bary = closest_bary(point, a, b, c);
				let pos = [
					a[0] * bary[0] + b[0] * bary[1] + c[0] * bary[2],
					a[1] * bary[0] + b[1] * bary[1] + c[1] * bary[2],
					a[2] * bary[0] + b[2] * bary[1] + c[2] * bary[2],
				];
				let diff = sub(point, pos);
				let dist_sq = dot(diff, diff);
				if dist_sq < best_dist_sq {
					best_dist_sq = dist_sq;
					let normal = if has_normals {
						let (n0, n1, n2) = (mesh.normals[i0], mesh.normals[i1], mesh.normals[i2]);
						norm([
							n0[0] * bary[0] + n1[0] * bary[1] + n2[0] * bary[2],
							n0[1] * bary[0] + n1[1] * bary[1] + n2[1] * bary[2],
							n0[2] * bary[0] + n1[2] * bary[1] + n2[2] * bary[2],
						])
					} else {
						norm(cross(sub(b, a), sub(c, a)))
					};
					let uv = if has_uvs {
						let (t0, t1, t2) = (mesh.uvs[i0], mesh.uvs[i1], mesh.uvs[i2]);
						[
							t0[0] * bary[0] + t1[0] * bary[1] + t2[0] * bary[2],
							t0[1] * bary[0] + t1[1] * bary[1] + t2[1] * bary[2],
						]
					} else {
						[0.0, 0.0]
					};
					best = Some(RaycastHit {
						position: pos,
						normal,
						uv,
						distance: dist_sq.sqrt(),
						part: part_name.to_string(),
					});
				}
			}
		}
		best
	}

	/// Thickens open sheet submeshes along their vertex normals into closed solid shells
	/// with crisp-normal side walls and optional chamfered bevel rims along boundary edges.
	///
	/// - `thickness`: wall thickness (clamped to `>= 0.0`).
	/// - `bevel`: chamfer fraction of `thickness` along boundary edges (`0.0` = flat rim).

	/// Pushes any vertex of `self` that lies inside or closer than `clearance` along the
	/// closest triangle normal of `base` (within `max_dist`) outward to `hit_pos + normal * clearance`.
	/// Optionally restricts `base` triangles to a named material/part (`part_filter`).
	pub fn ensure_clearance(
		&self,
		base: &Surface,
		clearance: f32,
		max_dist: f32,
		part_filter: Option<&str>,
	) -> Self {
		self.ensure_clearance_against(&[base], clearance, max_dist, part_filter, false, None, false, false, None).0
	}

	/// Recomputes vertex normals per submesh, splitting vertices across edges whose
	/// dihedral angle exceeds `angle_deg` degrees (`0.0` produces fully flat-faceted shading).
	pub fn crease_normals(&self, angle_deg: f32) -> Self {
		let angle = angle_deg.clamp(0.0, 180.0);
		let cos_thresh = angle.to_radians().cos();
		let fully_flat = angle <= 1e-4;

		let submeshes = self
			.submeshes
			.iter()
			.map(|sm| {
				if sm.positions.is_empty() || sm.indices.is_empty() {
					return sm.clone();
				}
				let tri_count = sm.indices.len();
				let mut weighted_normals = Vec::with_capacity(tri_count);
				let mut unit_normals = Vec::with_capacity(tri_count);
				for tri in &sm.indices {
					let p0 = sm.positions[tri[0] as usize];
					let p1 = sm.positions[tri[1] as usize];
					let p2 = sm.positions[tri[2] as usize];
					let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
					let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
					let wn = [
						e1[1] * e2[2] - e1[2] * e2[1],
						e1[2] * e2[0] - e1[0] * e2[2],
						e1[0] * e2[1] - e1[1] * e2[0],
					];
					let len = (wn[0] * wn[0] + wn[1] * wn[1] + wn[2] * wn[2]).sqrt();
					let un = if len > 1e-10 {
						[wn[0] / len, wn[1] / len, wn[2] / len]
					} else {
						[0.0, 1.0, 0.0]
					};
					weighted_normals.push(wn);
					unit_normals.push(un);
				}

				let mut incident: Vec<Vec<usize>> = vec![Vec::new(); sm.positions.len()];
				if !fully_flat {
					for (ti, tri) in sm.indices.iter().enumerate() {
						for &vi in tri {
							incident[vi as usize].push(ti);
						}
					}
				}

				let has_colors = sm.colors.len() == sm.positions.len();
				let has_uvs = sm.uvs.len() == sm.positions.len();
				let has_biome = sm.biome_weights.len() == sm.positions.len();
				let has_joints = sm.joints.len() == sm.positions.len();
				let has_weights = sm.weights.len() == sm.positions.len();

				let mut new_positions = Vec::with_capacity(tri_count * 3);
				let mut new_normals = Vec::with_capacity(tri_count * 3);
				let mut new_colors = if has_colors { Vec::with_capacity(tri_count * 3) } else { Vec::new() };
				let mut new_uvs = if has_uvs { Vec::with_capacity(tri_count * 3) } else { Vec::new() };
				let mut new_biome = if has_biome { Vec::with_capacity(tri_count * 3) } else { Vec::new() };
				let mut new_joints = if has_joints { Vec::with_capacity(tri_count * 3) } else { Vec::new() };
				let mut new_weights = if has_weights { Vec::with_capacity(tri_count * 3) } else { Vec::new() };
				let mut new_indices = Vec::with_capacity(tri_count);

				let mut dedup: std::collections::HashMap<(u32, i32, i32, i32), u32> =
					std::collections::HashMap::new();

				let mut push_corner = |orig_v: u32, n: [f32; 3]| -> u32 {
					let key = (
						orig_v,
						(n[0] * 1000.0).round() as i32,
						(n[1] * 1000.0).round() as i32,
						(n[2] * 1000.0).round() as i32,
					);
					if let Some(&existing) = dedup.get(&key) {
						return existing;
					}
					let idx = new_positions.len() as u32;
					let vi = orig_v as usize;
					new_positions.push(sm.positions[vi]);
					new_normals.push(n);
					if has_colors {
						new_colors.push(sm.colors[vi]);
					}
					if has_uvs {
						new_uvs.push(sm.uvs[vi]);
					}
					if has_biome {
						new_biome.push(sm.biome_weights[vi]);
					}
					if has_joints {
						new_joints.push(sm.joints[vi]);
					}
					if has_weights {
						new_weights.push(sm.weights[vi]);
					}
					dedup.insert(key, idx);
					idx
				};

				for (ti, tri) in sm.indices.iter().enumerate() {
					let un_i = unit_normals[ti];
					let mut out_tri = [0u32; 3];
					for (k, &orig_v) in tri.iter().enumerate() {
						let n = if fully_flat {
							un_i
						} else {
							let mut acc = [0.0f32; 3];
							for &tj in &incident[orig_v as usize] {
								let un_j = unit_normals[tj];
								let dot = un_i[0] * un_j[0] + un_i[1] * un_j[1] + un_i[2] * un_j[2];
								if dot >= cos_thresh {
									let wn_j = weighted_normals[tj];
									acc[0] += wn_j[0];
									acc[1] += wn_j[1];
									acc[2] += wn_j[2];
								}
							}
							let len = (acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]).sqrt();
							if len > 1e-10 {
								[acc[0] / len, acc[1] / len, acc[2] / len]
							} else {
								un_i
							}
						};
						out_tri[k] = push_corner(orig_v, n);
					}
					new_indices.push(out_tri);
				}

				SubMesh {
					positions: new_positions,
					normals: new_normals,
					tangents: Vec::new(),
					colors: new_colors,
					uvs: new_uvs,
					biome_weights: new_biome,
					joints: new_joints,
					weights: new_weights,
					skin_index: sm.skin_index,
					indices: new_indices,
					material: sm.material.clone(),
					texture: sm.texture.clone(),
					sdf_info: sm.sdf_info,
					instance_transforms: sm.instance_transforms.clone(),
					instance_colors: sm.instance_colors.clone(),
					instance_normals: sm.instance_normals.clone(),
					instance_joints: sm.instance_joints.clone(),
					instance_weights: sm.instance_weights.clone(),
					zones: sm.zones.clone(),
				}
			})
			.collect();

		Self {
			submeshes,
			skins: self.skins.clone(),
			joints: self.joints.clone(),
			placements: self.placements.clone(),
		}
	}

	/// Recomputes area-weighted smooth vertex normals per submesh and clears stale tangents.
	pub fn recompute_smooth_normals(&mut self) {
		for sm in &mut self.submeshes {
			if sm.positions.is_empty() || sm.indices.is_empty() {
				continue;
			}
			sm.normals = Self::compute_smooth_normals(&sm.positions, &sm.indices);
			sm.tangents.clear();
		}
	}

	/// Pushes any vertex of `self` that lies inside or closer than `clearance` along the
	/// closest triangle normal across `bases` (within `max_dist`) outward to `hit_pos + normal * clearance`.
	/// Optionally restricts base triangles to a named material/part (`part_filter`).
	/// Returns the adjusted surface together with [`EnsureClearanceStats`].
	pub fn ensure_clearance_against(
		&self,
		bases: &[&Surface],
		clearance: f32,
		max_dist: f32,
		part_filter: Option<&str>,
		rigid: bool,
		hinge: Option<([f32; 3], [f32; 3])>,
		inside: bool,
		front_only: bool,
		max_push_limit: Option<f32>,
	) -> (Self, EnsureClearanceStats) {
		let total_vertices: usize = self.submeshes.iter().map(|sm| sm.positions.len()).sum();
		let empty_stats = EnsureClearanceStats {
			total_vertices,
			moved_vertices: 0,
			max_push: 0.0,
			p95_push: 0.0,
			clamped_vertices: 0,
			worst_target_part: String::new(),
			worst_vertex_index: 0,
		};
		let max_d = max_dist.max(0.0);
		if max_d <= 1e-7 || bases.is_empty() {
			return (self.clone(), empty_stats);
		}
		let max_d_sq = max_d * max_d;
		let dot = |a: [f32; 3], b: [f32; 3]| -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] };
		let sub = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] };
		let add = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] };
		let scale = |a: [f32; 3], s: f32| -> [f32; 3] { [a[0] * s, a[1] * s, a[2] * s] };
		let cross = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
			[
				a[1] * b[2] - a[2] * b[1],
				a[2] * b[0] - a[0] * b[2],
				a[0] * b[1] - a[1] * b[0],
			]
		};
		let norm = |a: [f32; 3]| -> [f32; 3] {
			let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
			if l > 1e-8 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 1.0, 0.0] }
		};
		let closest_bary = |p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]| -> [f32; 3] {
			let ab = sub(b, a);
			let ac = sub(c, a);
			let ap = sub(p, a);
			let d1 = dot(ab, ap);
			let d2 = dot(ac, ap);
			if d1 <= 0.0 && d2 <= 0.0 {
				return [1.0, 0.0, 0.0];
			}
			let bp = sub(p, b);
			let d3 = dot(ab, bp);
			let d4 = dot(ac, bp);
			if d3 >= 0.0 && d4 <= d3 {
				return [0.0, 1.0, 0.0];
			}
			let vc = d1 * d4 - d3 * d2;
			if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
				let v = d1 / (d1 - d3);
				return [1.0 - v, v, 0.0];
			}
			let cp = sub(p, c);
			let d5 = dot(ab, cp);
			let d6 = dot(ac, cp);
			if d6 >= 0.0 && d5 <= d6 {
				return [0.0, 0.0, 1.0];
			}
			let vb = d5 * d2 - d1 * d6;
			if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
				let w = d2 / (d2 - d6);
				return [1.0 - w, 0.0, w];
			}
			let va = d3 * d6 - d5 * d4;
			if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
				let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
				return [0.0, 1.0 - w, w];
			}
			let denom = 1.0 / (va + vb + vc);
			let v = vb * denom;
			let w = vc * denom;
			[1.0 - v - w, v, w]
		};

		struct BaseTri {
			min: [f32; 3],
			max: [f32; 3],
			a: [f32; 3],
			b: [f32; 3],
			c: [f32; 3],
			na: [f32; 3],
			nb: [f32; 3],
			nc: [f32; 3],
			part_index: u32,
		}
		let mut base_part_names: Vec<String> = Vec::new();
		let mut base_tris: Vec<BaseTri> = Vec::new();
		for base in bases {
			for sm in &base.submeshes {
				if let Some(filter) = part_filter {
					if sm.material.name.as_deref() != Some(filter) {
						continue;
					}
				}
				let part_index = base_part_names.len() as u32;
				base_part_names.push(sm.material.name.clone().unwrap_or_default());
				let has_n = sm.normals.len() == sm.positions.len();
				for tri in &sm.indices {
					let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
					if i0 >= sm.positions.len() || i1 >= sm.positions.len() || i2 >= sm.positions.len() {
						continue;
					}
					let (a, b, c) = (sm.positions[i0], sm.positions[i1], sm.positions[i2]);
					let face_n = norm(cross(sub(b, a), sub(c, a)));
					let (na, nb, nc) = if has_n {
						(norm(sm.normals[i0]), norm(sm.normals[i1]), norm(sm.normals[i2]))
					} else {
						(face_n, face_n, face_n)
					};
					let min = [
						a[0].min(b[0]).min(c[0]),
						a[1].min(b[1]).min(c[1]),
						a[2].min(b[2]).min(c[2]),
					];
					let max = [
						a[0].max(b[0]).max(c[0]),
						a[1].max(b[1]).max(c[1]),
						a[2].max(b[2]).max(c[2]),
					];
					base_tris.push(BaseTri { min, max, a, b, c, na, nb, nc, part_index });
				}
			}
		}
		if base_tris.is_empty() {
			return (self.clone(), empty_stats);
		}

		struct BvhNode {
			min: [f32; 3],
			max: [f32; 3],
			left: u32,
			right: u32,
			tri_start: u32,
			tri_count: u32,
		}
		let aabb_dist_sq = |p: [f32; 3], min: [f32; 3], max: [f32; 3]| -> f32 {
			let dx = if p[0] < min[0] { min[0] - p[0] } else if p[0] > max[0] { p[0] - max[0] } else { 0.0 };
			let dy = if p[1] < min[1] { min[1] - p[1] } else if p[1] > max[1] { p[1] - max[1] } else { 0.0 };
			let dz = if p[2] < min[2] { min[2] - p[2] } else if p[2] > max[2] { p[2] - max[2] } else { 0.0 };
			dx * dx + dy * dy + dz * dz
		};

		let mut order: Vec<u32> = (0..base_tris.len() as u32).collect();
		let mut nodes: Vec<BvhNode> = Vec::with_capacity(base_tris.len() / 2 + 1);
		fn build_bvh(
			tris: &[BaseTri],
			order: &mut [u32],
			start: usize,
			end: usize,
			nodes: &mut Vec<BvhNode>,
		) -> u32 {
			let mut min = [f32::INFINITY; 3];
			let mut max = [f32::NEG_INFINITY; 3];
			for &idx in &order[start..end] {
				let bt = &tris[idx as usize];
				for k in 0..3 {
					min[k] = min[k].min(bt.min[k]);
					max[k] = max[k].max(bt.max[k]);
				}
			}
			let node_idx = nodes.len() as u32;
			nodes.push(BvhNode { min, max, left: 0, right: 0, tri_start: start as u32, tri_count: 0 });
			let count = end - start;
			if count <= 8 {
				nodes[node_idx as usize].tri_count = count as u32;
				return node_idx;
			}
			let ext = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
			let axis = if ext[1] > ext[0] && ext[1] >= ext[2] { 1 } else if ext[2] > ext[0] { 2 } else { 0 };
			let mid = start + count / 2;
			order[start..end].select_nth_unstable_by(mid - start, |&ia, &ib| {
				let ca = tris[ia as usize].min[axis] + tris[ia as usize].max[axis];
				let cb = tris[ib as usize].min[axis] + tris[ib as usize].max[axis];
				ca.total_cmp(&cb)
			});
			let left = build_bvh(tris, order, start, mid, nodes);
			let right = build_bvh(tris, order, mid, end, nodes);
			nodes[node_idx as usize].left = left;
			nodes[node_idx as usize].right = right;
			node_idx
		}
		let root = build_bvh(&base_tris, &mut order, 0, base_tris.len(), &mut nodes);

		let mut out_submeshes = Vec::with_capacity(self.submeshes.len());
		let mut stack: Vec<u32> = Vec::with_capacity(64);
		let mut moved_vertices: usize = 0;
		let mut clamped_vertices: usize = 0;
		let mut max_push: f32 = 0.0;
		let mut worst_target_part_idx: Option<u32> = None;
		let mut worst_vertex_index: usize = 0;
		let mut pushes: Vec<f32> = Vec::new();
		let mut rigid_deltas: Vec<[f32; 3]> = Vec::new();
		let mut rigid_sum = [0.0f32; 3];
		let mut hinge_hits: Vec<([f32; 3], [f32; 3], f32)> = Vec::new();
		let hinge_axis = hinge.map(|(o, a)| (o, norm(a)));
		let use_hinge = hinge_axis.is_some();
		let push_cap = max_push_limit.filter(|v| *v >= 0.0);
		for sm in &self.submeshes {
			let mut positions = sm.positions.clone();
			let has_sm_normals = sm.normals.len() == sm.positions.len();
			for (vi, p) in positions.iter_mut().enumerate() {
				let vert_n = if front_only && has_sm_normals {
					Some(norm(sm.normals[vi]))
				} else {
					None
				};
				let mut best_sq = max_d_sq;
				let mut best_hit: Option<([f32; 3], [f32; 3], u32)> = None;
				stack.clear();
				if aabb_dist_sq(*p, nodes[root as usize].min, nodes[root as usize].max) <= best_sq {
					stack.push(root);
				}
				while let Some(node_idx) = stack.pop() {
					let node = &nodes[node_idx as usize];
					if node.tri_count > 0 {
						let start = node.tri_start as usize;
						let end = start + node.tri_count as usize;
						for &tri_idx in &order[start..end] {
							let bt = &base_tris[tri_idx as usize];
							if aabb_dist_sq(*p, bt.min, bt.max) > best_sq {
								continue;
							}
							let bary = closest_bary(*p, bt.a, bt.b, bt.c);
							let q = [
								bt.a[0] * bary[0] + bt.b[0] * bary[1] + bt.c[0] * bary[2],
								bt.a[1] * bary[0] + bt.b[1] * bary[1] + bt.c[1] * bary[2],
								bt.a[2] * bary[0] + bt.b[2] * bary[1] + bt.c[2] * bary[2],
							];
							let diff = sub(*p, q);
							let d_sq = dot(diff, diff);
							if d_sq < best_sq {
								let n = norm([
									bt.na[0] * bary[0] + bt.nb[0] * bary[1] + bt.nc[0] * bary[2],
									bt.na[1] * bary[0] + bt.nb[1] * bary[1] + bt.nc[1] * bary[2],
									bt.na[2] * bary[0] + bt.nb[2] * bary[1] + bt.nc[2] * bary[2],
								]);
								if let Some(vn) = vert_n {
									if dot(vn, n) <= 0.0 {
										continue;
									}
								}
								best_sq = d_sq;
								best_hit = Some((q, n, bt.part_index));
							}
						}
					} else {
						let dl = aabb_dist_sq(*p, nodes[node.left as usize].min, nodes[node.left as usize].max);
						let dr = aabb_dist_sq(*p, nodes[node.right as usize].min, nodes[node.right as usize].max);
						// Push farther child first so the nearer child is explored and tightens `best_sq` first.
						if dl <= dr {
							if dr <= best_sq { stack.push(node.right); }
							if dl <= best_sq { stack.push(node.left); }
						} else {
							if dl <= best_sq { stack.push(node.left); }
							if dr <= best_sq { stack.push(node.right); }
						}
					}
				}
				if let Some((q, n, target_part_idx)) = best_hit {
					let eff_n = if inside { scale(n, -1.0) } else { n };
					let signed_dist = dot(sub(*p, q), eff_n);
					if signed_dist < clearance {
						let next_p = add(q, scale(eff_n, clearance));
						let mut delta = sub(next_p, *p);
						if use_hinge {
							let needed = clearance - signed_dist;
							hinge_hits.push((*p, eff_n, needed));
						} else if rigid {
							rigid_sum = add(rigid_sum, delta);
							rigid_deltas.push(delta);
						} else {
							let mut push = dot(delta, delta).sqrt();
							if let Some(cap) = push_cap {
								if push > cap && push > 1e-8 {
									delta = scale(delta, cap / push);
									push = cap;
									clamped_vertices += 1;
								}
							}
							if push > max_push {
								max_push = push;
								worst_target_part_idx = Some(target_part_idx);
								worst_vertex_index = vi;
							}
							pushes.push(push);
							moved_vertices += 1;
							*p = add(*p, delta);
						}
					}
				}
			}
			let mut next = sm.clone();
			next.positions = positions;
			out_submeshes.push(next);
		}

		if let Some((origin, axis)) = hinge_axis {
			if !hinge_hits.is_empty() {
				let vote: f32 = hinge_hits
					.iter()
					.map(|(p, n, needed)| dot(cross(axis, sub(*p, origin)), *n) * *needed)
					.sum();
				let sign = if vote >= 0.0 { 1.0f32 } else { -1.0f32 };
				let mut max_angle = 0.0f32;
				for (p, n, needed) in &hinge_hits {
					let r = sub(*p, origin);
					let rate = sign * dot(cross(axis, r), *n);
					if rate > 0.02 {
						let angle = (*needed / rate).clamp(0.0, 0.15);
						if angle > max_angle {
							max_angle = angle;
						}
					}
				}
				if max_angle > 1e-6 {
					let theta = sign * max_angle;
					let cos_t = theta.cos();
					let sin_t = theta.sin();
					let rotate = |v: [f32; 3]| -> [f32; 3] {
						let k_dot_v = dot(axis, v);
						let k_cross_v = cross(axis, v);
						add(
							add(scale(v, cos_t), scale(k_cross_v, sin_t)),
							scale(axis, k_dot_v * (1.0 - cos_t)),
						)
					};
					for sm in &mut out_submeshes {
						for p in &mut sm.positions {
							let next_p = add(origin, rotate(sub(*p, origin)));
							let d = sub(next_p, *p);
							let push = dot(d, d).sqrt();
							if push > max_push {
								max_push = push;
							}
							*p = next_p;
						}
						for n in &mut sm.normals {
							*n = norm(rotate(*n));
						}
						for t in &mut sm.tangents {
							let r = rotate([t[0], t[1], t[2]]);
							*t = [r[0], r[1], r[2], t[3]];
						}
					}
					moved_vertices = total_vertices;
				}
			}
		} else if rigid && !rigid_deltas.is_empty() {
			let dir = norm(rigid_sum);
			let shift_mag = rigid_deltas
				.iter()
				.map(|d| dot(*d, dir))
				.fold(0.0f32, f32::max);
			if shift_mag > 1e-8 {
				let shift = scale(dir, shift_mag);
				for sm in &mut out_submeshes {
					for p in &mut sm.positions {
						*p = add(*p, shift);
					}
				}
				moved_vertices = total_vertices;
				max_push = shift_mag;
			}
		}

		let p95_push = if pushes.is_empty() {
			max_push
		} else {
			pushes.sort_by(f32::total_cmp);
			pushes[((pushes.len() - 1) as f32 * 0.95).round() as usize]
		};
		let worst_target_part = worst_target_part_idx
			.and_then(|idx| base_part_names.get(idx as usize))
			.cloned()
			.unwrap_or_default();

		(
			Surface {
				submeshes: out_submeshes,
				joints: self.joints.clone(),
				skins: self.skins.clone(),
				placements: self.placements.clone(),
			},
			EnsureClearanceStats {
				total_vertices,
				moved_vertices,
				max_push,
				p95_push,
				clamped_vertices,
				worst_target_part,
				worst_vertex_index,
			},
		)
	}

	/// Blends each vertex normal and/or vertex color of `self` toward the closest interpolated
	/// attributes on `base` using a single nearest-triangle projection pass.
	pub fn transfer_attributes(&self, base: &Surface, normal_weight: f32, color_weight: f32) -> Self {
		let nw = normal_weight.clamp(0.0, 1.0);
		let cw = color_weight.clamp(0.0, 1.0);
		if (nw <= 0.0 && cw <= 0.0) || base.submeshes.is_empty() {
			return self.clone();
		}

		let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
		let add = |a: [f32; 3], b: [f32; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
		let mul = |a: [f32; 3], s: f32| [a[0] * s, a[1] * s, a[2] * s];
		let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
		let norm = |v: [f32; 3]| {
			let len = dot(v, v).sqrt();
			if len > 1e-8 { mul(v, 1.0 / len) } else { [0.0, 1.0, 0.0] }
		};

		let base_normals: Vec<Vec<[f32; 3]>> = base
			.submeshes
			.iter()
			.map(|bsm| {
				if bsm.normals.len() == bsm.positions.len() {
					bsm.normals.clone()
				} else {
					Self::compute_smooth_normals(&bsm.positions, &bsm.indices)
				}
			})
			.collect();

		// Warn if the donor surface has predominantly inward-pointing normals (inverted winding).
		if nw > 0.0 {
			let mut sum = [0.0f64; 3];
			let mut total_verts = 0usize;
			for bsm in &base.submeshes {
				for p in &bsm.positions {
					sum[0] += p[0] as f64;
					sum[1] += p[1] as f64;
					sum[2] += p[2] as f64;
					total_verts += 1;
				}
			}
			if total_verts > 0 {
				let center = [
					(sum[0] / total_verts as f64) as f32,
					(sum[1] / total_verts as f64) as f32,
					(sum[2] / total_verts as f64) as f32,
				];
				let mut inward = 0usize;
				let mut checked = 0usize;
				for (bsm_idx, bsm) in base.submeshes.iter().enumerate() {
					let bnorms = &base_normals[bsm_idx];
					for (p, n) in bsm.positions.iter().zip(bnorms.iter()) {
						let to_p = sub(*p, center);
						if dot(to_p, to_p) > 1e-8 {
							checked += 1;
							if dot(*n, to_p) < 0.0 {
								inward += 1;
							}
						}
					}
				}
				if checked > 0 && inward * 2 > checked {
					eprintln!(
						"warning: transfer_attributes donor surface has {:.0}% inward-pointing normals ({}/{}); check donor winding or orientation",
						100.0 * (inward as f32) / (checked as f32),
						inward,
						checked
					);
				}
			}
		}

		let merge_barycentric_skin = |j0: [u16; 4], w0: [f32; 4], j1: [u16; 4], w1: [f32; 4], j2: [u16; 4], w2: [f32; 4], b0: f32, b1: f32, b2: f32| -> ([u16; 4], [f32; 4]) {
			let mut accum: Vec<(u16, f32)> = Vec::with_capacity(12);
			for (js, ws, b) in [(j0, w0, b0), (j1, w1, b1), (j2, w2, b2)] {
				if b <= 1e-6 {
					continue;
				}
				for (&j, &w) in js.iter().zip(ws.iter()) {
					let contrib = w * b;
					if contrib <= 1e-6 {
						continue;
					}
					if let Some(entry) = accum.iter_mut().find(|(aj, _)| *aj == j) {
						entry.1 += contrib;
					} else {
						accum.push((j, contrib));
					}
				}
			}
			accum.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
			let mut out_j = [0u16; 4];
			let mut out_w = [0.0f32; 4];
			let mut sum = 0.0f32;
			for (slot, &(j, w)) in accum.iter().take(4).enumerate() {
				out_j[slot] = j;
				out_w[slot] = w;
				sum += w;
			}
			if sum > 1e-6 {
				let inv = 1.0 / sum;
				for w in &mut out_w {
					*w *= inv;
				}
			} else {
				out_w[0] = 1.0;
			}
			(out_j, out_w)
		};

		let base_has_skin = base.submeshes.iter().any(|bsm| {
			bsm.joints.len() == bsm.positions.len()
				&& bsm.weights.len() == bsm.positions.len()
				&& !bsm.positions.is_empty()
		});

		let closest_attrs = |p: [f32; 3], fallback_n: [f32; 3], fallback_c: [f32; 3]| -> ([f32; 3], [f32; 3], Option<([u16; 4], [f32; 4])>) {
			let mut best_dist_sq = f32::INFINITY;
			let mut best_normal = fallback_n;
			let mut best_color = fallback_c;
			let mut best_skin: Option<([u16; 4], [f32; 4])> = None;

			for (bsm_idx, bsm) in base.submeshes.iter().enumerate() {
				let bnorms = &base_normals[bsm_idx];
				let has_colors = bsm.colors.len() == bsm.positions.len();
				let has_skin = bsm.joints.len() == bsm.positions.len() && bsm.weights.len() == bsm.positions.len();
				for tri in &bsm.indices {
					let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
					if i0 >= bsm.positions.len() || i1 >= bsm.positions.len() || i2 >= bsm.positions.len() {
						continue;
					}
					let (a, b, c) = (bsm.positions[i0], bsm.positions[i1], bsm.positions[i2]);
					// Quick AABB lower bound reject
					let dx = if p[0] < a[0].min(b[0]).min(c[0]) {
						a[0].min(b[0]).min(c[0]) - p[0]
					} else if p[0] > a[0].max(b[0]).max(c[0]) {
						p[0] - a[0].max(b[0]).max(c[0])
					} else {
						0.0
					};
					if dx * dx >= best_dist_sq {
						continue;
					}
					let dy = if p[1] < a[1].min(b[1]).min(c[1]) {
						a[1].min(b[1]).min(c[1]) - p[1]
					} else if p[1] > a[1].max(b[1]).max(c[1]) {
						p[1] - a[1].max(b[1]).max(c[1])
					} else {
						0.0
					};
					if dx * dx + dy * dy >= best_dist_sq {
						continue;
					}

					let ab = sub(b, a);
					let ac = sub(c, a);
					let ap = sub(p, a);
					let d1 = dot(ab, ap);
					let d2 = dot(ac, ap);
					let (q, b0, b1, b2) = if d1 <= 0.0 && d2 <= 0.0 {
						(a, 1.0, 0.0, 0.0)
					} else {
						let bp = sub(p, b);
						let d3 = dot(ab, bp);
						let d4 = dot(ac, bp);
						if d3 >= 0.0 && d4 <= d3 {
							(b, 0.0, 1.0, 0.0)
						} else {
							let vc = d1 * d4 - d3 * d2;
							if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
								let v = d1 / (d1 - d3);
								(add(a, mul(ab, v)), 1.0 - v, v, 0.0)
							} else {
								let cp = sub(p, c);
								let d5 = dot(ab, cp);
								let d6 = dot(ac, cp);
								if d6 >= 0.0 && d5 <= d6 {
									(c, 0.0, 0.0, 1.0)
								} else {
									let vb = d5 * d2 - d1 * d6;
									if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
										let u = d2 / (d2 - d6);
										(add(a, mul(ac, u)), 1.0 - u, 0.0, u)
									} else {
										let va = d3 * d6 - d5 * d4;
										if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
											let u = (d4 - d3) / ((d4 - d3) + (d5 - d6));
											(add(b, mul(sub(c, b), u)), 0.0, 1.0 - u, u)
										} else {
											let denom = 1.0 / (va + vb + vc);
											let v = vb * denom;
											let u = vc * denom;
											(add(a, add(mul(ab, v), mul(ac, u))), 1.0 - v - u, v, u)
										}
									}
								}
							}
						}
					};

					let delta = sub(q, p);
					let dist_sq = dot(delta, delta);
					if dist_sq < best_dist_sq {
						best_dist_sq = dist_sq;
						let na = bnorms[i0];
						let nb = bnorms[i1];
						let nc = bnorms[i2];
						best_normal = norm(add(mul(na, b0), add(mul(nb, b1), mul(nc, b2))));
						if has_colors {
							let ca = bsm.colors[i0];
							let cb = bsm.colors[i1];
							let cc = bsm.colors[i2];
							best_color = add(mul(ca, b0), add(mul(cb, b1), mul(cc, b2)));
						}
						if has_skin {
							best_skin = Some(merge_barycentric_skin(
								bsm.joints[i0],
								bsm.weights[i0],
								bsm.joints[i1],
								bsm.weights[i1],
								bsm.joints[i2],
								bsm.weights[i2],
								b0,
								b1,
								b2,
							));
						} else {
							best_skin = None;
						}
					}
				}
			}

			(best_normal, best_color, best_skin)
		};

		let new_submeshes = self
			.submeshes
			.iter()
			.map(|sm| {
				let mut out = sm.clone();
				if !sm.instance_transforms.is_empty() {
					let has_existing_n = sm.instance_normals.len() == sm.instance_transforms.len();
					let has_existing_c = sm.instance_colors.len() == sm.instance_transforms.len();
					let mut out_inst_normals = if nw > 0.0 {
						Vec::with_capacity(sm.instance_transforms.len())
					} else {
						sm.instance_normals.clone()
					};
					let mut out_inst_colors = if cw > 0.0 {
						Vec::with_capacity(sm.instance_transforms.len())
					} else {
						sm.instance_colors.clone()
					};
					for (idx, transform) in sm.instance_transforms.iter().enumerate() {
						let m = &transform.0;
						// `Mat4` is row-major: translation is column 3, `Frame.tangent` (outward normal) is column 1.
						let p = [m[3], m[7], m[11]];
						let cur_n = if has_existing_n {
							norm(sm.instance_normals[idx])
						} else {
							norm([m[1], m[5], m[9]])
						};
						let cur_c = if has_existing_c {
							sm.instance_colors[idx]
						} else {
							[1.0, 1.0, 1.0]
						};
						let (best_normal, best_color, _) = closest_attrs(p, cur_n, cur_c);
						if nw > 0.0 {
							out_inst_normals.push(norm(add(mul(cur_n, 1.0 - nw), mul(best_normal, nw))));
						}
						if cw > 0.0 {
							out_inst_colors.push(add(mul(cur_c, 1.0 - cw), mul(best_color, cw)));
						}
					}
					out.instance_normals = out_inst_normals;
					out.instance_colors = out_inst_colors;
				} else {
					let mut out_normals = if sm.normals.len() == sm.positions.len() {
						sm.normals.clone()
					} else {
						Self::compute_smooth_normals(&sm.positions, &sm.indices)
					};
					let mut out_colors = if sm.colors.len() == sm.positions.len() {
						sm.colors.clone()
					} else {
						vec![[1.0, 1.0, 1.0]; sm.positions.len()]
					};

					let transfer_skin = base_has_skin && sm.joints.is_empty();
					let mut out_joints = if transfer_skin {
						vec![[0u16; 4]; sm.positions.len()]
					} else {
						Vec::new()
					};
					let mut out_weights = if transfer_skin {
						vec![[1.0f32, 0.0, 0.0, 0.0]; sm.positions.len()]
					} else {
						Vec::new()
					};
					let mut any_skin_transferred = false;

					for (vi, p) in sm.positions.iter().copied().enumerate() {
						let cur_n = out_normals[vi];
						let cur_c = out_colors[vi];
						let (best_normal, best_color, best_skin) = closest_attrs(p, cur_n, cur_c);
						if nw > 0.0 {
							out_normals[vi] = norm(add(mul(cur_n, 1.0 - nw), mul(best_normal, nw)));
						}
						if cw > 0.0 {
							out_colors[vi] = add(mul(cur_c, 1.0 - cw), mul(best_color, cw));
						}
						if transfer_skin {
							if let Some((js, ws)) = best_skin {
								out_joints[vi] = js;
								out_weights[vi] = ws;
								any_skin_transferred = true;
							}
						}
					}

					if nw > 0.0 {
						out.normals = out_normals;
						out.material.transferred_normals = true;
					}
					if cw > 0.0 {
						out.colors = out_colors;
					}
					if transfer_skin && any_skin_transferred {
						out.joints = out_joints;
						out.weights = out_weights;
					}
				}
				if nw > 0.0 {
					out.material.transferred_normals = true;
				}
				out
			})
			.collect();

		Self { submeshes: new_submeshes, joints: self.joints.clone(), skins: self.skins.clone(), placements: self.placements.clone() }
	}
}

/// Minimal zero-dependency GLB triangle loader used by `Surface::snap_to` when a surface
/// is an `@asset` placement handle (empty `submeshes` in `viewer` scene mode).
pub(super) fn load_placement_glb_triangles(path: &std::path::Path, transform: &Mat4) -> Vec<[[f32; 3]; 3]> {
	let Ok(data) = std::fs::read(path) else {
		return Vec::new();
	};
	let u32_le = |off: usize| -> Option<u32> {
		let s = data.get(off..off + 4)?;
		Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
	};
	if data.len() < 12 || u32_le(0) != Some(0x46546C67) || u32_le(4) != Some(2) {
		return Vec::new();
	}
	let mut off = 12usize;
	let mut json_slice: Option<&str> = None;
	let mut bin: &[u8] = &[];
	while off + 8 <= data.len() {
		let len = u32_le(off).unwrap_or(0) as usize;
		let kind = u32_le(off + 4).unwrap_or(0);
		off += 8;
		let end = (off + len).min(data.len());
		if kind == 0x4E4F534A {
			json_slice = std::str::from_utf8(&data[off..end]).ok();
		} else if kind == 0x004E4942 {
			bin = &data[off..end];
		}
		off = end;
	}
	let Some(json) = json_slice else {
		return Vec::new();
	};
	// Extract the first mesh primitive's POSITION and optional indices accessors directly.
	let find_usize = |hay: &str, key: &str| -> Option<usize> {
		let idx = hay.find(key)?;
		let rest = hay[idx + key.len()..].trim_start();
		let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
		digits.parse().ok()
	};
	let Some(pos_acc) = find_usize(json, "\"POSITION\":") else {
		return Vec::new();
	};
	let indices_acc = json
		.find("\"primitives\"")
		.and_then(|i| find_usize(&json[i..], "\"indices\":"));
	let Some(acc_start) = json.find("\"accessors\":[") else {
		return Vec::new();
	};
	let Some(bv_start) = json.find("\"bufferViews\":[") else {
		return Vec::new();
	};
	let split_objects = |s: &str| -> Vec<String> {
		let mut out = Vec::new();
		let mut depth = 0i32;
		let mut obj_start = None;
		for (i, ch) in s.char_indices() {
			match ch {
				'{' => {
					if depth == 0 {
						obj_start = Some(i);
					}
					depth += 1;
				},
				'}' => {
					depth -= 1;
					if depth == 0 {
						if let Some(st) = obj_start {
							out.push(s[st..=i].to_string());
						}
						obj_start = None;
					}
				},
				']' if depth == 0 => break,
				_ => {},
			}
		}
		out
	};
	let accessors = split_objects(&json[acc_start + "\"accessors\":[".len()..]);
	let buffer_views = split_objects(&json[bv_start + "\"bufferViews\":[".len()..]);
	let read_acc_span = |acc_idx: usize| -> Option<(usize, usize, usize, usize)> {
		let acc = accessors.get(acc_idx)?;
		let bv_idx = find_usize(acc, "\"bufferView\":")?;
		let bv = buffer_views.get(bv_idx)?;
		let count = find_usize(acc, "\"count\":")?;
		let comp_ty = find_usize(acc, "\"componentType\":").unwrap_or(5126);
		let base = find_usize(bv, "\"byteOffset\":").unwrap_or(0)
			+ find_usize(acc, "\"byteOffset\":").unwrap_or(0);
		let stride = find_usize(bv, "\"byteStride\":").unwrap_or(0);
		Some((base, count, comp_ty, stride))
	};
	let Some((p_base, p_count, _, p_stride_raw)) = read_acc_span(pos_acc) else {
		return Vec::new();
	};
	let p_stride = if p_stride_raw == 0 { 12 } else { p_stride_raw };
	let f32_le = |o: usize| -> Option<f32> {
		let s = bin.get(o..o + 4)?;
		Some(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
	};
	let mut positions = Vec::with_capacity(p_count);
	for i in 0..p_count {
		let o = p_base + i * p_stride;
		let (Some(x), Some(y), Some(z)) = (f32_le(o), f32_le(o + 4), f32_le(o + 8)) else {
			return Vec::new();
		};
		positions.push(transform.transform_point([x, y, z]));
	}
	let indices: Vec<usize> = match indices_acc.and_then(read_acc_span) {
		Some((i_base, i_count, comp_ty, _)) => {
			let mut out = Vec::with_capacity(i_count);
			match comp_ty {
				5123 => {
					for i in 0..i_count {
						let o = i_base + i * 2;
						if let Some(s) = bin.get(o..o + 2) {
							out.push(u16::from_le_bytes([s[0], s[1]]) as usize);
						}
					}
				},
				5125 => {
					for i in 0..i_count {
						let o = i_base + i * 4;
						if let Some(s) = bin.get(o..o + 4) {
							out.push(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize);
						}
					}
				},
				_ => return Vec::new(),
			}
			out
		},
		None => (0..positions.len()).collect(),
	};
	let mut tris = Vec::with_capacity(indices.len() / 3);
	for chunk in indices.chunks_exact(3) {
		if chunk[0] < positions.len() && chunk[1] < positions.len() && chunk[2] < positions.len() {
			tris.push([positions[chunk[0]], positions[chunk[1]], positions[chunk[2]]]);
		}
	}
	tris
}

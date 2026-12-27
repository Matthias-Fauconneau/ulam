use super::*;

impl Surface {
	/// Inserts exact polygonal seam edges along the zero-crossing `field(position) == threshold`
	/// by splitting every triangle that straddles the contour (1 triangle on the lone side, 2 on the
	/// opposite side) while linearly interpolating all vertex attributes across cut edges.
	pub fn cut_by_field(
		&self,
		threshold: f32,
		mut field: impl FnMut([f32; 3]) -> std::result::Result<f32, String>,
	) -> std::result::Result<Self, String> {
		let eps = 1e-6f32;
		let mut out_submeshes = Vec::with_capacity(self.submeshes.len());
		for sm in &self.submeshes {
			let n_verts = sm.positions.len();
			let has_normals = sm.normals.len() == n_verts;
			let has_tangents = sm.tangents.len() == n_verts;
			let has_colors = sm.colors.len() == n_verts;
			let has_uvs = sm.uvs.len() == n_verts;
			let has_biomes = sm.biome_weights.len() == n_verts;
			let has_joints = sm.joints.len() == n_verts;
			let has_weights = sm.weights.len() == n_verts;

			let mut vals = Vec::with_capacity(n_verts);
			for &p in &sm.positions {
				vals.push(field(p)? - threshold);
			}

			let mut positions = sm.positions.clone();
			let mut normals = sm.normals.clone();
			let mut tangents = sm.tangents.clone();
			let mut colors = sm.colors.clone();
			let mut uvs = sm.uvs.clone();
			let mut biome_weights = sm.biome_weights.clone();
			let mut joints = sm.joints.clone();
			let mut weights = sm.weights.clone();
			let mut edge_cache: std::collections::HashMap<(u32, u32), u32> =
				std::collections::HashMap::new();

			let mut interp_edge = |a: u32, b: u32| -> u32 {
				let key = if a < b { (a, b) } else { (b, a) };
				if let Some(&idx) = edge_cache.get(&key) {
					return idx;
				}
				let (ia, ib) = (a as usize, b as usize);
				let va = vals[ia];
				let vb = vals[ib];
				let denom = vb - va;
				let t = if denom.abs() > 1e-12 {
					(-va / denom).clamp(0.0, 1.0)
				} else {
					0.5
				};
				if t <= 1e-3 {
					return a;
				}
				if t >= 1.0 - 1e-3 {
					return b;
				}
				let lerp3 = |u: [f32; 3], v: [f32; 3]| {
					[
						u[0] + (v[0] - u[0]) * t,
						u[1] + (v[1] - u[1]) * t,
						u[2] + (v[2] - u[2]) * t,
					]
				};
				let idx = positions.len() as u32;
				positions.push(lerp3(positions[ia], positions[ib]));
				if has_normals {
					let n = lerp3(normals[ia], normals[ib]);
					let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
					normals.push(if len > 1e-8 {
						[n[0] / len, n[1] / len, n[2] / len]
					} else {
						normals[ia]
					});
				}
				if has_tangents {
					let tg = lerp3(
						[tangents[ia][0], tangents[ia][1], tangents[ia][2]],
						[tangents[ib][0], tangents[ib][1], tangents[ib][2]],
					);
					let len = (tg[0] * tg[0] + tg[1] * tg[1] + tg[2] * tg[2]).sqrt();
					let handed = tangents[ia][3];
					tangents.push(if len > 1e-8 {
						[tg[0] / len, tg[1] / len, tg[2] / len, handed]
					} else {
						tangents[ia]
					});
				}
				if has_colors {
					colors.push(lerp3(colors[ia], colors[ib]));
				}
				if has_uvs {
					uvs.push([
						uvs[ia][0] + (uvs[ib][0] - uvs[ia][0]) * t,
						uvs[ia][1] + (uvs[ib][1] - uvs[ia][1]) * t,
					]);
				}
				if has_biomes {
					biome_weights.push(biome_weights[ia] + (biome_weights[ib] - biome_weights[ia]) * t);
				}
				if has_joints {
					joints.push(if t < 0.5 { joints[ia] } else { joints[ib] });
				}
				if has_weights {
					weights.push([
						weights[ia][0] + (weights[ib][0] - weights[ia][0]) * t,
						weights[ia][1] + (weights[ib][1] - weights[ia][1]) * t,
						weights[ia][2] + (weights[ib][2] - weights[ia][2]) * t,
						weights[ia][3] + (weights[ib][3] - weights[ia][3]) * t,
					]);
				}
				edge_cache.insert(key, idx);
				idx
			};

			let mut indices = Vec::with_capacity(sm.indices.len());
			for &tri in &sm.indices {
				let s = [
					if vals[tri[0] as usize] >= eps {
						1i8
					} else if vals[tri[0] as usize] <= -eps {
						-1i8
					} else {
						0i8
					},
					if vals[tri[1] as usize] >= eps {
						1i8
					} else if vals[tri[1] as usize] <= -eps {
						-1i8
					} else {
						0i8
					},
					if vals[tri[2] as usize] >= eps {
						1i8
					} else if vals[tri[2] as usize] <= -eps {
						-1i8
					} else {
						0i8
					},
				];
				let pos_count = s.iter().filter(|&&v| v > 0).count();
				let neg_count = s.iter().filter(|&&v| v < 0).count();
				if pos_count == 0 || neg_count == 0 {
					indices.push(tri);
					continue;
				}
				let mut push_tri = |t0: u32, t1: u32, t2: u32| {
					if t0 != t1 && t1 != t2 && t2 != t0 {
						indices.push([t0, t1, t2]);
					}
				};
				if pos_count == 1 && neg_count == 1 {
					let zero_k = (0..3).find(|&k| s[k] == 0).unwrap();
					let i0 = tri[zero_k];
					let i1 = tri[(zero_k + 1) % 3];
					let i2 = tri[(zero_k + 2) % 3];
					let m = interp_edge(i1, i2);
					push_tri(i0, i1, m);
					push_tri(i0, m, i2);
					continue;
				}
				let lone_sign = if pos_count == 1 { 1i8 } else { -1i8 };
				let lone_k = (0..3).find(|&k| s[k] == lone_sign).unwrap();
				let i0 = tri[lone_k];
				let i1 = tri[(lone_k + 1) % 3];
				let i2 = tri[(lone_k + 2) % 3];
				let m01 = interp_edge(i0, i1);
				let m02 = interp_edge(i0, i2);
				push_tri(i0, m01, m02);
				push_tri(m01, i1, i2);
				push_tri(m01, i2, m02);
			}

			out_submeshes.push(SubMesh {
				positions,
				normals,
				tangents,
				colors,
				uvs,
				biome_weights,
				joints,
				weights,
				skin_index: sm.skin_index,
				indices,
				material: sm.material.clone(),
				texture: sm.texture.clone(),
				sdf_info: sm.sdf_info,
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

	/// Inserts exact polygonal seam edges along the boundaries between arbitrary regions
	/// returned by `region(position[, normal[, uv]])`. Every edge whose endpoints fall in
	/// different regions is binary-searched for `iterations` steps to locate the transition
	/// point, and every straddling triangle is split while linearly interpolating all vertex
	/// attributes. Triangles straddling 3 distinct regions (triple junctions) split through
	/// their centroid so polygon corners stay sharp.
	pub fn cut_by_region(
		&self,
		iterations: usize,
		mut region: impl FnMut([f32; 3], [f32; 3], [f32; 2]) -> std::result::Result<String, String>,
	) -> std::result::Result<Self, String> {
		let depth = iterations.clamp(1, 16);
		let mut out_submeshes = Vec::with_capacity(self.submeshes.len());
		for sm in &self.submeshes {
			let n_verts = sm.positions.len();
			let computed_normals;
			let source_normals: &[[f32; 3]] = if sm.normals.len() == n_verts {
				&sm.normals
			} else if !sm.indices.is_empty() {
				computed_normals = Self::compute_smooth_normals(&sm.positions, &sm.indices);
				&computed_normals
			} else {
				&[]
			};
			let has_normals = source_normals.len() == n_verts;
			let has_tangents = sm.tangents.len() == n_verts;
			let has_colors = sm.colors.len() == n_verts;
			let has_uvs = sm.uvs.len() == n_verts;
			let has_biomes = sm.biome_weights.len() == n_verts;
			let has_joints = sm.joints.len() == n_verts;
			let has_weights = sm.weights.len() == n_verts;

			let mut labels = Vec::with_capacity(n_verts);
			for i in 0..n_verts {
				let p = sm.positions[i];
				let n = if has_normals { source_normals[i] } else { [0.0, 1.0, 0.0] };
				let uv = if has_uvs { sm.uvs[i] } else { [0.0, 0.0] };
				labels.push(region(p, n, uv)?);
			}

			let mut positions = sm.positions.clone();
			let mut normals = if has_normals && sm.normals.len() != n_verts {
				source_normals.to_vec()
			} else {
				sm.normals.clone()
			};
			let mut tangents = sm.tangents.clone();
			let mut colors = sm.colors.clone();
			let mut uvs = sm.uvs.clone();
			let mut biome_weights = sm.biome_weights.clone();
			let mut joints = sm.joints.clone();
			let mut weights = sm.weights.clone();
			let mut edge_cache: std::collections::HashMap<(u32, u32), u32> =
				std::collections::HashMap::new();

			let mut interp_edge = |a: u32, b: u32| -> std::result::Result<u32, String> {
				let (u, v) = if a < b { (a, b) } else { (b, a) };
				if let Some(&idx) = edge_cache.get(&(u, v)) {
					return Ok(idx);
				}
				let (ia, ib) = (u as usize, v as usize);
				let pa = positions[ia];
				let pb = positions[ib];
				let na = if has_normals { normals[ia] } else { [0.0, 1.0, 0.0] };
				let nb = if has_normals { normals[ib] } else { [0.0, 1.0, 0.0] };
				let uva = if has_uvs { uvs[ia] } else { [0.0, 0.0] };
				let uvb = if has_uvs { uvs[ib] } else { [0.0, 0.0] };
				let label_a = &labels[ia];
				let mut lo = 0.0f32;
				let mut hi = 1.0f32;
				for _ in 0..depth {
					let mid = 0.5 * (lo + hi);
					let pm = [
						pa[0] + (pb[0] - pa[0]) * mid,
						pa[1] + (pb[1] - pa[1]) * mid,
						pa[2] + (pb[2] - pa[2]) * mid,
					];
					let nm_raw = [
						na[0] + (nb[0] - na[0]) * mid,
						na[1] + (nb[1] - na[1]) * mid,
						na[2] + (nb[2] - na[2]) * mid,
					];
					let nm_len = (nm_raw[0] * nm_raw[0] + nm_raw[1] * nm_raw[1] + nm_raw[2] * nm_raw[2]).sqrt();
					let nm = if nm_len > 1e-8 {
						[nm_raw[0] / nm_len, nm_raw[1] / nm_len, nm_raw[2] / nm_len]
					} else {
						na
					};
					let uvm = [
						uva[0] + (uvb[0] - uva[0]) * mid,
						uva[1] + (uvb[1] - uva[1]) * mid,
					];
					let lm = region(pm, nm, uvm)?;
					if &lm == label_a {
						lo = mid;
					} else {
						hi = mid;
					}
				}
				let t = (0.5 * (lo + hi)).clamp(0.0, 1.0);
				let lerp3 = |x: [f32; 3], y: [f32; 3]| {
					[
						x[0] + (y[0] - x[0]) * t,
						x[1] + (y[1] - x[1]) * t,
						x[2] + (y[2] - x[2]) * t,
					]
				};
				let idx = positions.len() as u32;
				positions.push(lerp3(pa, pb));
				if has_normals {
					let n = lerp3(normals[ia], normals[ib]);
					let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
					normals.push(if len > 1e-8 {
						[n[0] / len, n[1] / len, n[2] / len]
					} else {
						normals[ia]
					});
				}
				if has_tangents {
					let tg = lerp3(
						[tangents[ia][0], tangents[ia][1], tangents[ia][2]],
						[tangents[ib][0], tangents[ib][1], tangents[ib][2]],
					);
					let len = (tg[0] * tg[0] + tg[1] * tg[1] + tg[2] * tg[2]).sqrt();
					let handed = tangents[ia][3];
					tangents.push(if len > 1e-8 {
						[tg[0] / len, tg[1] / len, tg[2] / len, handed]
					} else {
						tangents[ia]
					});
				}
				if has_colors {
					colors.push(lerp3(colors[ia], colors[ib]));
				}
				if has_uvs {
					uvs.push([
						uvs[ia][0] + (uvs[ib][0] - uvs[ia][0]) * t,
						uvs[ia][1] + (uvs[ib][1] - uvs[ia][1]) * t,
					]);
				}
				if has_biomes {
					biome_weights.push(biome_weights[ia] + (biome_weights[ib] - biome_weights[ia]) * t);
				}
				if has_joints {
					joints.push(if t < 0.5 { joints[ia] } else { joints[ib] });
				}
				if has_weights {
					weights.push([
						weights[ia][0] + (weights[ib][0] - weights[ia][0]) * t,
						weights[ia][1] + (weights[ib][1] - weights[ia][1]) * t,
						weights[ia][2] + (weights[ib][2] - weights[ia][2]) * t,
						weights[ia][3] + (weights[ib][3] - weights[ia][3]) * t,
					]);
				}
				edge_cache.insert((u, v), idx);
				Ok(idx)
			};

			let mut indices = Vec::with_capacity(sm.indices.len());
			let mut triple_junction_tris: Vec<([u32; 3], [u32; 3])> = Vec::new();
			for &tri in &sm.indices {
				let l0 = &labels[tri[0] as usize];
				let l1 = &labels[tri[1] as usize];
				let l2 = &labels[tri[2] as usize];
				let eq01 = l0 == l1;
				let eq12 = l1 == l2;
				let eq20 = l2 == l0;
				if eq01 && eq12 {
					indices.push(tri);
				} else if eq01 {
					// Lone vertex is tri[2]
					let i0 = tri[2];
					let i1 = tri[0];
					let i2 = tri[1];
					let m01 = interp_edge(i0, i1)?;
					let m02 = interp_edge(i0, i2)?;
					indices.push([i0, m01, m02]);
					indices.push([m01, i1, i2]);
					indices.push([m01, i2, m02]);
				} else if eq12 {
					// Lone vertex is tri[0]
					let i0 = tri[0];
					let i1 = tri[1];
					let i2 = tri[2];
					let m01 = interp_edge(i0, i1)?;
					let m02 = interp_edge(i0, i2)?;
					indices.push([i0, m01, m02]);
					indices.push([m01, i1, i2]);
					indices.push([m01, i2, m02]);
				} else if eq20 {
					// Lone vertex is tri[1]
					let i0 = tri[1];
					let i1 = tri[2];
					let i2 = tri[0];
					let m01 = interp_edge(i0, i1)?;
					let m02 = interp_edge(i0, i2)?;
					indices.push([i0, m01, m02]);
					indices.push([m01, i1, i2]);
					indices.push([m01, i2, m02]);
				} else {
					let m01 = interp_edge(tri[0], tri[1])?;
					let m12 = interp_edge(tri[1], tri[2])?;
					let m20 = interp_edge(tri[2], tri[0])?;
					triple_junction_tris.push((tri, [m01, m12, m20]));
				}
			}
			drop(interp_edge);
			for (tri, [m01, m12, m20]) in triple_junction_tris {
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				let avg3 = |a: [f32; 3], b: [f32; 3], c: [f32; 3]| {
					[
						(a[0] + b[0] + c[0]) / 3.0,
						(a[1] + b[1] + c[1]) / 3.0,
						(a[2] + b[2] + c[2]) / 3.0,
					]
				};
				let center = positions.len() as u32;
				positions.push(avg3(positions[i0], positions[i1], positions[i2]));
				if has_normals {
					let n = avg3(normals[i0], normals[i1], normals[i2]);
					let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
					normals.push(if len > 1e-8 {
						[n[0] / len, n[1] / len, n[2] / len]
					} else {
						normals[i0]
					});
				}
				if has_tangents {
					let tg = avg3(
						[tangents[i0][0], tangents[i0][1], tangents[i0][2]],
						[tangents[i1][0], tangents[i1][1], tangents[i1][2]],
						[tangents[i2][0], tangents[i2][1], tangents[i2][2]],
					);
					let len = (tg[0] * tg[0] + tg[1] * tg[1] + tg[2] * tg[2]).sqrt();
					let handed = tangents[i0][3];
					tangents.push(if len > 1e-8 {
						[tg[0] / len, tg[1] / len, tg[2] / len, handed]
					} else {
						tangents[i0]
					});
				}
				if has_colors {
					colors.push(avg3(colors[i0], colors[i1], colors[i2]));
				}
				if has_uvs {
					uvs.push([
						(uvs[i0][0] + uvs[i1][0] + uvs[i2][0]) / 3.0,
						(uvs[i0][1] + uvs[i1][1] + uvs[i2][1]) / 3.0,
					]);
				}
				if has_biomes {
					biome_weights.push((biome_weights[i0] + biome_weights[i1] + biome_weights[i2]) / 3.0);
				}
				if has_joints {
					joints.push(joints[i0]);
				}
				if has_weights {
					weights.push([
						(weights[i0][0] + weights[i1][0] + weights[i2][0]) / 3.0,
						(weights[i0][1] + weights[i1][1] + weights[i2][1]) / 3.0,
						(weights[i0][2] + weights[i1][2] + weights[i2][2]) / 3.0,
						(weights[i0][3] + weights[i1][3] + weights[i2][3]) / 3.0,
					]);
				}
				indices.push([tri[0], m01, center]);
				indices.push([m01, tri[1], center]);
				indices.push([tri[1], m12, center]);
				indices.push([m12, tri[2], center]);
				indices.push([tri[2], m20, center]);
				indices.push([m20, tri[0], center]);
			}

			out_submeshes.push(SubMesh {
				positions,
				normals,
				tangents,
				colors,
				uvs,
				biome_weights,
				joints,
				weights,
				skin_index: sm.skin_index,
				indices,
				material: sm.material.clone(),
				texture: sm.texture.clone(),
				sdf_info: sm.sdf_info,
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

	/// Computes aggregate geometric statistics across all submeshes (area-weighted centroid,
	/// area-weighted unit normal, bounding box, total surface area, vertex & triangle counts).
	pub fn surface_stats(&self) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3], f32, usize, usize) {
		let (min, max) = self.bounds();
		let mut area_sum = 0.0f64;
		let mut centroid_acc = [0.0f64; 3];
		let mut normal_acc = [0.0f64; 3];
		let mut vert_count = 0usize;
		let mut tri_count = 0usize;
		for sm in &self.submeshes {
			vert_count += sm.positions.len();
			tri_count += sm.indices.len();
			for tri in &sm.indices {
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				if i0 >= sm.positions.len() || i1 >= sm.positions.len() || i2 >= sm.positions.len() {
					continue;
				}
				let p0 = sm.positions[i0];
				let p1 = sm.positions[i1];
				let p2 = sm.positions[i2];
				let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
				let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
				let cx = (e1[1] * e2[2] - e1[2] * e2[1]) as f64;
				let cy = (e1[2] * e2[0] - e1[0] * e2[2]) as f64;
				let cz = (e1[0] * e2[1] - e1[1] * e2[0]) as f64;
				let doubled_area = (cx * cx + cy * cy + cz * cz).sqrt();
				if doubled_area > 1e-12 {
					let area = 0.5 * doubled_area;
					area_sum += area;
					centroid_acc[0] += ((p0[0] + p1[0] + p2[0]) as f64 / 3.0) * area;
					centroid_acc[1] += ((p0[1] + p1[1] + p2[1]) as f64 / 3.0) * area;
					centroid_acc[2] += ((p0[2] + p1[2] + p2[2]) as f64 / 3.0) * area;
					normal_acc[0] += cx * 0.5;
					normal_acc[1] += cy * 0.5;
					normal_acc[2] += cz * 0.5;
				}
			}
		}
		let center = if area_sum > 1e-12 {
			[
				(centroid_acc[0] / area_sum) as f32,
				(centroid_acc[1] / area_sum) as f32,
				(centroid_acc[2] / area_sum) as f32,
			]
		} else {
			[
				0.5 * (min[0] + max[0]),
				0.5 * (min[1] + max[1]),
				0.5 * (min[2] + max[2]),
			]
		};
		let nlen = (normal_acc[0] * normal_acc[0]
			+ normal_acc[1] * normal_acc[1]
			+ normal_acc[2] * normal_acc[2])
			.sqrt();
		let normal = if nlen > 1e-12 {
			[
				(normal_acc[0] / nlen) as f32,
				(normal_acc[1] / nlen) as f32,
				(normal_acc[2] / nlen) as f32,
			]
		} else {
			[0.0, 1.0, 0.0]
		};
		(center, normal, min, max, area_sum as f32, vert_count, tri_count)
	}

	/// Collapses all submeshes into a single submesh (one GLB draw call/material)
	/// while preserving split vertices, seam normals, attributes, and per-triangle zones.
	/// When `weld_epsilon > 0`, coincident vertices within Euclidean distance `weld_epsilon`
	/// are welded together (union-find on a spatial hash grid), degenerate triangles are dropped,
	/// and welded vertices receive averaged smooth normals from all incident triangles.
	pub fn merge_submeshes(&self, name: Option<String>, weld_epsilon: f32) -> Self {
		let Some(first) = self.submeshes.first() else {
			return self.clone();
		};
		if self.submeshes.len() == 1 && weld_epsilon <= 0.0 {
			let mut out = self.clone();
			if let Some(n) = name.filter(|s| !s.is_empty()) {
				out.submeshes[0].material.name = Some(n);
			}
			return out;
		}
		let any_normals = self.submeshes.iter().any(|s| s.normals.len() == s.positions.len() && !s.positions.is_empty());
		let any_tangents = self.submeshes.iter().any(|s| s.tangents.len() == s.positions.len() && !s.positions.is_empty());
		let any_colors = self.submeshes.iter().any(|s| s.colors.len() == s.positions.len() && !s.positions.is_empty());
		let any_uvs = self.submeshes.iter().any(|s| s.uvs.len() == s.positions.len() && !s.positions.is_empty());
		let any_biomes = self.submeshes.iter().any(|s| s.biome_weights.len() == s.positions.len() && !s.positions.is_empty());
		let any_joints = self.submeshes.iter().any(|s| s.joints.len() == s.positions.len() && !s.positions.is_empty());
		let any_weights = self.submeshes.iter().any(|s| s.weights.len() == s.positions.len() && !s.positions.is_empty());

		let mut positions = Vec::new();
		let mut normals = Vec::new();
		let mut tangents = Vec::new();
		let mut colors = Vec::new();
		let mut uvs = Vec::new();
		let mut biome_weights = Vec::new();
		let mut joints = Vec::new();
		let mut weights = Vec::new();
		let mut indices = Vec::new();
		let mut zone_map: std::collections::BTreeMap<String, Vec<[usize; 2]>> =
			std::collections::BTreeMap::new();

		for sm in &self.submeshes {
			let v_off = positions.len() as u32;
			let t_off = indices.len();
			let n = sm.positions.len();
			positions.extend_from_slice(&sm.positions);
			if any_normals {
				if sm.normals.len() == n {
					normals.extend_from_slice(&sm.normals);
				} else if !sm.indices.is_empty() {
					normals.extend(Self::compute_smooth_normals(&sm.positions, &sm.indices));
				} else {
					normals.resize(normals.len() + n, [0.0, 1.0, 0.0]);
				}
			}
			if any_tangents {
				if sm.tangents.len() == n {
					tangents.extend_from_slice(&sm.tangents);
				} else {
					tangents.resize(tangents.len() + n, [1.0, 0.0, 0.0, 1.0]);
				}
			}
			if any_colors {
				if sm.colors.len() == n {
					colors.extend_from_slice(&sm.colors);
				} else {
					colors.resize(colors.len() + n, [1.0, 1.0, 1.0]);
				}
			}
			if any_uvs {
				if sm.uvs.len() == n {
					uvs.extend_from_slice(&sm.uvs);
				} else {
					uvs.resize(uvs.len() + n, [0.0, 0.0]);
				}
			}
			if any_biomes {
				if sm.biome_weights.len() == n {
					biome_weights.extend_from_slice(&sm.biome_weights);
				} else {
					biome_weights.resize(biome_weights.len() + n, 0.0);
				}
			}
			if any_joints {
				if sm.joints.len() == n {
					joints.extend_from_slice(&sm.joints);
				} else {
					joints.resize(joints.len() + n, [0, 0, 0, 0]);
				}
			}
			if any_weights {
				if sm.weights.len() == n {
					weights.extend_from_slice(&sm.weights);
				} else {
					weights.resize(weights.len() + n, [0.0, 0.0, 0.0, 0.0]);
				}
			}
			for tri in &sm.indices {
				indices.push([tri[0] + v_off, tri[1] + v_off, tri[2] + v_off]);
			}
			if !sm.zones.is_empty() {
				for z in &sm.zones {
					let entry = zone_map.entry(z.name.clone()).or_default();
					for r in &z.ranges {
						entry.push([r[0] + t_off, r[1] + t_off]);
					}
				}
			} else if let Some(ref sm_name) = sm.material.name {
				if !sm.indices.is_empty() {
					zone_map
						.entry(sm_name.clone())
						.or_default()
						.push([t_off, t_off + sm.indices.len()]);
				}
			}
		}

		let mut zones = zone_map
			.into_iter()
			.map(|(zname, ranges)| ZoneRange { name: zname, ranges })
			.collect::<Vec<_>>();
		let mut material = first.material.clone();
		if let Some(n) = name.filter(|s| !s.is_empty()) {
			material.name = Some(n);
		}
		if weld_epsilon > 0.0 && !positions.is_empty() {
			let inv_eps = 1.0 / weld_epsilon;
			let eps_sq = weld_epsilon * weld_epsilon;
			let n_verts = positions.len();
			let mut parent: Vec<usize> = (0..n_verts).collect();
			fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
				while parent[x] != x {
					parent[x] = parent[parent[x]];
					x = parent[x];
				}
				x
			}
			let mut grid: std::collections::HashMap<(i64, i64, i64), Vec<usize>> =
				std::collections::HashMap::with_capacity(n_verts);
			for (i, p) in positions.iter().enumerate() {
				let cx = (p[0] * inv_eps).floor() as i64;
				let cy = (p[1] * inv_eps).floor() as i64;
				let cz = (p[2] * inv_eps).floor() as i64;
				for dx in -1..=1 {
					for dy in -1..=1 {
						for dz in -1..=1 {
							if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
								for &j in bucket {
									let q = positions[j];
									let ddx = p[0] - q[0];
									let ddy = p[1] - q[1];
									let ddz = p[2] - q[2];
									if ddx * ddx + ddy * ddy + ddz * ddz <= eps_sq {
										let ri = uf_find(&mut parent, i);
										let rj = uf_find(&mut parent, j);
										if ri != rj {
											if ri < rj {
												parent[rj] = ri;
											} else {
												parent[ri] = rj;
											}
										}
									}
								}
							}
						}
					}
				}
				grid.entry((cx, cy, cz)).or_default().push(i);
			}
			let mut cluster_size = vec![0usize; n_verts];
			for i in 0..n_verts {
				let r = uf_find(&mut parent, i);
				cluster_size[r] += 1;
			}
			let mut remap = vec![u32::MAX; n_verts];
			let mut new_positions = Vec::with_capacity(n_verts);
			let mut new_normals = if any_normals { Vec::with_capacity(n_verts) } else { Vec::new() };
			let mut new_tangents = if any_tangents { Vec::with_capacity(n_verts) } else { Vec::new() };
			let mut new_colors = if any_colors { Vec::with_capacity(n_verts) } else { Vec::new() };
			let mut new_uvs = if any_uvs { Vec::with_capacity(n_verts) } else { Vec::new() };
			let mut new_biomes = if any_biomes { Vec::with_capacity(n_verts) } else { Vec::new() };
			let mut new_joints = if any_joints { Vec::with_capacity(n_verts) } else { Vec::new() };
			let mut new_weights = if any_weights { Vec::with_capacity(n_verts) } else { Vec::new() };
			let mut is_welded = Vec::with_capacity(n_verts);

			for i in 0..n_verts {
				let r = uf_find(&mut parent, i);
				if remap[r] == u32::MAX {
					let id = new_positions.len() as u32;
					remap[r] = id;
					new_positions.push(positions[r]);
					if any_normals { new_normals.push(normals[r]); }
					if any_tangents { new_tangents.push(tangents[r]); }
					if any_colors { new_colors.push(colors[r]); }
					if any_uvs { new_uvs.push(uvs[r]); }
					if any_biomes { new_biomes.push(biome_weights[r]); }
					if any_joints { new_joints.push(joints[r]); }
					if any_weights { new_weights.push(weights[r]); }
					is_welded.push(cluster_size[r] > 1);
				}
				remap[i] = remap[r];
			}

			let mut new_indices = Vec::with_capacity(indices.len());
			let mut tri_remap = Vec::with_capacity(indices.len());
			let mut accum_normals = vec![[0.0f32; 3]; new_positions.len()];
			for tri in &indices {
				let a = remap[tri[0] as usize];
				let b = remap[tri[1] as usize];
				let c = remap[tri[2] as usize];
				if a == b || b == c || c == a {
					tri_remap.push(None);
					continue;
				}
				tri_remap.push(Some(new_indices.len()));
				new_indices.push([a, b, c]);
				let pa = new_positions[a as usize];
				let pb = new_positions[b as usize];
				let pc = new_positions[c as usize];
				let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
				let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
				let fn_dir = [
					e1[1] * e2[2] - e1[2] * e2[1],
					e1[2] * e2[0] - e1[0] * e2[2],
					e1[0] * e2[1] - e1[1] * e2[0],
				];
				for idx in [a as usize, b as usize, c as usize] {
					accum_normals[idx][0] += fn_dir[0];
					accum_normals[idx][1] += fn_dir[1];
					accum_normals[idx][2] += fn_dir[2];
				}
			}
			let dropped_any = new_indices.len() != indices.len();
			zones = if dropped_any {
				zones
					.into_iter()
					.filter_map(|z| {
						let mut remapped_ranges: Vec<[usize; 2]> = Vec::new();
						for [s, e] in z.ranges {
							for old_ti in s..e.min(tri_remap.len()) {
								if let Some(new_ti) = tri_remap[old_ti] {
									if let Some(last) = remapped_ranges.last_mut() {
										if last[1] == new_ti {
											last[1] = new_ti + 1;
											continue;
										}
									}
									remapped_ranges.push([new_ti, new_ti + 1]);
								}
							}
						}
						if remapped_ranges.is_empty() {
							None
						} else {
							Some(ZoneRange { name: z.name, ranges: remapped_ranges })
						}
					})
					.collect()
			} else {
				zones
			};
			if !any_normals {
				new_normals = vec![[0.0, 1.0, 0.0]; new_positions.len()];
			}
			for (idx, acc) in accum_normals.iter().enumerate() {
				if is_welded[idx] || !any_normals {
					let len = (acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]).sqrt();
					if len > 1e-8 {
						new_normals[idx] = [acc[0] / len, acc[1] / len, acc[2] / len];
					}
				}
			}
			positions = new_positions;
			normals = new_normals;
			tangents = new_tangents;
			colors = new_colors;
			uvs = new_uvs;
			biome_weights = new_biomes;
			joints = new_joints;
			weights = new_weights;
			indices = new_indices;
		}
		Self {
			submeshes: vec![SubMesh {
				positions,
				normals,
				tangents,
				colors,
				uvs,
				biome_weights,
				joints,
				weights,
				skin_index: first.skin_index,
				indices,
				material,
				texture: first.texture.clone(),
				sdf_info: first.sdf_info,
				instance_transforms: first.instance_transforms.clone(),
				instance_colors: first.instance_colors.clone(),
				instance_normals: first.instance_normals.clone(),
				instance_joints: first.instance_joints.clone(),
				instance_weights: first.instance_weights.clone(),
				zones,
			}],
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		}
	}

	/// Offsets open boundary vertices of each submesh inward along the surface tangent plane
	/// by `distance` (negative values push outward). Inward displacements are clamped safely
	/// against adjacent edge lengths so sharp corners stay non-inverted.
	pub fn inset_surface(&self, distance: f32) -> Self {
		let mut out = self.clone();
		if distance.abs() <= 1e-8 {
			return out;
		}
		for sm in &mut out.submeshes {
			let n_verts = sm.positions.len();
			if n_verts == 0 || sm.indices.is_empty() {
				continue;
			}
			let mut edge_counts: std::collections::HashMap<(u32, u32), (usize, u32, u32, [f32; 3])> =
				std::collections::HashMap::new();
			let mut min_edge = vec![f32::INFINITY; n_verts];

			for tri in &sm.indices {
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				if i0 >= n_verts || i1 >= n_verts || i2 >= n_verts {
					continue;
				}
				let p0 = sm.positions[i0];
				let p1 = sm.positions[i1];
				let p2 = sm.positions[i2];
				let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
				let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
				let fnx = e1[1] * e2[2] - e1[2] * e2[1];
				let fny = e1[2] * e2[0] - e1[0] * e2[2];
				let fnz = e1[0] * e2[1] - e1[1] * e2[0];
				let flen = (fnx * fnx + fny * fny + fnz * fnz).sqrt();
				let fnorm = if flen > 1e-10 {
					[fnx / flen, fny / flen, fnz / flen]
				} else {
					[0.0, 1.0, 0.0]
				};
				let pairs = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
				for (a, b) in pairs {
					let pa = sm.positions[a as usize];
					let pb = sm.positions[b as usize];
					let d = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
					let elen = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
					if elen > 1e-8 {
						min_edge[a as usize] = min_edge[a as usize].min(elen);
						min_edge[b as usize] = min_edge[b as usize].min(elen);
					}
					let key = if a < b { (a, b) } else { (b, a) };
					edge_counts
						.entry(key)
						.and_modify(|e| e.0 += 1)
						.or_insert((1, a, b, fnorm));
				}
			}

			let mut push = vec![[0.0f32; 3]; n_verts];
			let mut counts = vec![0usize; n_verts];
			for (_, (count, a, b, fnorm)) in edge_counts {
				if count != 1 {
					continue;
				}
				let pa = sm.positions[a as usize];
				let pb = sm.positions[b as usize];
				let ed = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
				// CCW outward-facing winding: `fnorm x edge_dir` points into the triangle interior.
				let ix = fnorm[1] * ed[2] - fnorm[2] * ed[1];
				let iy = fnorm[2] * ed[0] - fnorm[0] * ed[2];
				let iz = fnorm[0] * ed[1] - fnorm[1] * ed[0];
				let ilen = (ix * ix + iy * iy + iz * iz).sqrt();
				if ilen > 1e-8 {
					let u = [ix / ilen, iy / ilen, iz / ilen];
					for vi in [a as usize, b as usize] {
						push[vi][0] += u[0];
						push[vi][1] += u[1];
						push[vi][2] += u[2];
						counts[vi] += 1;
					}
				}
			}

			for i in 0..n_verts {
				if counts[i] == 0 {
					continue;
				}
				let px = push[i][0];
				let py = push[i][1];
				let pz = push[i][2];
				let plen = (px * px + py * py + pz * pz).sqrt();
				if plen <= 1e-8 {
					continue;
				}
				let max_step = if distance > 0.0 && min_edge[i].is_finite() {
					distance.min(min_edge[i] * 0.45)
				} else {
					distance
				};
				let s = max_step / plen;
				sm.positions[i][0] += px * s;
				sm.positions[i][1] += py * s;
				sm.positions[i][2] += pz * s;
			}
			sm.tangents.clear();
		}
		out.recompute_smooth_normals();
		out
	}

	/// Computes exact Euclidean distance from each vertex in `sm` to the nearest open
	/// boundary or zone-seam edge (`1000.0` when the submesh is closed and unzoned).
	/// Uses a segment BVH so large meshes run in O(V log E) instead of O(V * E).
	pub fn submesh_border_distances(sm: &SubMesh) -> Vec<f32> {
		let n_verts = sm.positions.len();
		if n_verts == 0 || sm.indices.is_empty() {
			return vec![1000.0; n_verts];
		}
		let mut tri_zones = vec![""; sm.indices.len()];
		for zr in &sm.zones {
			for &[start, end] in &zr.ranges {
				let s = start.min(tri_zones.len());
				let e = end.min(tri_zones.len());
				for ti in s..e {
					tri_zones[ti] = zr.name.as_str();
				}
			}
		}
		let mut edge_map: std::collections::HashMap<(u32, u32), (usize, &str)> =
			std::collections::HashMap::new();
		for (ti, tri) in sm.indices.iter().enumerate() {
			let zname = tri_zones[ti];
			for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
				let key = if a < b { (a, b) } else { (b, a) };
				edge_map
					.entry(key)
					.and_modify(|e| {
						if e.1 != zname {
							e.0 = usize::MAX;
						} else if e.0 != usize::MAX {
							e.0 += 1;
						}
					})
					.or_insert((1, zname));
			}
		}
		let mut border_edges: Vec<([f32; 3], [f32; 3])> = edge_map
			.into_iter()
			.filter(|(_, (count, _))| *count == 1 || *count == usize::MAX)
			.map(|((a, b), _)| (sm.positions[a as usize], sm.positions[b as usize]))
			.collect();
		if border_edges.is_empty() {
			return vec![1000.0; n_verts];
		}

		struct EdgeBvhNode {
			min: [f32; 3],
			max: [f32; 3],
			left_or_start: usize,
			right_or_count: usize,
			is_leaf: bool,
		}
		fn build_edge_bvh(
			edges: &mut [([f32; 3], [f32; 3])],
			start: usize,
			end: usize,
			nodes: &mut Vec<EdgeBvhNode>,
		) -> usize {
			let mut min = [f32::INFINITY; 3];
			let mut max = [f32::NEG_INFINITY; 3];
			for &(a, b) in &edges[start..end] {
				for k in 0..3 {
					min[k] = min[k].min(a[k]).min(b[k]);
					max[k] = max[k].max(a[k]).max(b[k]);
				}
			}
			let node_idx = nodes.len();
			let count = end - start;
			if count <= 8 {
				nodes.push(EdgeBvhNode {
					min,
					max,
					left_or_start: start,
					right_or_count: count,
					is_leaf: true,
				});
				return node_idx;
			}
			let extents = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
			let axis = if extents[0] >= extents[1] && extents[0] >= extents[2] {
				0
			} else if extents[1] >= extents[2] {
				1
			} else {
				2
			};
			let mid = start + count / 2;
			edges[start..end].select_nth_unstable_by(mid - start, |ea, eb| {
				let ca = ea.0[axis] + ea.1[axis];
				let cb = eb.0[axis] + eb.1[axis];
				ca.partial_cmp(&cb).unwrap_or(std::cmp::Ordering::Equal)
			});
			nodes.push(EdgeBvhNode {
				min,
				max,
				left_or_start: 0,
				right_or_count: 0,
				is_leaf: false,
			});
			let left = build_edge_bvh(edges, start, mid, nodes);
			let right = build_edge_bvh(edges, mid, end, nodes);
			nodes[node_idx].left_or_start = left;
			nodes[node_idx].right_or_count = right;
			node_idx
		}
		#[inline]
		fn point_aabb_dist_sq(p: [f32; 3], min: [f32; 3], max: [f32; 3]) -> f32 {
			let dx = if p[0] < min[0] {
				min[0] - p[0]
			} else if p[0] > max[0] {
				p[0] - max[0]
			} else {
				0.0
			};
			let dy = if p[1] < min[1] {
				min[1] - p[1]
			} else if p[1] > max[1] {
				p[1] - max[1]
			} else {
				0.0
			};
			let dz = if p[2] < min[2] {
				min[2] - p[2]
			} else if p[2] > max[2] {
				p[2] - max[2]
			} else {
				0.0
			};
			dx * dx + dy * dy + dz * dz
		}
		#[inline]
		fn point_segment_dist_sq(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> f32 {
			let abx = b[0] - a[0];
			let aby = b[1] - a[1];
			let abz = b[2] - a[2];
			let denom = abx * abx + aby * aby + abz * abz;
			let t = if denom > 1e-12 {
				(((p[0] - a[0]) * abx + (p[1] - a[1]) * aby + (p[2] - a[2]) * abz) / denom)
					.clamp(0.0, 1.0)
			} else {
				0.0
			};
			let dx = p[0] - (a[0] + abx * t);
			let dy = p[1] - (a[1] + aby * t);
			let dz = p[2] - (a[2] + abz * t);
			dx * dx + dy * dy + dz * dz
		}

		let edge_count = border_edges.len();
		let mut bvh_nodes: Vec<EdgeBvhNode> = Vec::with_capacity(edge_count);
		let root = build_edge_bvh(&mut border_edges, 0, edge_count, &mut bvh_nodes);

		let mut stack: Vec<usize> = Vec::with_capacity(64);
		sm.positions
			.iter()
			.map(|&p| {
				let mut best_sq = f32::INFINITY;
				stack.clear();
				stack.push(root);
				while let Some(ni) = stack.pop() {
					let node = &bvh_nodes[ni];
					if point_aabb_dist_sq(p, node.min, node.max) >= best_sq {
						continue;
					}
					if node.is_leaf {
						let end = node.left_or_start + node.right_or_count;
						for &(a, b) in &border_edges[node.left_or_start..end] {
							let d2 = point_segment_dist_sq(p, a, b);
							if d2 < best_sq {
								best_sq = d2;
							}
						}
					} else {
						let l = node.left_or_start;
						let r = node.right_or_count;
						let dl = point_aabb_dist_sq(p, bvh_nodes[l].min, bvh_nodes[l].max);
						let dr = point_aabb_dist_sq(p, bvh_nodes[r].min, bvh_nodes[r].max);
						if dl < dr {
							if dr < best_sq {
								stack.push(r);
							}
							if dl < best_sq {
								stack.push(l);
							}
						} else {
							if dl < best_sq {
								stack.push(l);
							}
							if dr < best_sq {
								stack.push(r);
							}
						}
					}
				}
				best_sq.sqrt()
			})
			.collect()
	}

	/// Splits each submesh into separate named submeshes by evaluating `region_fn` at each
	/// triangle's centroid `(position[, normal[, uv]])`, preserving original smooth welded
	/// normals, tangents, colors, UVs, and skin weights across the region boundaries.
	pub fn split_by_region(
		&self,
		mut region_fn: impl FnMut([f32; 3], [f32; 3], [f32; 2]) -> std::result::Result<String, String>,
	) -> std::result::Result<Self, String> {
		let mut out_submeshes = Vec::new();
		for sm in &self.submeshes {
			if sm.positions.is_empty() || sm.indices.is_empty() {
				out_submeshes.push(sm.clone());
				continue;
			}
			let has_normals = sm.normals.len() == sm.positions.len();
			let has_uvs = sm.uvs.len() == sm.positions.len();
			let mut groups: std::collections::BTreeMap<String, Vec<[u32; 3]>> =
				std::collections::BTreeMap::new();
			for tri in &sm.indices {
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				if i0 >= sm.positions.len() || i1 >= sm.positions.len() || i2 >= sm.positions.len() {
					continue;
				}
				let p0 = sm.positions[i0];
				let p1 = sm.positions[i1];
				let p2 = sm.positions[i2];
				let centroid = [
					(p0[0] + p1[0] + p2[0]) / 3.0,
					(p0[1] + p1[1] + p2[1]) / 3.0,
					(p0[2] + p1[2] + p2[2]) / 3.0,
				];
				let norm = if has_normals {
					let n0 = sm.normals[i0];
					let n1 = sm.normals[i1];
					let n2 = sm.normals[i2];
					let avg = [
						(n0[0] + n1[0] + n2[0]) / 3.0,
						(n0[1] + n1[1] + n2[1]) / 3.0,
						(n0[2] + n1[2] + n2[2]) / 3.0,
					];
					let len = (avg[0] * avg[0] + avg[1] * avg[1] + avg[2] * avg[2]).sqrt();
					if len > 1e-8 {
						[avg[0] / len, avg[1] / len, avg[2] / len]
					} else {
						[0.0, 1.0, 0.0]
					}
				} else {
					[0.0, 1.0, 0.0]
				};
				let uv = if has_uvs {
					let u0 = sm.uvs[i0];
					let u1 = sm.uvs[i1];
					let u2 = sm.uvs[i2];
					[(u0[0] + u1[0] + u2[0]) / 3.0, (u0[1] + u1[1] + u2[1]) / 3.0]
				} else {
					[0.0, 0.0]
				};
				let region_name = region_fn(centroid, norm, uv)?;
				groups.entry(region_name).or_default().push(*tri);
			}
			for (region_name, tris) in groups {
				let mut remap: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
				let mut positions = Vec::new();
				let mut normals = Vec::new();
				let mut tangents = Vec::new();
				let mut colors = Vec::new();
				let mut uvs = Vec::new();
				let mut biome_weights = Vec::new();
				let mut joints = Vec::new();
				let mut weights = Vec::new();
				let has_normals = sm.normals.len() == sm.positions.len();
				let has_tangents = sm.tangents.len() == sm.positions.len();
				let has_colors = sm.colors.len() == sm.positions.len();
				let has_uvs = sm.uvs.len() == sm.positions.len();
				let has_biomes = sm.biome_weights.len() == sm.positions.len();
				let has_joints = sm.joints.len() == sm.positions.len();
				let has_weights = sm.weights.len() == sm.positions.len();
				let mut new_indices = Vec::with_capacity(tris.len());
				for tri in tris {
					let mut out_tri = [0u32; 3];
					for k in 0..3 {
						let old_idx = tri[k];
						let new_idx = *remap.entry(old_idx).or_insert_with(|| {
							let idx = positions.len() as u32;
							let oi = old_idx as usize;
							positions.push(sm.positions[oi]);
							if has_normals {
								normals.push(sm.normals[oi]);
							}
							if has_tangents {
								tangents.push(sm.tangents[oi]);
							}
							if has_colors {
								colors.push(sm.colors[oi]);
							}
							if has_uvs {
								uvs.push(sm.uvs[oi]);
							}
							if has_biomes {
								biome_weights.push(sm.biome_weights[oi]);
							}
							if has_joints {
								joints.push(sm.joints[oi]);
							}
							if has_weights {
								weights.push(sm.weights[oi]);
							}
							idx
						});
						out_tri[k] = new_idx;
					}
					new_indices.push(out_tri);
				}
				let mut mat = sm.material.clone();
				mat.name = Some(region_name);
				out_submeshes.push(SubMesh {
					positions,
					normals,
					tangents,
					colors,
					uvs,
					biome_weights,
					joints,
					weights,
					skin_index: sm.skin_index,
					indices: new_indices,
					material: mat,
					texture: sm.texture.clone(),
					sdf_info: sm.sdf_info,
					instance_transforms: sm.instance_transforms.clone(),
					instance_colors: sm.instance_colors.clone(),
					instance_normals: sm.instance_normals.clone(),
					instance_joints: sm.instance_joints.clone(),
					instance_weights: sm.instance_weights.clone(),
					zones: sm.zones.clone(),
				});
			}
		}
		Ok(Self {
			submeshes: out_submeshes,
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		})
	}

	/// Area-weighted triangle sampling returning enriched surface samples containing
	/// all `Frame` fields (`tangent` = outward surface normal, matching `snap_to` and `place`)
	/// plus barycentrically interpolated `uv` and `color`.
	pub fn sample_surface<'t, C>(
		&self,
		count: usize,
		seed: i64,
		min_spacing: f32,
		context: &mut C,
		mut density: Option<&mut (dyn FnMut(&mut C, [f32; 3], [f32; 3]) -> Result<'t, f32> + '_)>,
		mut flow: Option<&mut (dyn FnMut(&mut C, [f32; 3], [f32; 3]) -> Result<'t, [f32; 3]> + '_)>,
	) -> Result<'t, Vec<SurfaceSample>> {
		use std::collections::HashMap;
		if count == 0 {
			return Ok(Vec::new());
		}
		let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
		let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
		let cross = |a: [f32; 3], b: [f32; 3]| {
			[
				a[1] * b[2] - a[2] * b[1],
				a[2] * b[0] - a[0] * b[2],
				a[0] * b[1] - a[1] * b[0],
			]
		};
		struct SampleTri {
			a: [f32; 3],
			b: [f32; 3],
			c: [f32; 3],
			normal: [f32; 3],
			uv0: [f32; 2],
			uv1: [f32; 2],
			uv2: [f32; 2],
			color0: [f32; 3],
			color1: [f32; 3],
			color2: [f32; 3],
		}
		let mut tris: Vec<SampleTri> = Vec::new();
		let mut cdf: Vec<f32> = Vec::new();
		let mut total_area = 0.0f32;
		for sm in &self.submeshes {
			let has_uvs = sm.uvs.len() == sm.positions.len();
			let has_colors = sm.colors.len() == sm.positions.len();
			for tri in &sm.indices {
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				if i0 >= sm.positions.len() || i1 >= sm.positions.len() || i2 >= sm.positions.len() {
					continue;
				}
				let (a, b, c) = (sm.positions[i0], sm.positions[i1], sm.positions[i2]);
				let n = cross(sub(b, a), sub(c, a));
				let len = dot(n, n).sqrt();
				if len <= 1e-10 {
					continue;
				}
				let area = 0.5 * len;
				total_area += area;
				tris.push(SampleTri {
					a,
					b,
					c,
					normal: [n[0] / len, n[1] / len, n[2] / len],
					uv0: if has_uvs { sm.uvs[i0] } else { [0.0, 0.0] },
					uv1: if has_uvs { sm.uvs[i1] } else { [0.0, 0.0] },
					uv2: if has_uvs { sm.uvs[i2] } else { [0.0, 0.0] },
					color0: if has_colors { sm.colors[i0] } else { [1.0, 1.0, 1.0] },
					color1: if has_colors { sm.colors[i1] } else { [1.0, 1.0, 1.0] },
					color2: if has_colors { sm.colors[i2] } else { [1.0, 1.0, 1.0] },
				});
				cdf.push(total_area);
			}
		}
		if tris.is_empty() || total_area <= 0.0 {
			return Ok(Vec::new());
		}

		// Simple deterministic SplitMix64 PRNG.
		let mut rng_state = (seed as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
		let mut next_u64 = || -> u64 {
			rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
			let mut z = rng_state;
			z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
			z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
			z ^ (z >> 31)
		};
		let mut next_f32 = || -> f32 { ((next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32)) };

		let use_spacing = min_spacing > 1e-5;
		let has_density = density.is_some();
		let inv_cell = if use_spacing { 1.0 / min_spacing } else { 0.0 };
		let min_dist_sq = min_spacing * min_spacing;
		let mut grid: HashMap<(i32, i32, i32), Vec<[f32; 3]>> = HashMap::new();
		let mut out = Vec::with_capacity(count);
		let attempt_multiplier = if use_spacing || has_density { 32 } else { 1 };
		let max_attempts = count.saturating_mul(attempt_multiplier).max(count);

		for _ in 0..max_attempts {
			if out.len() >= count {
				break;
			}
			let target = next_f32() * total_area;
			let idx = match cdf.binary_search_by(|area| area.total_cmp(&target)) {
				Ok(i) => i.min(tris.len() - 1),
				Err(i) => i.min(tris.len() - 1),
			};
			let tri = &tris[idx];
			let r1 = next_f32().sqrt();
			let r2 = next_f32();
			let w0 = 1.0 - r1;
			let w1 = r1 * (1.0 - r2);
			let w2 = r1 * r2;
			let pos = [
				tri.a[0] * w0 + tri.b[0] * w1 + tri.c[0] * w2,
				tri.a[1] * w0 + tri.b[1] * w1 + tri.c[1] * w2,
				tri.a[2] * w0 + tri.b[2] * w1 + tri.c[2] * w2,
			];
			if let Some(ref mut density_fn) = density {
				let keep_probability = density_fn(context, pos, tri.normal)?.clamp(0.0, 1.0);
				if next_f32() > keep_probability {
					continue;
				}
			}
			if use_spacing {
				let cell = (
					(pos[0] * inv_cell).floor() as i32,
					(pos[1] * inv_cell).floor() as i32,
					(pos[2] * inv_cell).floor() as i32,
				);
				let mut too_close = false;
				'neighbors: for dz in -1..=1 {
					for dy in -1..=1 {
						for dx in -1..=1 {
							if let Some(pts) = grid.get(&(cell.0 + dx, cell.1 + dy, cell.2 + dz)) {
								for q in pts {
									let ddx = pos[0] - q[0];
									let ddy = pos[1] - q[1];
									let ddz = pos[2] - q[2];
									if ddx * ddx + ddy * ddy + ddz * ddz < min_dist_sq {
										too_close = true;
										break 'neighbors;
									}
								}
							}
						}
					}
				}
				if too_close {
					continue;
				}
				grid.entry(cell).or_default().push(pos);
			}
			let uv = [
				tri.uv0[0] * w0 + tri.uv1[0] * w1 + tri.uv2[0] * w2,
				tri.uv0[1] * w0 + tri.uv1[1] * w1 + tri.uv2[1] * w2,
			];
			let color = [
				tri.color0[0] * w0 + tri.color1[0] * w1 + tri.color2[0] * w2,
				tri.color0[1] * w0 + tri.color1[1] * w1 + tri.color2[1] * w2,
				tri.color0[2] * w0 + tri.color1[2] * w1 + tri.color2[2] * w2,
			];
			let mut frame = crate::frame::Frame::from_tangent(pos, tri.normal, [1.0, 1.0, 1.0]);
			if let Some(ref mut flow_fn) = flow {
				let raw_flow = flow_fn(context, pos, tri.normal)?;
				let normal_dot = dot(raw_flow, tri.normal);
				let projected = [
					raw_flow[0] - tri.normal[0] * normal_dot,
					raw_flow[1] - tri.normal[1] * normal_dot,
					raw_flow[2] - tri.normal[2] * normal_dot,
				];
				let proj_len = dot(projected, projected).sqrt();
				if proj_len > 1e-6 {
					let flow_normal = [
						projected[0] / proj_len,
						projected[1] / proj_len,
						projected[2] / proj_len,
					];
					let binormal_raw = cross(tri.normal, flow_normal);
					let binormal_len = dot(binormal_raw, binormal_raw).sqrt().max(1e-8);
					frame.right = flow_normal;
					frame.forward = [
						binormal_raw[0] / binormal_len,
						binormal_raw[1] / binormal_len,
						binormal_raw[2] / binormal_len,
					];
				}
			}
			out.push(SurfaceSample { frame, uv, color });
		}
		Ok(out)
	}

	/// Extrudes closed open-boundary loops whose centroids fall inside `[min_bound, max_bound]`
	/// inward along `-dir` (where `dir` is `direction` if non-zero, else the loop's average
	/// vertex normal) by `depth`, optionally shrinking toward each loop centroid by `inset`
	/// over `steps` segments, and optionally capping the innermost ring.
	#[allow(clippy::too_many_arguments)]
	pub fn extrude_loop(
		&self,
		depth: f32,
		inset: f32,
		steps: usize,
		direction: [f32; 3],
		cap: bool,
		min_bound: [f32; 3],
		max_bound: [f32; 3],
	) -> Surface {
		let steps = steps.max(1);
		let dir_len = (direction[0] * direction[0]
			+ direction[1] * direction[1]
			+ direction[2] * direction[2])
			.sqrt();
		let fixed_dir = if dir_len > 1e-6 {
			Some([
				direction[0] / dir_len,
				direction[1] / dir_len,
				direction[2] / dir_len,
			])
		} else {
			None
		};

		let out_submeshes = self
			.submeshes
			.iter()
			.map(|sm| {
				if sm.positions.is_empty() || sm.indices.is_empty() {
					return sm.clone();
				}
				let nv = sm.positions.len();
				let has_normals = sm.normals.len() == nv;
				let has_tangents = sm.tangents.len() == nv;
				let has_colors = sm.colors.len() == nv;
				let has_uvs = sm.uvs.len() == nv;
				let has_biome = sm.biome_weights.len() == nv;
				let has_joints = sm.joints.len() == nv;
				let has_weights = sm.weights.len() == nv;

				// Collect directed boundary edges (u -> v where v -> u is absent).
				let mut directed: std::collections::HashSet<(u32, u32)> =
					std::collections::HashSet::with_capacity(sm.indices.len() * 3);
				for &[a, b, c] in &sm.indices {
					directed.insert((a, b));
					directed.insert((b, c));
					directed.insert((c, a));
				}
				let mut next_map: std::collections::HashMap<u32, Vec<u32>> =
					std::collections::HashMap::new();
				for &(u, v) in &directed {
					if !directed.contains(&(v, u)) {
						next_map.entry(u).or_default().push(v);
					}
				}
				if next_map.is_empty() {
					return sm.clone();
				}

				// Trace ordered boundary loops.
				let mut visited: std::collections::HashSet<(u32, u32)> =
					std::collections::HashSet::new();
				let mut loops: Vec<Vec<u32>> = Vec::new();
				let mut start_keys: Vec<u32> = next_map.keys().copied().collect();
				start_keys.sort_unstable();
				for start in start_keys {
					let targets = next_map[&start].clone();
					for first_next in targets {
						if visited.contains(&(start, first_next)) {
							continue;
						}
						let mut ring = vec![start];
						let mut cur = start;
						let mut nxt = first_next;
						let mut guard = 0usize;
						while guard < nv + 4 {
							guard += 1;
							visited.insert((cur, nxt));
							if nxt == start {
								break;
							}
							ring.push(nxt);
							let Some(cands) = next_map.get(&nxt) else {
								break;
							};
							let next_opt = cands
								.iter()
								.copied()
								.find(|&cand| !visited.contains(&(nxt, cand)));
							let Some(nn) = next_opt else {
								break;
							};
							cur = nxt;
							nxt = nn;
						}
						if ring.len() >= 3 {
							loops.push(ring);
						}
					}
				}

				let mut positions = sm.positions.clone();
				let mut normals = sm.normals.clone();
				let mut tangents = sm.tangents.clone();
				let mut colors = sm.colors.clone();
				let mut uvs = sm.uvs.clone();
				let mut biome_weights = sm.biome_weights.clone();
				let mut joints = sm.joints.clone();
				let mut weights = sm.weights.clone();
				let mut indices = sm.indices.clone();

				for ring in loops {
					let k = ring.len();
					let mut center = [0.0f32; 3];
					let mut avg_n = [0.0f32; 3];
					for &vi in &ring {
						let p = sm.positions[vi as usize];
						center[0] += p[0];
						center[1] += p[1];
						center[2] += p[2];
						if has_normals {
							let n = sm.normals[vi as usize];
							avg_n[0] += n[0];
							avg_n[1] += n[1];
							avg_n[2] += n[2];
						}
					}
					let inv_k = 1.0 / k as f32;
					center[0] *= inv_k;
					center[1] *= inv_k;
					center[2] *= inv_k;
					if center[0] < min_bound[0]
						|| center[0] > max_bound[0]
						|| center[1] < min_bound[1]
						|| center[1] > max_bound[1]
						|| center[2] < min_bound[2]
						|| center[2] > max_bound[2]
					{
						continue;
					}
					let dir = if let Some(fd) = fixed_dir {
						fd
					} else {
						let n_len = (avg_n[0] * avg_n[0]
							+ avg_n[1] * avg_n[1]
							+ avg_n[2] * avg_n[2])
							.sqrt();
						if n_len > 1e-6 {
							[avg_n[0] / n_len, avg_n[1] / n_len, avg_n[2] / n_len]
						} else {
							[0.0, 0.0, 1.0]
						}
					};

					let mut prev_ring = ring.clone();
					for step in 1..=steps {
						let t = step as f32 / steps as f32;
						let shrink = (1.0 - inset * t).max(0.05);
						let push = -depth * t;
						let mut next_ring = Vec::with_capacity(k);
						for &orig_vi in &ring {
							let p0 = sm.positions[orig_vi as usize];
							let px = center[0] + (p0[0] - center[0]) * shrink + dir[0] * push;
							let py = center[1] + (p0[1] - center[1]) * shrink + dir[1] * push;
							let pz = center[2] + (p0[2] - center[2]) * shrink + dir[2] * push;
							let new_vi = positions.len() as u32;
							positions.push([px, py, pz]);
							if has_normals {
								// Point collar normals gently inward toward the loop centroid.
								let dx = center[0] - p0[0];
								let dy = center[1] - p0[1];
								let dz = center[2] - p0[2];
								let dl = (dx * dx + dy * dy + dz * dz).sqrt();
								if dl > 1e-6 {
									let n0 = sm.normals[orig_vi as usize];
									let bx = n0[0] * 0.35 + (dx / dl) * 0.65;
									let by = n0[1] * 0.35 + (dy / dl) * 0.65;
									let bz = n0[2] * 0.35 + (dz / dl) * 0.65;
									let bl = (bx * bx + by * by + bz * bz).sqrt().max(1e-6);
									normals.push([bx / bl, by / bl, bz / bl]);
								} else {
									normals.push(sm.normals[orig_vi as usize]);
								}
							}
							if has_tangents {
								tangents.push(sm.tangents[orig_vi as usize]);
							}
							if has_colors {
								colors.push(sm.colors[orig_vi as usize]);
							}
							if has_uvs {
								uvs.push(sm.uvs[orig_vi as usize]);
							}
							if has_biome {
								biome_weights.push(sm.biome_weights[orig_vi as usize]);
							}
							if has_joints {
								joints.push(sm.joints[orig_vi as usize]);
							}
							if has_weights {
								weights.push(sm.weights[orig_vi as usize]);
							}
							next_ring.push(new_vi);
						}

						// Stitch watertight quad collar preserving boundary winding (v -> u).
						for i in 0..k {
							let i_next = (i + 1) % k;
							let u0 = prev_ring[i];
							let v0 = prev_ring[i_next];
							let u1 = next_ring[i];
							let v1 = next_ring[i_next];
							indices.push([v0, u0, u1]);
							indices.push([v0, u1, v1]);
						}
						prev_ring = next_ring;
					}

					if cap {
						let cap_vi = positions.len() as u32;
						let cap_pos = [
							center[0] - dir[0] * depth,
							center[1] - dir[1] * depth,
							center[2] - dir[2] * depth,
						];
						positions.push(cap_pos);
						if has_normals {
							normals.push(dir);
						}
						if has_tangents {
							tangents.push([1.0, 0.0, 0.0, 1.0]);
						}
						if has_colors {
							colors.push(sm.colors[ring[0] as usize]);
						}
						if has_uvs {
							uvs.push(sm.uvs[ring[0] as usize]);
						}
						if has_biome {
							biome_weights.push(sm.biome_weights[ring[0] as usize]);
						}
						if has_joints {
							joints.push(sm.joints[ring[0] as usize]);
						}
						if has_weights {
							weights.push(sm.weights[ring[0] as usize]);
						}
						for i in 0..k {
							let i_next = (i + 1) % k;
							indices.push([prev_ring[i_next], prev_ring[i], cap_vi]);
						}
					}
				}

				SubMesh {
					positions,
					normals,
					tangents,
					colors,
					uvs,
					biome_weights,
					joints,
					weights,
					skin_index: sm.skin_index,
					indices,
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

		Surface {
			submeshes: out_submeshes,
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		}
	}
}

#[cfg(test)]
mod cut_by_field_tests {
	use super::*;

	#[test]
	fn cuts_straddling_triangle_into_three_with_interpolated_attrs() {
		let surf = Surface::from_mesh(
			vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
			vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
			vec![[0, 1, 2]],
		);
		let cut = surf.cut_by_field(1.0, |p| Ok(p[0])).expect("cut succeeds");
		let sm = &cut.submeshes[0];
		assert_eq!(sm.indices.len(), 3);
		assert_eq!(sm.positions.len(), 5);
		// Midpoint on edge (0, 1) at x = 1.0, y = 0.0 should have color (0.5, 0.5, 0.0).
		let mid_01 = (3..5)
			.find(|&i| (sm.positions[i][1] - 0.0).abs() < 1e-6)
			.expect("edge (0, 1) midpoint present");
		assert!((sm.positions[mid_01][0] - 1.0).abs() < 1e-6);
		assert!((sm.colors[mid_01][0] - 0.5).abs() < 1e-6);
		assert!((sm.colors[mid_01][1] - 0.5).abs() < 1e-6);
	}

	#[test]
	fn unwrap_box_uvs_produces_valid_atlas_and_enables_texture_bake() {
		let v = [
			[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0],
			[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0],
		];
		let idx = [
			[0, 2, 1], [0, 3, 2],
			[4, 5, 6], [4, 6, 7],
			[0, 4, 7], [0, 7, 3],
			[1, 2, 6], [1, 6, 5],
			[3, 7, 6], [3, 6, 2],
			[0, 1, 5], [0, 5, 4],
		];
		let mut surf = Surface::from_mesh(v.to_vec(), vec![[0.5, 0.5, 0.5]; 8], idx.to_vec());
		surf.recompute_smooth_normals();
		// Zero-area UVs must fail texture bake cleanly instead of silently emitting no texture.
		let err = surf.bake(&[], true, 4, 0.25, 1.0, 0.002, AoTarget::Texture, 32, 0.0, 1, None, false);
		assert!(err.is_err());

		let unwrapped = surf.unwrap_box_uvs(0.02);
		let sm = &unwrapped.submeshes[0];
		assert_eq!(sm.uvs.len(), sm.positions.len());
		assert_eq!(sm.normals.len(), sm.positions.len());
		assert!(sm.uvs.iter().all(|uv| uv[0] >= 0.0 && uv[0] <= 1.0 && uv[1] >= 0.0 && uv[1] <= 1.0));
		let u_span = sm.uvs.iter().map(|uv| uv[0]).fold(f32::NEG_INFINITY, f32::max)
			- sm.uvs.iter().map(|uv| uv[0]).fold(f32::INFINITY, f32::min);
		assert!(u_span > 0.8);
	}

	#[test]
	fn extrude_loop_closes_open_quad_with_watertight_cap_and_respects_bounds() {
		// Flat quad in XY plane facing +Z with 4 open boundary edges.
		let mut surf = Surface::from_mesh(
			vec![
				[-1.0, -1.0, 0.0],
				[1.0, -1.0, 0.0],
				[1.0, 1.0, 0.0],
				[-1.0, 1.0, 0.0],
			],
			vec![[0.5, 0.5, 0.5]; 4],
			vec![[0, 1, 2], [0, 2, 3]],
		);
		surf.recompute_smooth_normals();

		// Bounding box excluding loop centroid leaves mesh untouched.
		let untouched = surf.extrude_loop(0.5, 0.0, 1, [0.0, 0.0, 1.0], false, [10.0, 10.0, 10.0], [20.0, 20.0, 20.0]);
		assert_eq!(untouched.submeshes[0].positions.len(), 4);
		assert_eq!(untouched.submeshes[0].indices.len(), 2);

		// Extrude inward along -Z by 0.5 in 2 steps with a cap.
		let extruded = surf.extrude_loop(0.5, 0.2, 2, [0.0, 0.0, 1.0], true, [-5.0, -5.0, -5.0], [5.0, 5.0, 5.0]);
		let sm = &extruded.submeshes[0];
		// 4 original + 2*4 ring verts + 1 cap vert = 13 verts
		assert_eq!(sm.positions.len(), 13);
		// 2 original + 2*8 collar tris + 4 cap tris = 22 tris
		assert_eq!(sm.indices.len(), 22);
		let min_z = sm.positions.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
		assert!((min_z + 0.5).abs() < 1e-5);
	}
}

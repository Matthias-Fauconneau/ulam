use super::*;

impl Surface {
	/// - `center`: midline placement in `[0.0, 1.0]` (`0.0` = extrude inward from original
	///   surface, `0.5` = centered symmetrically, `1.0` = extrude outward from original surface).
	pub fn solidify(&self, thickness: f32, bevel: f32, center: f32) -> Self {
		use std::collections::HashMap;
		let t = thickness.max(0.0);
		if t <= 1e-7 {
			return self.clone();
		}
		let c = center.clamp(0.0, 1.0);
		let front_off = t * c;
		let back_off = -t * (1.0 - c);
		let bevel_frac = bevel.clamp(0.0, 0.49);
		let bevel_dist = t * bevel_frac;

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

		let mut out_submeshes = Vec::with_capacity(self.submeshes.len());
		for sm in &self.submeshes {
			let n_verts = sm.positions.len();
			if n_verts == 0 || sm.indices.is_empty() {
				out_submeshes.push(sm.clone());
				continue;
			}

			// Ensure smooth outward vertex normals exist.
			let base_normals = if sm.normals.len() == n_verts {
				sm.normals.clone()
			} else {
				let mut acc = vec![[0.0f32; 3]; n_verts];
				for tri in &sm.indices {
					let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
					if i0 >= n_verts || i1 >= n_verts || i2 >= n_verts {
						continue;
					}
					let fnrm = cross(sub(sm.positions[i1], sm.positions[i0]), sub(sm.positions[i2], sm.positions[i0]));
					acc[i0] = add(acc[i0], fnrm);
					acc[i1] = add(acc[i1], fnrm);
					acc[i2] = add(acc[i2], fnrm);
				}
				acc.into_iter().map(norm).collect()
			};

			// Quantize vertex positions so split-normal seams (e.g. from `facet_by_region` or
			// `crease_normals`) are treated as connected interior edges during extrusion and
			// boundary detection, preserving sharp shading normals without cracks or inner walls.
			let pos_key = |p: [f32; 3]| -> (i64, i64, i64) {
				(
					(p[0] as f64 * 1e5).round() as i64,
					(p[1] as f64 * 1e5).round() as i64,
					(p[2] as f64 * 1e5).round() as i64,
				)
			};
			let mut extrude_normal_acc: HashMap<(i64, i64, i64), [f32; 3]> = HashMap::with_capacity(n_verts);
			for i in 0..n_verts {
				let key = pos_key(sm.positions[i]);
				let n = norm(base_normals[i]);
				extrude_normal_acc
					.entry(key)
					.and_modify(|acc| *acc = add(*acc, n))
					.or_insert(n);
			}
			let extrude_normals: Vec<[f32; 3]> = (0..n_verts)
				.map(|i| {
					let key = pos_key(sm.positions[i]);
					extrude_normal_acc
						.get(&key)
						.map(|&acc| norm(acc))
						.unwrap_or_else(|| norm(base_normals[i]))
				})
				.collect();

			// Count undirected edges by quantized 3D position and preserve front-face directed
			// vertex-index orientation for true outer boundary edges.
			let mut edge_counts: HashMap<((i64, i64, i64), (i64, i64, i64)), (usize, (u32, u32))> =
				HashMap::new();
			for tri in &sm.indices {
				for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
					let (ia, ib) = (a as usize, b as usize);
					if ia >= n_verts || ib >= n_verts {
						continue;
					}
					let ka = pos_key(sm.positions[ia]);
					let kb = pos_key(sm.positions[ib]);
					if ka == kb {
						continue;
					}
					let key = if ka <= kb { (ka, kb) } else { (kb, ka) };
					edge_counts
						.entry(key)
						.and_modify(|entry| entry.0 += 1)
						.or_insert((1, (a, b)));
				}
			}
			let boundary_edges: Vec<(u32, u32)> = edge_counts
				.into_values()
				.filter_map(|(count, dir_edge)| if count == 1 { Some(dir_edge) } else { None })
				.collect();

			let has_colors = sm.colors.len() == n_verts;
			let has_uvs = sm.uvs.len() == n_verts;
			let has_joints = sm.joints.len() == n_verts;
			let has_weights = sm.weights.len() == n_verts;
			let has_biome = sm.biome_weights.len() == n_verts;

			let mut positions = Vec::with_capacity(n_verts * 2 + boundary_edges.len() * 8);
			let mut normals = Vec::with_capacity(n_verts * 2 + boundary_edges.len() * 8);
			let mut colors = if has_colors { Vec::with_capacity(n_verts * 2 + boundary_edges.len() * 8) } else { Vec::new() };
			let mut uvs = if has_uvs { Vec::with_capacity(n_verts * 2 + boundary_edges.len() * 8) } else { Vec::new() };
			let mut joints = if has_joints { Vec::with_capacity(n_verts * 2 + boundary_edges.len() * 8) } else { Vec::new() };
			let mut weights = if has_weights { Vec::with_capacity(n_verts * 2 + boundary_edges.len() * 8) } else { Vec::new() };
			let mut biome_weights = if has_biome { Vec::with_capacity(n_verts * 2 + boundary_edges.len() * 8) } else { Vec::new() };

			// 1. Front shell vertices (offset by welded extrusion normal; keep split shading normal).
			for i in 0..n_verts {
				let n = norm(base_normals[i]);
				let en = extrude_normals[i];
				positions.push(add(sm.positions[i], scale(en, front_off)));
				normals.push(n);
			}
			if has_colors { colors.extend_from_slice(&sm.colors); }
			if has_uvs { uvs.extend_from_slice(&sm.uvs); }
			if has_joints { joints.extend_from_slice(&sm.joints); }
			if has_weights { weights.extend_from_slice(&sm.weights); }
			if has_biome { biome_weights.extend_from_slice(&sm.biome_weights); }

			// 2. Back shell vertices.
			let back_base = n_verts as u32;
			for i in 0..n_verts {
				let n = norm(base_normals[i]);
				let en = extrude_normals[i];
				positions.push(add(sm.positions[i], scale(en, back_off)));
				normals.push(scale(n, -1.0));
			}
			if has_colors { colors.extend_from_slice(&sm.colors); }
			if has_uvs { uvs.extend_from_slice(&sm.uvs); }
			if has_joints { joints.extend_from_slice(&sm.joints); }
			if has_weights { weights.extend_from_slice(&sm.weights); }
			if has_biome { biome_weights.extend_from_slice(&sm.biome_weights); }

			// Front + flipped back triangles.
			let mut indices = Vec::with_capacity(sm.indices.len() * 2 + boundary_edges.len() * 4);
			for tri in &sm.indices {
				indices.push(*tri);
			}
			for tri in &sm.indices {
				indices.push([back_base + tri[0], back_base + tri[2], back_base + tri[1]]);
			}

			// Helper to append a split-normal rim vertex copying attributes from source vertex `src`.
			let push_rim_vert = |positions: &mut Vec<[f32; 3]>,
			                     normals: &mut Vec<[f32; 3]>,
			                     colors: &mut Vec<[f32; 3]>,
			                     uvs: &mut Vec<[f32; 2]>,
			                     joints: &mut Vec<[u16; 4]>,
			                     weights: &mut Vec<[f32; 4]>,
			                     biome_weights: &mut Vec<f32>,
			                     pos: [f32; 3],
			                     nrm: [f32; 3],
			                     src: usize| -> u32 {
				let idx = positions.len() as u32;
				positions.push(pos);
				normals.push(nrm);
				if has_colors { colors.push(sm.colors[src]); }
				if has_uvs { uvs.push(sm.uvs[src]); }
				if has_joints { joints.push(sm.joints[src]); }
				if has_weights { weights.push(sm.weights[src]); }
				if has_biome { biome_weights.push(sm.biome_weights[src]); }
				idx
			};

			let len_sq = |a: [f32; 3]| -> f32 { a[0] * a[0] + a[1] * a[1] + a[2] * a[2] };
			// Compute smoothed outward direction and shortest adjacent edge per boundary vertex
			// position when beveling so corners stay watertight without overshooting sharp cusps.
			let mut outward_acc: HashMap<(i64, i64, i64), [f32; 3]> = HashMap::new();
			let mut min_adj_edge: HashMap<(i64, i64, i64), f32> = HashMap::new();
			if bevel_dist > 1e-6 && !boundary_edges.is_empty() {
				for &(a, b) in &boundary_edges {
					let (ia, ib) = (a as usize, b as usize);
					let edge = sub(positions[ib], positions[ia]);
					let elen_sq = len_sq(edge);
					if elen_sq <= 1e-16 {
						continue;
					}
					let elen = elen_sq.sqrt();
					let ka = pos_key(sm.positions[ia]);
					let kb = pos_key(sm.positions[ib]);
					min_adj_edge.entry(ka).and_modify(|m| *m = m.min(elen)).or_insert(elen);
					min_adj_edge.entry(kb).and_modify(|m| *m = m.min(elen)).or_insert(elen);
					let avg_n = norm(add(extrude_normals[ia], extrude_normals[ib]));
					let out_raw = cross(edge, avg_n);
					if len_sq(out_raw) <= 1e-16 {
						continue;
					}
					let out_dir = norm(out_raw);
					outward_acc.entry(ka).and_modify(|v| *v = add(*v, out_dir)).or_insert(out_dir);
					outward_acc.entry(kb).and_modify(|v| *v = add(*v, out_dir)).or_insert(out_dir);
				}
			}

			// 3. Emit welded rim side walls (and optional 45° bevel strip).
			// Share corner vertices across adjacent boundary edges along smooth curves so
			// `uvunwrap` sees continuous ribbon strips instead of thousands of 2-triangle quad charts.
			let dot = |u: [f32; 3], v: [f32; 3]| -> f32 { u[0] * v[0] + u[1] * v[1] + u[2] * v[2] };
			// Average bevel/wall normals at each boundary corner so adjacent edges share vertices cleanly.
			let mut bevel_nrm_acc: HashMap<(i64, i64, i64), [f32; 3]> = HashMap::new();
			let mut wall_nrm_acc: HashMap<(i64, i64, i64), [f32; 3]> = HashMap::new();
			struct BoundaryEdgeGeom {
				ia: usize,
				ib: usize,
				ka: (i64, i64, i64),
				kb: (i64, i64, i64),
				fa: [f32; 3],
				fb: [f32; 3],
				ba: [f32; 3],
				bb: [f32; 3],
				ma: [f32; 3],
				mb: [f32; 3],
				bnrm: [f32; 3],
				wnrm: [f32; 3],
			}
			let mut edge_geoms: Vec<BoundaryEdgeGeom> = Vec::with_capacity(boundary_edges.len());
			for &(a, b) in &boundary_edges {
				let (ia, ib) = (a as usize, b as usize);
				let fa = positions[ia];
				let fb = positions[ib];
				let edge = sub(fb, fa);
				if len_sq(edge) <= 1e-16 {
					continue;
				}
				let ba = positions[back_base as usize + ia];
				let bb = positions[back_base as usize + ib];
				let ka = pos_key(sm.positions[ia]);
				let kb = pos_key(sm.positions[ib]);
				if bevel_dist > 1e-6 {
					let avg_n = norm(add(extrude_normals[ia], extrude_normals[ib]));
					let edge_out = norm(cross(edge, avg_n));
					let pick_out = |v_idx: usize| -> ([f32; 3], f32) {
						let key = pos_key(sm.positions[v_idx]);
						let dir = match outward_acc.get(&key) {
							Some(&acc) if len_sq(acc) > 1e-12 => {
								let candidate = norm(acc);
								if dot(candidate, edge_out) > 0.0 { candidate } else { edge_out }
							},
							_ => edge_out,
						};
						let max_push = min_adj_edge
							.get(&key)
							.map(|&elen| elen * 0.35)
							.unwrap_or(bevel_dist * 0.5);
						(dir, (bevel_dist * 0.5).min(max_push))
					};
					let (oa, push_a) = pick_out(ia);
					let (ob, push_b) = pick_out(ib);
					let na = extrude_normals[ia];
					let nb = extrude_normals[ib];
					let ma = add(fa, add(scale(oa, push_a), scale(na, -bevel_dist)));
					let mb = add(fb, add(scale(ob, push_b), scale(nb, -bevel_dist)));
					let bnrm = norm(cross(sub(ma, fa), sub(mb, fa)));
					let wnrm = norm(cross(sub(ba, ma), sub(bb, ma)));
					bevel_nrm_acc.entry(ka).and_modify(|v| *v = add(*v, bnrm)).or_insert(bnrm);
					bevel_nrm_acc.entry(kb).and_modify(|v| *v = add(*v, bnrm)).or_insert(bnrm);
					wall_nrm_acc.entry(ka).and_modify(|v| *v = add(*v, wnrm)).or_insert(wnrm);
					wall_nrm_acc.entry(kb).and_modify(|v| *v = add(*v, wnrm)).or_insert(wnrm);
					edge_geoms.push(BoundaryEdgeGeom { ia, ib, ka, kb, fa, fb, ba, bb, ma, mb, bnrm, wnrm });
				} else {
					let wnrm = norm(cross(sub(ba, fa), sub(bb, fa)));
					wall_nrm_acc.entry(ka).and_modify(|v| *v = add(*v, wnrm)).or_insert(wnrm);
					wall_nrm_acc.entry(kb).and_modify(|v| *v = add(*v, wnrm)).or_insert(wnrm);
					edge_geoms.push(BoundaryEdgeGeom { ia, ib, ka, kb, fa, fb, ba, bb, ma: fa, mb: fb, bnrm: wnrm, wnrm });
				}
			}

			// Share corner vertices across adjacent edges unless the local crease exceeds ~60°.
			let crease_cos = 0.5_f32;
			let mut bevel_corner_cache: HashMap<(i64, i64, i64), (u32, u32)> = HashMap::new();
			let mut wall_corner_cache: HashMap<(i64, i64, i64), (u32, u32)> = HashMap::new();
			for g in &edge_geoms {
				if bevel_dist > 1e-6 {
					let bavg_a = norm(bevel_nrm_acc[&g.ka]);
					let bavg_b = norm(bevel_nrm_acc[&g.kb]);
					let (v_fa, v_ma) = if dot(bavg_a, g.bnrm) >= crease_cos {
						*bevel_corner_cache.entry(g.ka).or_insert_with(|| {
							let vf = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.fa, bavg_a, g.ia);
							let vm = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.ma, bavg_a, g.ia);
							(vf, vm)
						})
					} else {
						(
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.fa, g.bnrm, g.ia),
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.ma, g.bnrm, g.ia),
						)
					};
					let (v_fb, v_mb) = if dot(bavg_b, g.bnrm) >= crease_cos {
						*bevel_corner_cache.entry(g.kb).or_insert_with(|| {
							let vf = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.fb, bavg_b, g.ib);
							let vm = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.mb, bavg_b, g.ib);
							(vf, vm)
						})
					} else {
						(
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.fb, g.bnrm, g.ib),
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.mb, g.bnrm, g.ib),
						)
					};
					indices.push([v_fa, v_ma, v_mb]);
					indices.push([v_fa, v_mb, v_fb]);

					let wavg_a = norm(wall_nrm_acc[&g.ka]);
					let wavg_b = norm(wall_nrm_acc[&g.kb]);
					let (w_ma, w_ba) = if dot(wavg_a, g.wnrm) >= crease_cos {
						*wall_corner_cache.entry(g.ka).or_insert_with(|| {
							let wm = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.ma, wavg_a, g.ia);
							let wb = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.ba, wavg_a, g.ia);
							(wm, wb)
						})
					} else {
						(
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.ma, g.wnrm, g.ia),
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.ba, g.wnrm, g.ia),
						)
					};
					let (w_mb, w_bb) = if dot(wavg_b, g.wnrm) >= crease_cos {
						*wall_corner_cache.entry(g.kb).or_insert_with(|| {
							let wm = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.mb, wavg_b, g.ib);
							let wb = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.bb, wavg_b, g.ib);
							(wm, wb)
						})
					} else {
						(
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.mb, g.wnrm, g.ib),
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.bb, g.wnrm, g.ib),
						)
					};
					indices.push([w_ma, w_ba, w_bb]);
					indices.push([w_ma, w_bb, w_mb]);
				} else {
					let wavg_a = norm(wall_nrm_acc[&g.ka]);
					let wavg_b = norm(wall_nrm_acc[&g.kb]);
					let (v_fa, v_ba) = if dot(wavg_a, g.wnrm) >= crease_cos {
						*wall_corner_cache.entry(g.ka).or_insert_with(|| {
							let vf = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.fa, wavg_a, g.ia);
							let vb = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.ba, wavg_a, g.ia);
							(vf, vb)
						})
					} else {
						(
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.fa, g.wnrm, g.ia),
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.ba, g.wnrm, g.ia),
						)
					};
					let (v_fb, v_bb) = if dot(wavg_b, g.wnrm) >= crease_cos {
						*wall_corner_cache.entry(g.kb).or_insert_with(|| {
							let vf = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.fb, wavg_b, g.ib);
							let vb = push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.bb, wavg_b, g.ib);
							(vf, vb)
						})
					} else {
						(
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.fb, g.wnrm, g.ib),
							push_rim_vert(&mut positions, &mut normals, &mut colors, &mut uvs, &mut joints, &mut weights, &mut biome_weights, g.bb, g.wnrm, g.ib),
						)
					};
					indices.push([v_fa, v_ba, v_bb]);
					indices.push([v_fa, v_bb, v_fb]);
				}
			}

			let n_total = indices.len();
			out_submeshes.push(SubMesh {
				positions,
				normals,
				tangents: Vec::new(),
				colors,
				uvs,
				biome_weights,
				joints,
				weights,
				skin_index: sm.skin_index,
				indices,
				material: sm.material.clone(),
				texture: sm.texture.clone(),
				sdf_info: None,
				instance_transforms: sm.instance_transforms.clone(),
				instance_colors: sm.instance_colors.clone(),
				instance_normals: sm.instance_normals.clone(),
				instance_joints: sm.instance_joints.clone(),
				instance_weights: sm.instance_weights.clone(),
				zones: {
					let n_front = sm.indices.len();
					if sm.zones.len() == 1 {
						vec![ZoneRange {
							name: sm.zones[0].name.clone(),
							ranges: vec![[0, n_total]],
						}]
					} else {
						sm.zones
							.iter()
							.map(|zr| {
								let mut ranges = zr.ranges.clone();
								ranges.extend(zr.ranges.iter().map(|&[s, e]| [s + n_front, e + n_front]));
								ZoneRange {
									name: zr.name.clone(),
									ranges,
								}
							})
							.collect()
					}
				},
			});
		}

		Surface {
			submeshes: out_submeshes,
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		}
	}


	/// Generates layered concentric shell geometry extruded from `self`.
	///
	/// Uses per-layer height culling so variable-thickness surfaces (for example,
	/// short body fur smoothly ramping into a long mane) automatically emit fewer
	/// layers in thin regions and zero triangles where thickness stays below
	/// `options.prune_threshold`.
	pub fn extrude_shells<'t, C>(
		&self,
		options: &ShellOptions,
		context: &mut C,
		mut thickness_callback: Option<&mut (dyn FnMut(&mut C, [f32; 3], [f32; 3]) -> Result<'t, f32> + '_)>,
		mut deform_callback: Option<
			&mut (dyn FnMut(
				&mut C,
				[f32; 3],
				[f32; 3],
				[f32; 2],
				f32,
				f32,
			) -> Result<'t, ShellVertexSample> + '_),
		>,
	) -> Result<'t, Self> {
		let layer_count = options.layers;
		if layer_count == 0 || self.submeshes.is_empty() {
			return Ok(Self {
				submeshes: Vec::new(),
				joints: self.joints.clone(),
				skins: self.skins.clone(),
				placements: self.placements.clone(),
			});
		}

		let add3 = |a: [f32; 3], b: [f32; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
		let mul3 = |a: [f32; 3], s: f32| [a[0] * s, a[1] * s, a[2] * s];
		let dot3 = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
		let normalize3 = |v: [f32; 3]| {
			let len = dot3(v, v).sqrt();
			if len > 1e-8 { mul3(v, 1.0 / len) } else { [0.0, 1.0, 0.0] }
		};
		let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
		let normal_blend = options.normal_transfer.clamp(0.0, 1.0);
		let prune_threshold = options.prune_threshold.max(0.0);

		let mut out_submeshes = Vec::new();

		for base_submesh in &self.submeshes {
			let vertex_count = base_submesh.positions.len();
			if vertex_count == 0 || base_submesh.indices.is_empty() {
				continue;
			}

			let base_normals = if base_submesh.normals.len() == vertex_count {
				base_submesh.normals.iter().map(|n| normalize3(*n)).collect::<Vec<_>>()
			} else {
				Self::compute_smooth_normals(&base_submesh.positions, &base_submesh.indices)
			};

			// Evaluate local shell height once per base vertex.
			let mut vertex_heights = Vec::with_capacity(vertex_count);
			let mut max_height = 0.0f32;
			if let Some(callback) = thickness_callback.as_deref_mut() {
				for vertex_index in 0..vertex_count {
					let height = callback(context, base_submesh.positions[vertex_index], base_normals[vertex_index])?;
					let clamped = height.max(0.0);
					if clamped > max_height {
						max_height = clamped;
					}
					vertex_heights.push(clamped);
				}
			} else {
				let uniform_height = options.thickness.max(0.0);
				max_height = uniform_height;
				vertex_heights.resize(vertex_count, uniform_height);
			}

			if max_height <= prune_threshold && deform_callback.is_none() {
				continue;
			}

			let has_uvs = base_submesh.uvs.len() == vertex_count;
			let has_colors = base_submesh.colors.len() == vertex_count;
			let has_color_texture = base_submesh
				.texture
				.as_ref()
				.is_some_and(|texture| texture.rgb.is_some());
			let has_tangents = base_submesh.tangents.len() == vertex_count;
			let has_biome = base_submesh.biome_weights.len() == vertex_count;
			let has_joints = base_submesh.joints.len() == vertex_count;
			let has_weights = base_submesh.weights.len() == vertex_count;

			for layer_index in 0..layer_count {
				let layer_t = (layer_index + 1) as f32 / layer_count as f32;
				let prev_layer_t = layer_index as f32 / layer_count as f32;
				let layer_height = layer_t * max_height;
				let prev_layer_height = prev_layer_t * max_height;

				// Filter triangles whose local height reaches this layer.
				let mut kept_triangles = Vec::new();
				for triangle in &base_submesh.indices {
					let i0 = triangle[0] as usize;
					let i1 = triangle[1] as usize;
					let i2 = triangle[2] as usize;
					if i0 >= vertex_count || i1 >= vertex_count || i2 >= vertex_count {
						continue;
					}
					let max_triangle_height = vertex_heights[i0].max(vertex_heights[i1]).max(vertex_heights[i2]);
					if max_triangle_height > prune_threshold && max_triangle_height > prev_layer_height {
						kept_triangles.push(*triangle);
					}
				}
				if kept_triangles.is_empty() {
					continue;
				}

				// Compact only vertices referenced by kept triangles.
				let mut remap = vec![u32::MAX; vertex_count];
				let mut positions = Vec::new();
				let mut normals = Vec::new();
				let mut tangents = if has_tangents { Vec::new() } else { Vec::new() };
				let mut colors = Vec::new();
				let mut uvs = if has_uvs { Vec::new() } else { Vec::new() };
				let mut biome_weights = if has_biome { Vec::new() } else { Vec::new() };
				let mut joints = if has_joints { Vec::new() } else { Vec::new() };
				let mut weights = if has_weights { Vec::new() } else { Vec::new() };
				let mut indices = Vec::with_capacity(kept_triangles.len());
				let mut source_indices = Vec::new();

				let ao_multiplier = lerp(options.ao_start, options.ao_end, layer_t);

				for triangle in &kept_triangles {
					let mut out_triangle = [0u32; 3];
					for corner in 0..3 {
						let base_index = triangle[corner] as usize;
						let existing = remap[base_index];
						if existing != u32::MAX {
							out_triangle[corner] = existing;
							continue;
						}

						let new_index = positions.len() as u32;
						remap[base_index] = new_index;
						out_triangle[corner] = new_index;
						source_indices.push(base_index);

						let base_position = base_submesh.positions[base_index];
						let base_normal = base_normals[base_index];
						let base_uv = if has_uvs { base_submesh.uvs[base_index] } else { [0.0, 0.0] };
						let base_color = if has_colors && !has_color_texture {
							base_submesh.colors[base_index]
						} else {
							[1.0, 1.0, 1.0]
						};
						let local_max_height = vertex_heights[base_index];
						let clamped_height = local_max_height.min(layer_height);
						let height_ratio = if max_height > 1e-6 {
							(clamped_height / max_height).clamp(0.0, 1.0)
						} else {
							0.0
						};
						let local_t = if local_max_height > 1e-6 {
							(clamped_height / local_max_height).clamp(0.0, 1.0)
						} else {
							0.0
						};

						let mut position = add3(
							add3(base_position, mul3(base_normal, clamped_height)),
							mul3(options.bias, height_ratio * height_ratio),
						);
						let mut normal = base_normal;
						let mut color = mul3(base_color, ao_multiplier);

						if let Some(callback) = deform_callback.as_deref_mut() {
							let sample = callback(context, position, base_normal, base_uv, layer_t, local_t)?;
							if let Some(sample_position) = sample.position {
								position = sample_position;
							}
							if let Some(sample_normal) = sample.normal {
								normal = normalize3(sample_normal);
							}
							if let Some(sample_color) = sample.color {
								color = mul3(sample_color, ao_multiplier);
							}
						}

						positions.push(position);
						normals.push(normal);
						colors.push(color);
						if has_uvs {
							uvs.push(base_uv);
						}
						if has_tangents {
							tangents.push(base_submesh.tangents[base_index]);
						}
						if has_biome {
							biome_weights.push(base_submesh.biome_weights[base_index]);
						}
						if has_joints {
							joints.push(base_submesh.joints[base_index]);
						}
						if has_weights {
							weights.push(base_submesh.weights[base_index]);
						}
					}
					if options.flip_winding {
						indices.push([out_triangle[0], out_triangle[2], out_triangle[1]]);
					} else {
						indices.push(out_triangle);
					}
				}

				if normal_blend > 0.0 {
					let shell_normals = Self::compute_smooth_normals(&positions, &indices);
					for (vertex_index, shell_normal) in shell_normals.into_iter().enumerate() {
						let target_normal = base_normals[source_indices[vertex_index]];
						let blended = add3(
							mul3(shell_normal, 1.0 - normal_blend),
							mul3(target_normal, normal_blend),
						);
						normals[vertex_index] = normalize3(blended);
					}
				}

				if options.flip_winding {
					for normal in &mut normals {
						*normal = mul3(*normal, -1.0);
					}
				}

				let mut material = base_submesh.material.clone();
				material.name = Some(format!("{}_{:02}", options.name_prefix, layer_index));
				if let Some(alpha_mode) = options.alpha_mode {
					material.alpha_mode = Some(alpha_mode);
				}
				if let (Some(cutoff_start), Some(cutoff_end)) = (options.cutoff_start, options.cutoff_end) {
					material.alpha_cutoff = Some(lerp(cutoff_start, cutoff_end, layer_t).clamp(0.0, 1.0));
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
					skin_index: base_submesh.skin_index,
					indices,
					material,
					texture: base_submesh.texture.clone(),
					sdf_info: None,
					instance_transforms: Vec::new(),
					instance_colors: Vec::new(),
					instance_normals: Vec::new(),
					instance_joints: Vec::new(),
					instance_weights: Vec::new(),
					zones: Vec::new(),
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
}

#[derive(Debug, Clone)]
pub struct ShellOptions {
	pub layers: usize,
	pub thickness: f32,
	pub alpha_mode: Option<AlphaMode>,
	pub cutoff_start: Option<f32>,
	pub cutoff_end: Option<f32>,
	pub ao_start: f32,
	pub ao_end: f32,
	pub normal_transfer: f32,
	pub bias: [f32; 3],
	pub flip_winding: bool,
	pub name_prefix: String,
	pub prune_threshold: f32,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ShellVertexSample {
	pub position: Option<[f32; 3]>,
	pub normal: Option<[f32; 3]>,
	pub color: Option<[f32; 3]>,
}

#[cfg(test)]
mod extrude_shells_tests {
	use super::*;

	fn two_quad_surface() -> Surface {
		// Two disjoint triangles: left at x < 0, right at x > 1
		let positions = vec![
			[-1.0, 0.0, 0.0],
			[-0.5, 0.0, 0.0],
			[-0.75, 0.0, 0.5],
			[1.0, 0.0, 0.0],
			[1.5, 0.0, 0.0],
			[1.25, 0.0, 0.5],
		];
		let colors = vec![[1.0, 1.0, 1.0]; 6];
		let indices = vec![[0, 1, 2], [3, 4, 5]];
		let mut surface = Surface::from_mesh(positions, colors, indices);
		surface.submeshes[0].normals = vec![[0.0, 1.0, 0.0]; 6];
		surface.submeshes[0].uvs = vec![[0.0, 0.0]; 6];
		surface
	}

	#[test]
	fn uniform_extrusion_sets_material_and_offsets() {
		let base = two_quad_surface();
		let options = ShellOptions {
			layers: 4,
			thickness: 0.2,
			alpha_mode: Some(AlphaMode::Mask),
			cutoff_start: Some(0.2),
			cutoff_end: Some(0.8),
			ao_start: 0.5,
			ao_end: 1.0,
			normal_transfer: 0.0,
			bias: [0.0, -0.04, 0.0],
			flip_winding: false,
			name_prefix: "fur_layer".to_string(),
			prune_threshold: 0.0,
		};
		let result = base.extrude_shells(&options, &mut (), None, None).expect("extrude should succeed");
		assert_eq!(result.submeshes.len(), 4);
		assert_eq!(result.submeshes[0].material.name.as_deref(), Some("fur_layer_00"));
		assert_eq!(result.submeshes[3].material.name.as_deref(), Some("fur_layer_03"));
		assert_eq!(result.submeshes[0].material.alpha_mode, Some(AlphaMode::Mask));
		// layer_t = 0.25 -> offset 0.05 + bias * 0.0625 = 0.0475
		assert!((result.submeshes[0].positions[0][1] - 0.0475).abs() < 1e-5);
		// layer_t = 1.0 -> offset 0.20 + bias * 1.0 = 0.16
		assert!((result.submeshes[3].positions[0][1] - 0.16).abs() < 1e-5);
		assert!((result.submeshes[0].material.alpha_cutoff.unwrap() - 0.35).abs() < 1e-5);
		assert!((result.submeshes[3].material.alpha_cutoff.unwrap() - 0.80).abs() < 1e-5);
	}

	#[test]
	fn per_layer_height_culling_reduces_thin_region_layers() {
		let base = two_quad_surface();
		let options = ShellOptions {
			layers: 4,
			thickness: 0.0,
			alpha_mode: Some(AlphaMode::Mask),
			cutoff_start: Some(0.1),
			cutoff_end: Some(0.9),
			ao_start: 1.0,
			ao_end: 1.0,
			normal_transfer: 0.0,
			bias: [0.0, 0.0, 0.0],
			flip_winding: false,
			name_prefix: "coat".to_string(),
			prune_threshold: 0.001,
		};
		// Left triangle height = 0.04 (1st layer reaches 0.05 -> emitted only on layer 0).
		// Right triangle height = 0.20 (emitted on all 4 layers).
		let mut height_fn = |_: &mut (), pos: [f32; 3], _normal: [f32; 3]| -> Result<'_, f32> {
			Ok(if pos[0] < 0.0 { 0.04 } else { 0.20 })
		};
		let result = base
			.extrude_shells(&options, &mut (), Some(&mut height_fn), None)
			.expect("extrude with thickness_map should succeed");
		assert_eq!(result.submeshes.len(), 4);
		assert_eq!(result.submeshes[0].indices.len(), 2);
		assert_eq!(result.submeshes[0].positions.len(), 6);
		// Layers 1..3 only contain the right triangle and compact down to 3 vertices.
		assert_eq!(result.submeshes[1].indices.len(), 1);
		assert_eq!(result.submeshes[1].positions.len(), 3);
		assert_eq!(result.submeshes[3].indices.len(), 1);
		assert_eq!(result.submeshes[3].positions.len(), 3);
	}

	#[test]
	fn flip_winding_inverts_triangles_and_normals_for_outlines() {
		let base = two_quad_surface();
		let options = ShellOptions {
			layers: 1,
			thickness: 0.02,
			alpha_mode: None,
			cutoff_start: None,
			cutoff_end: None,
			ao_start: 1.0,
			ao_end: 1.0,
			normal_transfer: 0.0,
			bias: [0.0, 0.0, 0.0],
			flip_winding: true,
			name_prefix: "outline".to_string(),
			prune_threshold: 0.0,
		};
		let result = base.extrude_shells(&options, &mut (), None, None).expect("outline should succeed");
		assert_eq!(result.submeshes[0].indices[0], [0, 2, 1]);
		assert!((result.submeshes[0].normals[0][1] + 1.0).abs() < 1e-5);
	}
}

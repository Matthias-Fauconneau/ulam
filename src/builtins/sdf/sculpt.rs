use super::*;

#[allow(unused_doc_comments)] // `///` lines above `register(...)` are extracted by `docs.rs` for `ulam --builtins`.
pub(super) fn register_sculpt<'t>(env: &mut Environment<'t>) {
	/// Smoothly unions `surfaces` via BVH-backed signed distance fields (`smin` with radius `blend`)
	/// and extracts a single watertight manifold mesh using dual contouring.
	/// The named parameter `k` is also accepted as an alias for `blend`.
	/// Supports isotropic `res` (scaled automatically by bounding-box aspect ratio), optional
	/// explicit `res_x`/`res_y`/`res_z` overrides, local `refine` boxes, `padding`, uniform `color`,
	/// and submesh `name`.
	/// When `seam_band > 0`, runs a localized detail-preserving weld: triangles outside `seam_band`
	/// (or outside optional `region_min`..`region_max`) are preserved completely untouched with their
	/// original attributes/normals/UVs, while dual-contouring extracts the smooth `smin` fillet
	/// strictly inside the tight seam AABB and blends boundary normals smoothly into the kept meshes.
	register_with_aliases(
		env,
		"smooth_union",
		vec![
			Parameter {
				name: nospan("surfaces"),
				ty: nospan(Vec::<Rc<Surface>>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("blend"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.03))),
			},
			Parameter {
				name: nospan("res"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(96))),
			},
			Parameter {
				name: nospan("res_x"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("res_y"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("res_z"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("padding"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("refine"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(
					TypeKind::Record(vec![
						("min", nospan(vec3::expected_type())),
						("max", nospan(vec3::expected_type())),
						("scale", nospan(usize::expected_type())),
					]),
				)))))),
				default: Some(nospan(crate::ast::Expr::List(Vec::new()))),
			},
			Parameter {
				name: nospan("color"),
				ty: nospan(rgb3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("r", nospan(crate::ast::Expr::Float(-1.0))),
					("g", nospan(crate::ast::Expr::Float(-1.0))),
					("b", nospan(crate::ast::Expr::Float(-1.0))),
				]))),
			},
			Parameter {
				name: nospan("name"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String(String::new()))),
			},
			Parameter {
				name: nospan("seam_band"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("region_min"),
				ty: nospan(vec3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("x", nospan(crate::ast::Expr::Float(0.0))),
					("y", nospan(crate::ast::Expr::Float(0.0))),
					("z", nospan(crate::ast::Expr::Float(0.0))),
				]))),
			},
			Parameter {
				name: nospan("region_max"),
				ty: nospan(vec3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("x", nospan(crate::ast::Expr::Float(0.0))),
					("y", nospan(crate::ast::Expr::Float(0.0))),
					("z", nospan(crate::ast::Expr::Float(0.0))),
				]))),
			},
		],
		&[("k", "blend")],
		Rc::<Surface>::expected_type(),
		|_env, args: &mut Args| {
			let surfaces = args.get::<Vec<Rc<Surface>>>("surfaces")?;
			let blend = args.get_or("blend", 0.03f32)?.max(0.0);
			let res = args.get_or("res", 96usize)?.max(4);
			let res_x = args.get_or("res_x", 0usize)?;
			let res_y = args.get_or("res_y", 0usize)?;
			let res_z = args.get_or("res_z", 0usize)?;
			let padding_arg = args.get_or("padding", 0.0f32)?;
			let refine_vals = args.get_or("refine", Vec::<Value>::new())?;
			let rgb3(color_arg) = args.get_or("color", rgb3([-1.0, -1.0, -1.0]))?;
			let name = args.get_or("name", String::new())?;
			let seam_band = args.get_or("seam_band", 0.0f32)?.max(0.0);
			let vec3(region_min) = args.get_or("region_min", vec3([0.0, 0.0, 0.0]))?;
			let vec3(region_max) = args.get_or("region_max", vec3([0.0, 0.0, 0.0]))?;
			let span = args.call_span;

			let mut refine_boxes = Vec::with_capacity(refine_vals.len());
			for rv in &refine_vals {
				if let Value::Record(fields) = rv {
					let min_v = fields.iter().find(|(k, _)| *k == "min").map(|(_, v)| v);
					let max_v = fields.iter().find(|(k, _)| *k == "max").map(|(_, v)| v);
					let scale_v = fields.iter().find(|(k, _)| *k == "scale").map(|(_, v)| v);
					if let (Some(mnv), Some(mxv)) = (min_v, max_v) {
						let vec3(r_min) = vec3::from_value(mnv, span)?;
						let vec3(r_max) = vec3::from_value(mxv, span)?;
						let scale = match scale_v {
							Some(sv) => usize::from_value(sv, span)?,
							None => 2,
						};
						refine_boxes.push(crate::sdf::SdfRefineBox {
							min: r_min,
							max: r_max,
							scale,
						});
					}
				}
			}

			let mut mesh_sdfs = Vec::with_capacity(surfaces.len());
			for surf in &surfaces {
				if let Some(sdf) = crate::surface::MeshSdf::from_surface(surf) {
					mesh_sdfs.push(sdf);
				}
			}
			if mesh_sdfs.is_empty() {
				return Ok(Value::Surface(Rc::new(Surface {
					submeshes: Vec::new(),
					joints: Vec::new(),
					skins: Vec::new(),
					placements: Vec::new(),
				})));
			}

			let mut bmin = [f32::INFINITY; 3];
			let mut bmax = [f32::NEG_INFINITY; 3];
			for sdf in &mesh_sdfs {
				for axis in 0..3 {
					bmin[axis] = bmin[axis].min(sdf.bounds_min[axis]);
					bmax[axis] = bmax[axis].max(sdf.bounds_max[axis]);
				}
			}
			let pad = if padding_arg > 0.0 {
				padding_arg
			} else {
				(blend * 1.5).max(0.02)
			};
			for axis in 0..3 {
				bmin[axis] -= pad;
				bmax[axis] += pad;
			}

			let mut grid_res = crate::sdf::isotropic_grid_resolution(bmin, bmax, res);
			if res_x > 0 {
				grid_res[0] = res_x.max(4);
			}
			if res_y > 0 {
				grid_res[1] = res_y.max(4);
			}
			if res_z > 0 {
				grid_res[2] = res_z.max(4);
			}

			let smin_poly = |a: f32, b: f32, k: f32| -> f32 {
				if k <= 0.0 {
					a.min(b)
				} else {
					let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
					b + (a - b) * h - k * h * (1.0 - h)
				}
			};

			// Localized detail-preserving seam-band weld mode.
			if seam_band > 0.0 && mesh_sdfs.len() >= 2 {
				let has_region = region_min[0] < region_max[0]
					&& region_min[1] < region_max[1]
					&& region_min[2] < region_max[2];
				let in_region = |p: [f32; 3]| -> bool {
					!has_region
						|| (p[0] >= region_min[0]
							&& p[0] <= region_max[0]
							&& p[1] >= region_min[1]
							&& p[1] <= region_max[1]
							&& p[2] >= region_min[2]
							&& p[2] <= region_max[2])
				};
				let second_dist = |p: [f32; 3]| -> f32 {
					let mut d1 = f32::INFINITY;
					let mut d2 = f32::INFINITY;
					for sdf in &mesh_sdfs {
						let box_d = aabb_signed_distance(p, sdf.bounds_min, sdf.bounds_max).max(0.0);
						if box_d >= d2 {
							continue;
						}
						let d = sdf.unsigned_distance(p);
						if d < d1 {
							d2 = d1;
							d1 = d;
						} else if d < d2 {
							d2 = d;
						}
					}
					d2
				};
				let dist_to_other = |p: [f32; 3], self_idx: usize| -> f32 {
					let mut best = f32::INFINITY;
					for (j, sdf) in mesh_sdfs.iter().enumerate() {
						if j == self_idx {
							continue;
						}
						let box_d = aabb_signed_distance(p, sdf.bounds_min, sdf.bounds_max).max(0.0);
						if box_d >= best {
							continue;
						}
						let d = sdf.unsigned_distance(p);
						if d < best {
							best = d;
						}
					}
					best
				};

				let mut seam_bmin = [f32::INFINITY; 3];
				let mut seam_bmax = [f32::NEG_INFINITY; 3];
				let mut kept_submeshes: Vec<crate::surface::SubMesh> = Vec::new();
				let mut kept_seam_loops: Vec<(Vec<([f32; 3], [f32; 3])>, bool)> = Vec::new();
				let mut dropped_any = false;

				// Chain undirected boundary edges into ordered loops (is_closed = true for closed cycles).
				fn chain_boundary_loops(edges: &[(u32, u32)]) -> Vec<(Vec<u32>, bool)> {
					let mut adj: std::collections::HashMap<u32, Vec<usize>> =
						std::collections::HashMap::new();
					for (ei, &(a, b)) in edges.iter().enumerate() {
						adj.entry(a).or_default().push(ei);
						adj.entry(b).or_default().push(ei);
					}
					let mut used_e = vec![false; edges.len()];
					let mut loops = Vec::new();
					for start_ei in 0..edges.len() {
						if used_e[start_ei] {
							continue;
						}
						used_e[start_ei] = true;
						let (s0, s1) = edges[start_ei];
						let mut chain = vec![s0, s1];
						// Walk forward from chain.last()
						loop {
							let cur = *chain.last().unwrap();
							let next_ei = adj
								.get(&cur)
								.and_then(|list| list.iter().copied().find(|&ei| !used_e[ei]));
							let Some(ei) = next_ei else { break };
							used_e[ei] = true;
							let (a, b) = edges[ei];
							let nxt = if a == cur { b } else { a };
							if nxt == chain[0] {
								loops.push((chain, true));
								chain = Vec::new();
								break;
							}
							chain.push(nxt);
						}
						if !chain.is_empty() {
							// Walk backward from chain[0]
							loop {
								let cur = chain[0];
								let next_ei = adj
									.get(&cur)
									.and_then(|list| list.iter().copied().find(|&ei| !used_e[ei]));
								let Some(ei) = next_ei else { break };
								used_e[ei] = true;
								let (a, b) = edges[ei];
								let nxt = if a == cur { b } else { a };
								if nxt == *chain.last().unwrap() {
									loops.push((chain, true));
									chain = Vec::new();
									break;
								}
								chain.insert(0, nxt);
							}
						}
						if chain.len() >= 2 {
							loops.push((chain, false));
						}
					}
					loops
				}

				for (si, surf) in surfaces.iter().enumerate() {
					let sdf_idx = si.min(mesh_sdfs.len() - 1);
					for sm in &surf.submeshes {
						let n_verts = sm.positions.len();
						if n_verts == 0 || sm.indices.is_empty() {
							continue;
						}
						let mut v_in_seam = vec![false; n_verts];
						for (vi, &p) in sm.positions.iter().enumerate() {
							if in_region(p) && dist_to_other(p, sdf_idx) <= seam_band {
								v_in_seam[vi] = true;
							}
						}
						let mut kept_tris = Vec::with_capacity(sm.indices.len());
						let mut dropped_tris: Vec<[u32; 3]> = Vec::new();
						for tri in &sm.indices {
							let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
							if i0 >= n_verts || i1 >= n_verts || i2 >= n_verts {
								continue;
							}
							let in_seam = v_in_seam[i0] || v_in_seam[i1] || v_in_seam[i2];
							if in_seam {
								dropped_any = true;
								dropped_tris.push(*tri);
								for idx in [i0, i1, i2] {
									let p = sm.positions[idx];
									for axis in 0..3 {
										seam_bmin[axis] = seam_bmin[axis].min(p[axis]);
										seam_bmax[axis] = seam_bmax[axis].max(p[axis]);
									}
								}
							} else {
								kept_tris.push(*tri);
							}
						}
						if kept_tris.is_empty() {
							continue;
						}
						let mut used = vec![u32::MAX; n_verts];
						let mut positions = Vec::new();
						let mut normals = Vec::new();
						let mut tangents = Vec::new();
						let mut colors = Vec::new();
						let mut uvs = Vec::new();
						let mut biome_weights = Vec::new();
						let mut joints = Vec::new();
						let mut weights = Vec::new();
						let has_n = sm.normals.len() == n_verts;
						let has_t = sm.tangents.len() == n_verts;
						let has_c = sm.colors.len() == n_verts;
						let has_uv = sm.uvs.len() == n_verts;
						let has_b = sm.biome_weights.len() == n_verts;
						let has_j = sm.joints.len() == n_verts;
						let has_w = sm.weights.len() == n_verts;
						let mut indices = Vec::with_capacity(kept_tris.len());
						for tri in &kept_tris {
							let mut out_tri = [0u32; 3];
							for (k, old_i) in tri.iter().enumerate() {
								let oi = *old_i as usize;
								if used[oi] == u32::MAX {
									let ni = positions.len() as u32;
									used[oi] = ni;
									positions.push(sm.positions[oi]);
									if has_n { normals.push(sm.normals[oi]); }
									if has_t { tangents.push(sm.tangents[oi]); }
									if has_c { colors.push(sm.colors[oi]); }
									if has_uv { uvs.push(sm.uvs[oi]); }
									if has_b { biome_weights.push(sm.biome_weights[oi]); }
									if has_j { joints.push(sm.joints[oi]); }
									if has_w { weights.push(sm.weights[oi]); }
								}
								out_tri[k] = used[oi];
							}
							indices.push(out_tri);
						}
						// Extract newly-created seam boundary loops (edges shared by a kept and a dropped tri)
						// so pre-existing holes (e.g. eye sockets) are never stitched.
						if !dropped_tris.is_empty() {
							let mut kept_edge_counts: std::collections::HashMap<(u32, u32), usize> =
								std::collections::HashMap::new();
							for tri in &kept_tris {
								for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
									let key = if a < b { (a, b) } else { (b, a) };
									*kept_edge_counts.entry(key).or_insert(0) += 1;
								}
							}
							let mut seam_edge_set: std::collections::HashSet<(u32, u32)> =
								std::collections::HashSet::new();
							for tri in &dropped_tris {
								for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
									let key = if a < b { (a, b) } else { (b, a) };
									if kept_edge_counts.get(&key).copied().unwrap_or(0) == 1 {
										seam_edge_set.insert(key);
									}
								}
							}
							let seam_edges: Vec<(u32, u32)> = seam_edge_set.into_iter().collect();
							for (v_loop, is_closed) in chain_boundary_loops(&seam_edges) {
								let pts: Vec<([f32; 3], [f32; 3])> = v_loop
									.into_iter()
									.map(|oi| {
										let p = sm.positions[oi as usize];
										let n = if has_n {
											sm.normals[oi as usize]
										} else {
											[0.0, 1.0, 0.0]
										};
										(p, n)
									})
									.collect();
								kept_seam_loops.push((pts, is_closed));
							}
						}
						kept_submeshes.push(crate::surface::SubMesh {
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
							zones: Vec::new(),
						});
					}
				}

				if !dropped_any {
					return Ok(Value::Surface(Rc::new(Surface {
						submeshes: kept_submeshes,
						joints: Vec::new(),
						skins: Vec::new(),
						placements: Vec::new(),
					})));
				}

				let seam_pad = if padding_arg > 0.0 {
					padding_arg
				} else {
					(blend * 1.5 + seam_band * 0.25).max(0.01)
				};
				for axis in 0..3 {
					seam_bmin[axis] -= seam_pad;
					seam_bmax[axis] += seam_pad;
					if has_region {
						seam_bmin[axis] = seam_bmin[axis].max(region_min[axis] - seam_pad);
						seam_bmax[axis] = seam_bmax[axis].min(region_max[axis] + seam_pad);
					}
				}
				let mut seam_grid = crate::sdf::isotropic_grid_resolution(seam_bmin, seam_bmax, res);
				if res_x > 0 { seam_grid[0] = res_x.max(4); }
				if res_y > 0 { seam_grid[1] = res_y.max(4); }
				if res_z > 0 { seam_grid[2] = res_z.max(4); }

				let dc_mesh = crate::sdf::extract_dual_contouring_refined_parallel(
					seam_bmin,
					seam_bmax,
					seam_grid,
					&refine_boxes,
					|p| {
						// Smoothly fade the blend radius `k` to 0 at the region/seam-band perimeter
						// so `smin(a, b, 0) = min(a, b)` matches the un-inflated input surfaces with zero step.
						let region_t = if has_region {
							let fade = (blend * 1.5).max(0.008);
							let mut min_edge = f32::INFINITY;
							for axis in 0..3 {
								min_edge = min_edge
									.min(p[axis] - region_min[axis])
									.min(region_max[axis] - p[axis]);
							}
							(min_edge / fade).clamp(0.0, 1.0)
						} else {
							1.0
						};
						let smooth_t = region_t * region_t * (3.0 - 2.0 * region_t);
						let local_blend = blend * smooth_t;

						let mut d = mesh_sdfs[0].signed_distance(p);
						for sdf in &mesh_sdfs[1..] {
							let box_d = aabb_signed_distance(p, sdf.bounds_min, sdf.bounds_max);
							if box_d > d + local_blend {
								continue;
							}
							let di = sdf.signed_distance(p);
							d = smin_poly(d, di, local_blend);
						}
						d
					},
				);

				let keep_radius = seam_band + blend * 0.25;
				let mut dc_keep_v = vec![false; dc_mesh.positions.len()];
				for (vi, &p) in dc_mesh.positions.iter().enumerate() {
					let inside_box = !has_region
						|| (p[0] >= region_min[0] - blend * 0.5
							&& p[0] <= region_max[0] + blend * 0.5
							&& p[1] >= region_min[1] - blend * 0.5
							&& p[1] <= region_max[1] + blend * 0.5
							&& p[2] >= region_min[2] - blend * 0.5
							&& p[2] <= region_max[2] + blend * 0.5);
					if inside_box && second_dist(p) <= keep_radius {
						dc_keep_v[vi] = true;
					}
				}
				let mut used_dc = vec![u32::MAX; dc_mesh.positions.len()];
				let mut dc_pos = Vec::new();
				let mut dc_nrm = Vec::new();
				let mut dc_idx = Vec::new();
				for tri in &dc_mesh.indices {
					let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
					if i0 >= dc_mesh.positions.len()
						|| i1 >= dc_mesh.positions.len()
						|| i2 >= dc_mesh.positions.len()
					{
						continue;
					}
					if !(dc_keep_v[i0] || dc_keep_v[i1] || dc_keep_v[i2]) {
						continue;
					}
					let mut out_tri = [0u32; 3];
					for (k, oi) in [i0, i1, i2].into_iter().enumerate() {
						if used_dc[oi] == u32::MAX {
							let ni = dc_pos.len() as u32;
							used_dc[oi] = ni;
							dc_pos.push(dc_mesh.positions[oi]);
							dc_nrm.push(dc_mesh.normals.get(oi).copied().unwrap_or([0.0, 1.0, 0.0]));
						}
						out_tri[k] = used_dc[oi];
					}
					dc_idx.push(out_tri);
				}

				if !dc_idx.is_empty() {
					let uniform_color = if color_arg[0] >= 0.0 {
						Some(color_arg)
					} else {
						None
					};
					let dc_colors: Vec<[f32; 3]> = if let Some(col) = uniform_color {
						vec![col; dc_pos.len()]
					} else {
						let inv_w = 1.0 / blend.max(0.005);
						dc_pos
							.iter()
							.map(|&p| {
								let mut sum = [0.0f32; 3];
								let mut w_total = 0.0f32;
								for sdf in &mesh_sdfs {
									let d = sdf.unsigned_distance(p);
									let w = (-d * inv_w).exp();
									sum[0] += sdf.representative_color[0] * w;
									sum[1] += sdf.representative_color[1] * w;
									sum[2] += sdf.representative_color[2] * w;
									w_total += w;
								}
								if w_total > 1e-8 {
									[sum[0] / w_total, sum[1] / w_total, sum[2] / w_total]
								} else {
									mesh_sdfs[0].representative_color
								}
							})
							.collect()
					};

					// Build boundary mask so light Laplacian polish smooths DC facets inside the band
					// without pulling the perimeter away from kept input meshes.
					let mut edge_counts: std::collections::HashMap<(u32, u32), usize> =
						std::collections::HashMap::new();
					for tri in &dc_idx {
						for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
							let key = if a < b { (a, b) } else { (b, a) };
							*edge_counts.entry(key).or_insert(0) += 1;
						}
					}
					let mut is_boundary = vec![false; dc_pos.len()];
					for ((a, b), count) in edge_counts {
						if count == 1 {
							is_boundary[a as usize] = true;
							is_boundary[b as usize] = true;
						}
					}

					// Snap boundary vertices cleanly onto the closest input surface and
					// compute smooth normal blending weights (1.0 at boundary -> 0.0 inside).
					let mut patch_surf = Surface::from_mesh_with_biome(
						dc_pos,
						dc_colors,
						Vec::new(),
						dc_idx,
					);
					if let Some(sm) = patch_surf.submeshes.first_mut() {
						sm.normals = dc_nrm;
						let n_v = sm.positions.len();
						let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_v];
						for tri in &sm.indices {
							let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
							adj[a].push(b); adj[a].push(c);
							adj[b].push(a); adj[b].push(c);
							adj[c].push(a); adj[c].push(b);
						}
						// Multi-ring BFS distance from boundary (0 = boundary, 1 = 1-ring, ...)
						let mut b_ring = vec![usize::MAX; n_v];
						let mut queue = std::collections::VecDeque::new();
						for (vi, &b) in is_boundary.iter().enumerate() {
							if b {
								b_ring[vi] = 0;
								queue.push_back(vi);
							}
						}
						while let Some(v) = queue.pop_front() {
							let next_r = b_ring[v] + 1;
							if next_r > 4 {
								continue;
							}
							for &nb in &adj[v] {
								if b_ring[nb] > next_r {
									b_ring[nb] = next_r;
									queue.push_back(nb);
								}
							}
						}
						// Helper to query closest point + outward normal across all original input SDFs.
						let closest_input = |p: [f32; 3]| -> ([f32; 3], [f32; 3], f32) {
							let mut best_d = f32::INFINITY;
							let mut best_pt = p;
							let mut best_n = [0.0f32, 1.0, 0.0];
							for sdf in &mesh_sdfs {
								let (pt, n, d) = sdf.closest_point(p);
								if d < best_d {
									best_d = d;
									best_pt = pt;
									best_n = n;
								}
							}
							(best_pt, best_n, best_d)
						};
						let snap_limit = (blend * 0.75 + seam_band * 0.25).max(0.01);
						for vi in 0..n_v {
							if b_ring[vi] == 0 {
								let (pt, _, d) = closest_input(sm.positions[vi]);
								if d <= snap_limit {
									sm.positions[vi] = pt;
								}
							}
						}
						let w_pin: Vec<f32> = is_boundary
							.iter()
							.map(|&b| if b { 0.0 } else { 1.0 })
							.collect();
						sm.material.name = Some(if name.is_empty() {
							"seam_blend".to_string()
						} else {
							name.clone()
						});
						// Light interior smoothing to remove dual-contouring faceting
						for _ in 0..3 {
							let prev = sm.positions.clone();
							for vi in 0..n_v {
								let w = w_pin[vi];
								if w <= 0.0 || adj[vi].is_empty() {
									continue;
								}
								let mut avg = [0.0f32; 3];
								for &ni in &adj[vi] {
									avg[0] += prev[ni][0];
									avg[1] += prev[ni][1];
									avg[2] += prev[ni][2];
								}
								let inv = 1.0 / adj[vi].len() as f32;
								let s = 0.35 * w;
								sm.positions[vi][0] += (avg[0] * inv - prev[vi][0]) * s;
								sm.positions[vi][1] += (avg[1] * inv - prev[vi][1]) * s;
								sm.positions[vi][2] += (avg[2] * inv - prev[vi][2]) * s;
							}
						}
						// Recompute smooth normals on the smoothed fillet patch
						let mut acc = vec![[0.0f32; 3]; n_v];
						for tri in &sm.indices {
							let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
							let pa = sm.positions[a];
							let pb = sm.positions[b];
							let pc = sm.positions[c];
							let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
							let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
							let fnrm = [
								e1[1] * e2[2] - e1[2] * e2[1],
								e1[2] * e2[0] - e1[0] * e2[2],
								e1[0] * e2[1] - e1[1] * e2[0],
							];
							for idx in [a, b, c] {
								acc[idx][0] += fnrm[0];
								acc[idx][1] += fnrm[1];
								acc[idx][2] += fnrm[2];
							}
						}
						for (vi, n) in acc.iter().enumerate() {
							let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
							let mut final_n = if len > 1e-8 {
								[n[0] / len, n[1] / len, n[2] / len]
							} else {
								sm.normals[vi]
							};
							// Blend boundary & near-boundary normals smoothly toward the kept input surface normal.
							if b_ring[vi] <= 3 {
								let (_, in_n, d) = closest_input(sm.positions[vi]);
								if d <= snap_limit {
									let dot_n = final_n[0] * in_n[0] + final_n[1] * in_n[1] + final_n[2] * in_n[2];
									let oriented_n = if dot_n < 0.0 {
										[-in_n[0], -in_n[1], -in_n[2]]
									} else {
										in_n
									};
									let t_w = match b_ring[vi] {
										0 => 1.0,
										1 => 0.65,
										2 => 0.35,
										_ => 0.15,
									};
									let bx = final_n[0] * (1.0 - t_w) + oriented_n[0] * t_w;
									let by = final_n[1] * (1.0 - t_w) + oriented_n[1] * t_w;
									let bz = final_n[2] * (1.0 - t_w) + oriented_n[2] * t_w;
									let blen = (bx * bx + by * by + bz * bz).sqrt();
									if blen > 1e-8 {
										final_n = [bx / blen, by / blen, bz / blen];
									}
								}
							}
							sm.normals[vi] = final_n;
						}

						// Stitch matched closed seam loops edge-for-edge with a 2-pointer advancing-front
						// zipper (zero open edges on both loops), falling back to vertex-snap bridging for
						// any unmatched patch edges (e.g. open region clips).
						let mut kept_boundary_pts: Vec<([f32; 3], [f32; 3])> = Vec::new();
						for (k_pts, _) in &kept_seam_loops {
							kept_boundary_pts.extend_from_slice(k_pts);
						}
						if !kept_boundary_pts.is_empty() {
							let mut patch_edge_counts: std::collections::HashMap<(u32, u32), usize> =
								std::collections::HashMap::new();
							let mut patch_directed: Vec<(u32, u32)> = Vec::new();
							for tri in &sm.indices {
								for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
									let key = if a < b { (a, b) } else { (b, a) };
									*patch_edge_counts.entry(key).or_insert(0) += 1;
									patch_directed.push((a, b));
								}
							}
							let push_oriented_tri = |sm: &mut crate::surface::SubMesh,
							                         i0: u32,
							                         i1: u32,
							                         i2: u32,
							                         ref_n: [f32; 3]| {
								let p0 = sm.positions[i0 as usize];
								let p1 = sm.positions[i1 as usize];
								let p2 = sm.positions[i2 as usize];
								let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
								let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
								let fnrm = [
									e1[1] * e2[2] - e1[2] * e2[1],
									e1[2] * e2[0] - e1[0] * e2[2],
									e1[0] * e2[1] - e1[1] * e2[0],
								];
								let area2 = fnrm[0] * fnrm[0] + fnrm[1] * fnrm[1] + fnrm[2] * fnrm[2];
								if area2 < 1e-16 {
									return;
								}
								let dot = fnrm[0] * ref_n[0] + fnrm[1] * ref_n[1] + fnrm[2] * ref_n[2];
								if dot >= 0.0 {
									sm.indices.push([i0, i1, i2]);
								} else {
									sm.indices.push([i0, i2, i1]);
								}
							};
							let add_bridge_vert = |sm: &mut crate::surface::SubMesh,
							                       p: [f32; 3],
							                       n: [f32; 3],
							                       c: [f32; 3]|
							 -> u32 {
								let idx = sm.positions.len() as u32;
								sm.positions.push(p);
								sm.normals.push(n);
								if sm.colors.len() + 1 == sm.positions.len() {
									sm.colors.push(c);
								}
								if sm.uvs.len() + 1 == sm.positions.len() {
									sm.uvs.push([0.0, 0.0]);
								}
								idx
							};
							let mut kb_vert_cache: std::collections::HashMap<[u32; 3], u32> =
								std::collections::HashMap::new();
							let base_color = uniform_color.unwrap_or(mesh_sdfs[0].representative_color);

							// Extract ordered open boundary loops of the DC patch.
							let patch_open_edges: Vec<(u32, u32)> = patch_edge_counts
								.iter()
								.filter_map(|(&k, &c)| if c == 1 { Some(k) } else { None })
								.collect();
							let patch_loops = chain_boundary_loops(&patch_open_edges);
							let mut stitched_patch_edges: std::collections::HashSet<(u32, u32)> =
								std::collections::HashSet::new();
							let mut used_p_loop = vec![false; patch_loops.len()];
							let match_limit = (seam_band + blend * 1.5).max(0.015);
							let dist3 = |a: [f32; 3], b: [f32; 3]| -> f32 {
								let dx = a[0] - b[0];
								let dy = a[1] - b[1];
								let dz = a[2] - b[2];
								(dx * dx + dy * dy + dz * dz).sqrt()
							};

							for (k_pts, k_closed) in &kept_seam_loops {
								if !*k_closed || k_pts.len() < 3 {
									continue;
								}
								let mut k_cent = [0.0f32; 3];
								for &(p, _) in k_pts {
									k_cent[0] += p[0];
									k_cent[1] += p[1];
									k_cent[2] += p[2];
								}
								let inv_k = 1.0 / k_pts.len() as f32;
								k_cent = [k_cent[0] * inv_k, k_cent[1] * inv_k, k_cent[2] * inv_k];

								let mut best_pi = None;
								let mut best_score = f32::INFINITY;
								for (pi, (p_loop, p_closed)) in patch_loops.iter().enumerate() {
									if used_p_loop[pi] || !*p_closed || p_loop.len() < 3 {
										continue;
									}
									let mut p_cent = [0.0f32; 3];
									let mut avg_d = 0.0f32;
									for &vi in p_loop {
										let pv = sm.positions[vi as usize];
										p_cent[0] += pv[0];
										p_cent[1] += pv[1];
										p_cent[2] += pv[2];
										let mut min_d = f32::INFINITY;
										for &(kp, _) in k_pts {
											min_d = min_d.min(dist3(pv, kp));
										}
										avg_d += min_d;
									}
									let inv_p = 1.0 / p_loop.len() as f32;
									p_cent = [p_cent[0] * inv_p, p_cent[1] * inv_p, p_cent[2] * inv_p];
									avg_d *= inv_p;
									let cent_d = dist3(k_cent, p_cent);
									if avg_d <= match_limit && cent_d <= match_limit * 2.0 && avg_d < best_score {
										best_score = avg_d;
										best_pi = Some(pi);
									}
								}
								let Some(pi) = best_pi else { continue };
								used_p_loop[pi] = true;
								let mut p_loop = patch_loops[pi].0.clone();
								let n_k = k_pts.len();
								let n_p = p_loop.len();

								// Align traversal direction of p_loop with k_pts.
								let mut align_dot = 0.0f32;
								for j in 0..n_p {
									let p0 = sm.positions[p_loop[j] as usize];
									let p1 = sm.positions[p_loop[(j + 1) % n_p] as usize];
									let pt = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
									let mut best_ki = 0;
									let mut best_kd = f32::INFINITY;
									for (ki, &(kp, _)) in k_pts.iter().enumerate() {
										let d = dist3(p0, kp);
										if d < best_kd {
											best_kd = d;
											best_ki = ki;
										}
									}
									let kp0 = k_pts[best_ki].0;
									let kp1 = k_pts[(best_ki + 1) % n_k].0;
									let kt = [kp1[0] - kp0[0], kp1[1] - kp0[1], kp1[2] - kp0[2]];
									align_dot += pt[0] * kt[0] + pt[1] * kt[1] + pt[2] * kt[2];
								}
								if align_dot < 0.0 {
									p_loop.reverse();
								}
								// Rotate p_loop so p_loop[0] is closest to k_pts[0].
								let mut start_j = 0;
								let mut best_d = f32::INFINITY;
								for (j, &vi) in p_loop.iter().enumerate() {
									let d = dist3(sm.positions[vi as usize], k_pts[0].0);
									if d < best_d {
										best_d = d;
										start_j = j;
									}
								}
								p_loop.rotate_left(start_j);

								// Add/cache exact positions of k_pts so merge_submeshes(..., weld_epsilon) welds them.
								let k_ids: Vec<u32> = k_pts
									.iter()
									.map(|&(kp, kn)| {
										let key = [kp[0].to_bits(), kp[1].to_bits(), kp[2].to_bits()];
										*kb_vert_cache
											.entry(key)
											.or_insert_with(|| add_bridge_vert(sm, kp, kn, base_color))
									})
									.collect();

								// Mark all p_loop edges as stitched by the zipper.
								for j in 0..n_p {
									let a = p_loop[j];
									let b = p_loop[(j + 1) % n_p];
									let key = if a < b { (a, b) } else { (b, a) };
									stitched_patch_edges.insert(key);
								}

								// 2-pointer advancing-front zipper across both closed loops.
								let mut i = 0usize;
								let mut j = 0usize;
								while i < n_k || j < n_p {
									let ki = k_ids[i % n_k];
									let kni = k_ids[(i + 1) % n_k];
									let pj = p_loop[j % n_p];
									let pnj = p_loop[(j + 1) % n_p];
									let adv_k = if i == n_k {
										false
									} else if j == n_p {
										true
									} else {
										dist3(sm.positions[kni as usize], sm.positions[pj as usize])
											<= dist3(sm.positions[ki as usize], sm.positions[pnj as usize])
									};
									let ref_n = [
										sm.normals[ki as usize][0] + sm.normals[pj as usize][0],
										sm.normals[ki as usize][1] + sm.normals[pj as usize][1],
										sm.normals[ki as usize][2] + sm.normals[pj as usize][2],
									];
									if adv_k {
										push_oriented_tri(sm, ki, kni, pj, ref_n);
										i += 1;
									} else {
										push_oriented_tri(sm, ki, pnj, pj, ref_n);
										j += 1;
									}
								}
							}

							// Fallback vertex-snap bridge only for unmatched patch boundary edges.
							let max_bridge = (blend * 0.6).min(0.005);
							let max_bridge_sq = max_bridge * max_bridge;
							let nearest_kb = |p: [f32; 3]| -> Option<([f32; 3], [f32; 3])> {
								let mut best_d2 = max_bridge_sq;
								let mut best = None;
								for &(kp, kn) in &kept_boundary_pts {
									let dx = p[0] - kp[0];
									let dy = p[1] - kp[1];
									let dz = p[2] - kp[2];
									let d2 = dx * dx + dy * dy + dz * dz;
									if d2 < best_d2 {
										best_d2 = d2;
										best = Some((kp, kn));
									}
								}
								best
							};
							for (a, b) in patch_directed {
								let key = if a < b { (a, b) } else { (b, a) };
								if patch_edge_counts.get(&key).copied().unwrap_or(0) != 1
									|| stitched_patch_edges.contains(&key)
								{
									continue;
								}
								let pa = sm.positions[a as usize];
								let pb = sm.positions[b as usize];
								let (Some((ka_p, ka_n)), Some((kb_p, kb_n))) = (nearest_kb(pa), nearest_kb(pb))
								else {
									continue;
								};
								let na = sm.normals[a as usize];
								let nb = sm.normals[b as usize];
								let ref_n = [na[0] + nb[0], na[1] + nb[1], na[2] + nb[2]];
								let ka_key = [ka_p[0].to_bits(), ka_p[1].to_bits(), ka_p[2].to_bits()];
								let kb_key = [kb_p[0].to_bits(), kb_p[1].to_bits(), kb_p[2].to_bits()];
								let ka_i = *kb_vert_cache
									.entry(ka_key)
									.or_insert_with(|| add_bridge_vert(sm, ka_p, ka_n, base_color));
								let kb_i = *kb_vert_cache
									.entry(kb_key)
									.or_insert_with(|| add_bridge_vert(sm, kb_p, kb_n, base_color));
								if ka_i == kb_i {
									push_oriented_tri(sm, b, a, ka_i, ref_n);
								} else {
									push_oriented_tri(sm, b, a, ka_i, ref_n);
									push_oriented_tri(sm, b, ka_i, kb_i, ref_n);
								}
							}
						}
						kept_submeshes.push(sm.clone());
					}
				}

				return Ok(Value::Surface(Rc::new(Surface {
					submeshes: kept_submeshes,
					joints: Vec::new(),
					skins: Vec::new(),
					placements: Vec::new(),
				})));
			}

			let mesh = crate::sdf::extract_dual_contouring_refined_parallel(
				bmin,
				bmax,
				grid_res,
				&refine_boxes,
				|p| {
					let mut d = mesh_sdfs[0].signed_distance(p);
					for sdf in &mesh_sdfs[1..] {
						let box_d = aabb_signed_distance(p, sdf.bounds_min, sdf.bounds_max);
						if box_d > d + blend {
							continue;
						}
						let di = sdf.signed_distance(p);
						d = smin_poly(d, di, blend);
					}
					d
				},
			);

			let uniform_color = if color_arg[0] >= 0.0 {
				Some(color_arg)
			} else {
				None
			};
			let colors: Vec<[f32; 3]> = if let Some(col) = uniform_color {
				vec![col; mesh.positions.len()]
			} else {
				let inv_w = 1.0 / blend.max(0.005);
				mesh.positions
					.iter()
					.map(|&p| {
						let mut sum = [0.0f32; 3];
						let mut w_total = 0.0f32;
						for sdf in &mesh_sdfs {
							let d = sdf.unsigned_distance(p);
							let w = (-d * inv_w).exp();
							sum[0] += sdf.representative_color[0] * w;
							sum[1] += sdf.representative_color[1] * w;
							sum[2] += sdf.representative_color[2] * w;
							w_total += w;
						}
						if w_total > 1e-8 {
							[sum[0] / w_total, sum[1] / w_total, sum[2] / w_total]
						} else {
							mesh_sdfs[0].representative_color
						}
					})
					.collect()
			};

			let mut surf = Surface::from_mesh_with_biome(
				mesh.positions,
				colors,
				Vec::new(),
				mesh.indices,
			);
			if let Some(sm) = surf.submeshes.first_mut() {
				sm.normals = mesh.normals;
				sm.material.name = if name.is_empty() { None } else { Some(name) };
				sm.sdf_info = Some(crate::surface::SdfGridInfo {
					res: mesh.grid_res,
					min_voxel: mesh.min_voxel,
					max_voxel: mesh.max_voxel,
				});
			}
			Ok(Value::Surface(Rc::new(surf)))
		},
	);

	/// Projects a list of 3D `CubicPath` strokes onto `surface` via BVH closest-point snapping
	/// Projects 3D curve strokes onto `surface` via `parry3d` BVH queries, runs
	/// adaptive local conforming subdivision near narrow strokes, and sculpts
	/// creases (`depth < 0`) or ridges (`depth > 0`) along each projected polyline.
	/// Each stroke record accepts `(curve, width, depth[, samples, max_dist, mirror_x, end_taper, max_subdiv, target_edge])`.
	register(
		env,
		"sculpt_curves",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("curves"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Type::anonymous(TypeKind::Record(vec![
						("curve", nospan(Rc::<CubicPath>::expected_type())),
						("width", nospan(f32::expected_type())),
						("depth", nospan(f32::expected_type())),
					])),
				))))),
				default: None,
			},
			Parameter {
				name: nospan("recompute_normals"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(true))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_env, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let curve_vals = args.get::<Vec<Value>>("curves")?;
			let recompute_normals = args.get_or("recompute_normals", true)?;
			let span = args.call_span;

			let mut specs = Vec::with_capacity(curve_vals.len());
			for cv in &curve_vals {
				let Value::Record(fields) = cv else { continue; };
				let get_field = |k: &str| fields.iter().find(|(fk, _)| *fk == k).map(|(_, v)| v);
				let Some(curve_v) = get_field("curve") else { continue; };
				let curve = Rc::<CubicPath>::from_value(curve_v, span)?;
				let width = match get_field("width") {
					Some(v) => f32::from_value(v, span)?.max(0.0005),
					None => 0.015,
				};
				let depth = match get_field("depth") {
					Some(v) => f32::from_value(v, span)?,
					None => -0.005,
				};
				let samples = match get_field("samples") {
					Some(v) => usize::from_value(v, span)?.clamp(2, 128),
					None => 20,
				};
				let max_dist = match get_field("max_dist") {
					Some(v) => f32::from_value(v, span)?.max(0.001),
					None => 0.25,
				};
				let mirror_x = match get_field("mirror_x") {
					Some(v) => bool::from_value(v, span)?,
					None => false,
				};
				let end_taper = match get_field("end_taper") {
					Some(v) => f32::from_value(v, span)?.clamp(0.0, 0.5),
					None => 0.15,
				};
				let max_subdiv = match get_field("max_subdiv") {
					Some(v) => usize::from_value(v, span)?.min(4),
					None => 2,
				};
				let target_edge = match get_field("target_edge") {
					Some(v) => Some(f32::from_value(v, span)?.max(0.0005)),
					None => None,
				};
				specs.push(crate::sculpt::CurveStrokeSpec {
					curve,
					width,
					depth,
					samples,
					max_dist,
					mirror_x,
					end_taper,
					max_subdiv,
					target_edge,
				});
			}

			let out = crate::sculpt::sculpt_curves_on_surface(&surface, &specs, recompute_normals);
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Projects vertices of `surface` within `max_dist` onto `target` along
	/// `target`'s outward normal by `offset`, using `parry3d` BVH closest-point queries.
	/// Set `preserve_thickness: true` to translate closed 3D volumes relative to their
	/// closest signed distance without collapsing them into a flat sheet.
	/// Set `relax: N` (`relax_strength: 0.5`) to run `N` tangential Laplacian relaxation +
	/// re-projection passes that equalize quad/triangle spacing along the target tangent plane
	/// without shrinking volume.
	register(
		env,
		"project_onto",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("target"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("offset"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("max_dist"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.05))),
			},
			Parameter {
				name: nospan("preserve_thickness"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("recompute_normals"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("relax"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("relax_strength"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.5))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_env, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let target = args.get::<Rc<Surface>>("target")?;
			let offset = args.get_or("offset", 0.0f32)?;
			let max_dist = args.get_or("max_dist", 0.05f32)?.max(0.0);
			let preserve_thickness = args.get_or("preserve_thickness", false)?;
			let recompute_normals = args.get_or("recompute_normals", false)?;
			let relax = args.get_or::<i64>("relax", 0)?.clamp(0, 32) as usize;
			let relax_strength = args.get_or("relax_strength", 0.5f32)?;
			let out = crate::sculpt::project_surface_onto(
				&surface,
				&target,
				offset,
				max_dist,
				preserve_thickness,
				recompute_normals,
				relax,
				relax_strength,
			);
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Applies `iterations` passes of volume-preserving Taubin smoothing (`strength` in `0..0.8`)
	/// to each submesh of `surface`, pinning open boundary vertices and recomputing smooth normals.
	/// Optional `weight(pos) -> float` (`0..1`) scales smoothing per vertex (e.g. to pin bony landmarks).
	register(
		env,
		"smooth_mesh",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("iterations"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(2))),
			},
			Parameter {
				name: nospan("strength"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.5))),
			},
			Parameter {
				name: nospan("weight"),
				ty: nospan(Type::anonymous(TypeKind::Function {
					parameter_types: vec![nospan(vec3::expected_type())],
					return_type: Box::new(nospan(f32::expected_type())),
				})),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
		],
		Rc::<Surface>::expected_type(),
		|env, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let iterations = args.get_or::<i64>("iterations", 2)?.clamp(0, 64) as usize;
			let strength = args.get_or("strength", 0.5f32)?;
			let weight_fn = args
				.named::<Value>("weight")?
				.filter(|v| !matches!(v, Value::Bool(false)));
			let out = if let Some(weight_fn) = weight_fn {
				let span = args.call_span;
				let make_vec3 = |v: [f32; 3]| {
					Value::Record(Rc::new(vec![
						("x", Value::Float(v[0])),
						("y", Value::Float(v[1])),
						("z", Value::Float(v[2])),
					]))
				};
				let mut weights_all: Vec<Vec<f32>> = Vec::with_capacity(surface.submeshes.len());
				for sm in &surface.submeshes {
					let mut ws = Vec::with_capacity(sm.positions.len());
					for &pos in &sm.positions {
						let call_args = [crate::eval::EvaluatedArg {
							name: None,
							value: Spanned::new(make_vec3(pos), span),
							span,
						}];
						let res = env.invoke_callable(
							Spanned::new(weight_fn.clone(), span),
							&call_args,
							span,
						)?;
						ws.push(f32::from_value(&res, span)?.clamp(0.0, 1.0));
					}
					weights_all.push(ws);
				}
				crate::sculpt::smooth_surface_weighted(
					&surface,
					iterations,
					strength,
					Some(&weights_all),
				)
			} else {
				crate::sculpt::smooth_surface(&surface, iterations, strength)
			};
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Adaptively subdivides edges of `surface` inside each axis-aligned region
	/// `(min, max, target_edge[, max_subdiv])` using conforming midpoint splits
	/// so local `displace()` sculpting stays crisp without increasing global density.
	register(
		env,
		"subdivide_regions",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("regions"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Type::anonymous(TypeKind::Record(vec![
						("min", nospan(vec3::expected_type())),
						("max", nospan(vec3::expected_type())),
						("target_edge", nospan(f32::expected_type())),
					])),
				))))),
				default: None,
			},
		],
		Rc::<Surface>::expected_type(),
		|_env, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let region_vals = args.get::<Vec<Value>>("regions")?;
			let span = args.call_span;

			let mut regions = Vec::with_capacity(region_vals.len());
			for rv in &region_vals {
				let Value::Record(fields) = rv else { continue; };
				let get_field = |k: &str| fields.iter().find(|(fk, _)| *fk == k).map(|(_, v)| v);
				let (Some(min_v), Some(max_v)) = (get_field("min"), get_field("max")) else { continue; };
				let min_p = vec3::from_value(min_v, span)?.0;
				let max_p = vec3::from_value(max_v, span)?.0;
				let target_edge = match get_field("target_edge") {
					Some(v) => f32::from_value(v, span)?.max(0.0005),
					None => 0.005,
				};
				let max_subdiv = match get_field("max_subdiv") {
					Some(v) => usize::from_value(v, span)?.min(4),
					None => 2,
				};
				if let Some(r) = crate::subdivide::SubdivRegion::new(min_p, max_p, target_edge, max_subdiv) {
					regions.push(r);
				}
			}

			let mut out = (*surface).clone();
			if !regions.is_empty() {
				for sm in &mut out.submeshes {
					crate::subdivide::subdivide_submesh_in_regions(sm, &regions);
				}
			}
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Remeshes each submesh of `surface` using Botsch-Kobbelt isotropic remeshing
	/// (edge split, collapse, valence flip, tangential relaxation, and BVH re-projection)
	/// toward `target_edge`. Setting `adaptivity > 0.0` shrinks edges in high-curvature areas
	/// (such as hands, face, and sharp creases) while keeping flat regions coarser.
	register(
		env,
		"remesh_isotropic",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("target_edge"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("iterations"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(3))),
			},
			Parameter {
				name: nospan("adaptivity"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("preserve_bounds"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(true))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let target_edge = args.get::<f32>("target_edge")?;
			let iterations = args.get_or::<i64>("iterations", 3)?.clamp(0, 16) as usize;
			let adaptivity = args.get_or("adaptivity", 0.0f32)?;
			let preserve_bounds = args.get_or("preserve_bounds", true)?;
			let out = crate::remesh::remesh_isotropic_surface(
				&surface,
				target_edge,
				iterations,
				adaptivity,
				preserve_bounds,
			);
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Wraps any triangle mesh (watertight or not) with a morphological closing on a 3D rectilinear grid:
	/// dilates by `r_bridge` (optionally overridden inside axis-aligned `r_bridge_zones` with smooth falloff),
	/// erodes back by `r_local - thickness` using an exact separable 3D EDT, supports optional local
	/// refinement boxes (`refine`, matching `sdf_mesh`), guarantees `sd <= d_mesh - thickness_local`,
	/// and extracts a single watertight mesh via Naive Surface Nets with topological non-manifold edge repair.
	register(
		env,
		"morph_wrap_mesh",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("min"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("max"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("res_x"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(96))),
			},
			Parameter {
				name: nospan("res_y"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(210))),
			},
			Parameter {
				name: nospan("res_z"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(56))),
			},
			Parameter {
				name: nospan("r_bridge"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.018))),
			},
			Parameter {
				name: nospan("thickness"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.004))),
			},
			Parameter {
				name: nospan("floor_y"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(-1000000.0))),
			},
			Parameter {
				name: nospan("color"),
				ty: nospan(rgb3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("r", nospan(crate::ast::Expr::Float(0.92))),
					("g", nospan(crate::ast::Expr::Float(0.74))),
					("b", nospan(crate::ast::Expr::Float(0.64))),
				]))),
			},
			Parameter {
				name: nospan("refine"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(
					TypeKind::Record(vec![
						("min", nospan(vec3::expected_type())),
						("max", nospan(vec3::expected_type())),
						("scale", nospan(usize::expected_type())),
					]),
				)))))),
				default: Some(nospan(crate::ast::Expr::List(Vec::new()))),
			},
			Parameter {
				name: nospan("r_bridge_zones"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(
					TypeKind::Record(vec![
						("min", nospan(vec3::expected_type())),
						("max", nospan(vec3::expected_type())),
						("r_bridge", nospan(f32::expected_type())),
					]),
				)))))),
				default: Some(nospan(crate::ast::Expr::List(Vec::new()))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let vec3(min) = args.get::<vec3>("min")?;
			let vec3(max) = args.get::<vec3>("max")?;
			let res_x = args.get_or::<i64>("res_x", 96)?.clamp(8, 320) as usize;
			let res_y = args.get_or::<i64>("res_y", 210)?.clamp(8, 480) as usize;
			let res_z = args.get_or::<i64>("res_z", 56)?.clamp(8, 256) as usize;
			let r_bridge = args.get_or("r_bridge", 0.018f32)?;
			let thickness = args.get_or("thickness", 0.004f32)?;
			let floor_y_val = args.get_or("floor_y", -1_000_000.0f32)?;
			let floor_y = if floor_y_val > -999_999.0 {
				Some(floor_y_val)
			} else {
				None
			};
			let rgb3(color) = args.get_or("color", rgb3([0.92, 0.74, 0.64]))?;
			let refine_vals = args.get_or("refine", Vec::<Value>::new())?;
			let zone_vals = args.get_or("r_bridge_zones", Vec::<Value>::new())?;
			let span = args.call_span;

			let mut refine_boxes = Vec::with_capacity(refine_vals.len());
			for rv in &refine_vals {
				if let Value::Record(fields) = rv {
					let min_v = fields.iter().find(|(k, _)| *k == "min").map(|(_, v)| v);
					let max_v = fields.iter().find(|(k, _)| *k == "max").map(|(_, v)| v);
					let scale_v = fields.iter().find(|(k, _)| *k == "scale").map(|(_, v)| v);
					if let (Some(mnv), Some(mxv)) = (min_v, max_v) {
						let vec3(r_min) = vec3::from_value(mnv, span)?;
						let vec3(r_max) = vec3::from_value(mxv, span)?;
						let scale = match scale_v {
							Some(sv) => usize::from_value(sv, span)?,
							None => 2,
						};
						refine_boxes.push(crate::sdf::SdfRefineBox {
							min: r_min,
							max: r_max,
							scale,
						});
					}
				}
			}

			let mut zones = Vec::with_capacity(zone_vals.len());
			for zv in &zone_vals {
				if let Value::Record(fields) = zv {
					let min_v = fields.iter().find(|(k, _)| *k == "min").map(|(_, v)| v);
					let max_v = fields.iter().find(|(k, _)| *k == "max").map(|(_, v)| v);
					let rb_v = fields.iter().find(|(k, _)| *k == "r_bridge").map(|(_, v)| v);
					if let (Some(mnv), Some(mxv), Some(rbv)) = (min_v, max_v, rb_v) {
						let vec3(z_min) = vec3::from_value(mnv, span)?;
						let vec3(z_max) = vec3::from_value(mxv, span)?;
						let z_rb = f32::from_value(rbv, span)?.max(0.002);
						zones.push((z_min, z_max, z_rb));
					}
				}
			}

			let feather = 0.020f32;
			let r_bridge_eval = |p: [f32; 3]| -> f32 {
				let mut val = r_bridge;
				for &(zmin, zmax, zrb) in &zones {
					let dx = (zmin[0] - p[0]).max(p[0] - zmax[0]).max(0.0);
					let dy = (zmin[1] - p[1]).max(p[1] - zmax[1]).max(0.0);
					let dz = (zmin[2] - p[2]).max(p[2] - zmax[2]).max(0.0);
					let dist = (dx * dx + dy * dy + dz * dz).sqrt();
					if dist < feather {
						let t = 1.0 - (dist / feather).clamp(0.0, 1.0);
						let s = t * t * (3.0 - 2.0 * t);
						val = val.min(r_bridge + (zrb - r_bridge) * s);
					}
				}
				val
			};

			let out = crate::morph_wrap::morph_wrap_surface_adaptive(
				&surface,
				min,
				max,
				[res_x, res_y, res_z],
				r_bridge,
				thickness,
				floor_y,
				color,
				&refine_boxes,
				if zones.is_empty() {
					None
				} else {
					Some(&r_bridge_eval)
				},
			);
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Runs a sparse cotangent-weighted Bi-Laplacian ARAP surface tension and gravity pass
	/// on each submesh of `surface`, pinning vertices according to `pin(pos) -> float` (`0..1`).
	/// Pulls free tissue taut between pinned bony anchors while preserving smooth curvature via `bi_laplacian`.
	register(
		env,
		"arap_tension",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("pin"),
				ty: nospan(Type::anonymous(TypeKind::Function {
					parameter_types: vec![nospan(vec3::expected_type())],
					return_type: Box::new(nospan(f32::expected_type())),
				})),
				default: None,
			},
			Parameter {
				name: nospan("iterations"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(4))),
			},
			Parameter {
				name: nospan("tension"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.15))),
			},
			Parameter {
				name: nospan("gravity"),
				ty: nospan(vec3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("x", nospan(crate::ast::Expr::Float(0.0))),
					("y", nospan(crate::ast::Expr::Float(0.0))),
					("z", nospan(crate::ast::Expr::Float(0.0))),
				]))),
			},
			Parameter {
				name: nospan("bi_laplacian"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.25))),
			},
			Parameter {
				name: nospan("floor_y"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(-1000000.0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|env, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let pin_fn = args.get::<Value>("pin")?;
			let iterations = args.get_or::<i64>("iterations", 4)?.clamp(0, 24) as usize;
			let tension = args.get_or("tension", 0.15f32)?;
			let gravity = args.get_or("gravity", vec3([0.0, 0.0, 0.0]))?.0;
			let bi_laplacian = args.get_or("bi_laplacian", 0.25f32)?;
			let floor_y_val = args.get_or("floor_y", -1_000_000.0f32)?;
			let floor_y = if floor_y_val > -999_999.0 {
				Some(floor_y_val)
			} else {
				None
			};
			let span = args.call_span;

			let make_vec3 = |v: [f32; 3]| {
				Value::Record(Rc::new(vec![
					("x", Value::Float(v[0])),
					("y", Value::Float(v[1])),
					("z", Value::Float(v[2])),
				]))
			};

			let mut out = (*surface).clone();
			for sm in &mut out.submeshes {
				if sm.positions.is_empty() || sm.indices.is_empty() {
					continue;
				}
				let mut pins = Vec::with_capacity(sm.positions.len());
				for &p in &sm.positions {
					let eval_args = [crate::eval::EvaluatedArg {
						name: None,
						value: Spanned::new(make_vec3(p), span),
						span,
					}];
					let res = env.invoke_callable(
						Spanned::new(pin_fn.clone(), span),
						&eval_args,
						span,
					)?;
					pins.push(f32::from_value(&res, span)?.clamp(0.0, 1.0));
				}
				crate::arap::arap_tension_submesh(
					sm,
					&pins,
					iterations,
					tension,
					gravity,
					bi_laplacian,
					floor_y,
				);
			}
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Ensures each closed submesh in `surface` has outward-facing triangle winding
	/// by flipping indices and negating vertex normals/tangent handedness when its
	/// signed volume is negative.
	register(
		env,
		"orient_outward",
		vec![Parameter {
			name: nospan("surface"),
			ty: nospan(Rc::<Surface>::expected_type()),
			default: None,
		}],
		Rc::<Surface>::expected_type(),
		|_env, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let out = crate::sculpt::orient_surface_outward(&surface);
			Ok(Value::Surface(Rc::new(out)))
		},
	);
}


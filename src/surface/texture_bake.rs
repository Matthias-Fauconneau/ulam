use super::*;

impl Surface {
	/// Attaches `texture` to every submesh using `mode: "merge"` and no channel filter.
	pub fn with_texture(&self, texture: Rc<TextureData>) -> Self {
		self.with_texture_options(texture, TextureMergeMode::Merge, &[])
	}

	/// Attaches `texture` to every submesh with explicit merge policy and optional channel filter.
	/// Valid channel names: `"color"`, `"alpha"`, `"normal"`, `"metallic_roughness"`, `"biome_mask"`, `"occlusion"`.
	pub fn with_texture_options(
		&self,
		texture: Rc<TextureData>,
		mode: TextureMergeMode,
		channels: &[String],
	) -> Self {
		let allow = |name: &str| channels.is_empty() || channels.iter().any(|c| c == name);
		let pick_channel = |name: &str,
		                    existing: &Option<Vec<u8>>,
		                    incoming: &Option<Vec<u8>>,
		                    overwritten: &mut Vec<&'static str>,
		                    static_name: &'static str|
		 -> Option<Vec<u8>> {
			if !allow(name) {
				return existing.clone();
			}
			match mode {
				TextureMergeMode::Replace => incoming.clone(),
				TextureMergeMode::Keep => existing.clone().or_else(|| incoming.clone()),
				TextureMergeMode::Merge => {
					if incoming.is_some() && existing.is_some() {
						overwritten.push(static_name);
					}
					incoming.clone().or_else(|| existing.clone())
				},
			}
		};
		Self {
			submeshes: self
				.submeshes
				.iter()
				.map(|sm| {
					let merged_texture = match &sm.texture {
						Some(existing)
							if mode != TextureMergeMode::Replace
								&& existing.width == texture.width
								&& existing.height == texture.height =>
						{
							let mut overwritten = Vec::new();
							let rgb = pick_channel("color", &existing.rgb, &texture.rgb, &mut overwritten, "color");
							let alpha = pick_channel("alpha", &existing.alpha, &texture.alpha, &mut overwritten, "alpha");
							let normal_rgb = pick_channel(
								"normal",
								&existing.normal_rgb,
								&texture.normal_rgb,
								&mut overwritten,
								"normal",
							);
							let metallic_roughness_rgb = pick_channel(
								"metallic_roughness",
								&existing.metallic_roughness_rgb,
								&texture.metallic_roughness_rgb,
								&mut overwritten,
								"metallic_roughness",
							);
							let biome_mask = pick_channel(
								"biome_mask",
								&existing.biome_mask,
								&texture.biome_mask,
								&mut overwritten,
								"biome_mask",
							);
							let occlusion = pick_channel(
								"occlusion",
								&existing.occlusion,
								&texture.occlusion,
								&mut overwritten,
								"occlusion",
							);
							let emissive_rgb = pick_channel(
								"emissive",
								&existing.emissive_rgb,
								&texture.emissive_rgb,
								&mut overwritten,
								"emissive",
							);
							if !overwritten.is_empty() {
								let label = sm
									.material
									.name
									.as_deref()
									.filter(|n| !n.is_empty())
									.unwrap_or("unnamed");
								eprintln!(
									"warning: with_texture overwrote existing channel(s) [{}] on material '{}'; pass mode: \"keep\" | \"replace\" or channels: [...] to make this explicit",
									overwritten.join(", "),
									label
								);
							}
							Rc::new(TextureData {
								width: texture.width,
								height: texture.height,
								rgb,
								alpha,
								normal_rgb,
								metallic_roughness_rgb,
								biome_mask,
								occlusion,
								emissive_rgb,
							})
						},
						Some(existing) if mode == TextureMergeMode::Merge && channels.is_empty() => {
							let label = sm
								.material
								.name
								.as_deref()
								.filter(|n| !n.is_empty())
								.unwrap_or("unnamed");
							eprintln!(
								"warning: with_texture replaced {}x{} texture with {}x{} texture on material '{}' (dimensions differ)",
								existing.width,
								existing.height,
								texture.width,
								texture.height,
								label
							);
							Rc::clone(&texture)
						},
						_ if !channels.is_empty() => Rc::new(TextureData {
							width: texture.width,
							height: texture.height,
							rgb: if allow("color") { texture.rgb.clone() } else { None },
							alpha: if allow("alpha") { texture.alpha.clone() } else { None },
							normal_rgb: if allow("normal") { texture.normal_rgb.clone() } else { None },
							metallic_roughness_rgb: if allow("metallic_roughness") {
								texture.metallic_roughness_rgb.clone()
							} else {
								None
							},
							biome_mask: if allow("biome_mask") { texture.biome_mask.clone() } else { None },
							occlusion: if allow("occlusion") { texture.occlusion.clone() } else { None },
							emissive_rgb: if allow("emissive") { texture.emissive_rgb.clone() } else { None },
						}),
						_ => Rc::clone(&texture),
					};
					SubMesh {
						positions: sm.positions.clone(),
						normals: sm.normals.clone(),
						tangents: sm.tangents.clone(),
						colors: sm.colors.clone(),
						uvs: sm.uvs.clone(),
						biome_weights: sm.biome_weights.clone(),
						joints: sm.joints.clone(),
						weights: sm.weights.clone(),
						skin_index: sm.skin_index,
						indices: sm.indices.clone(),
						material: sm.material.clone(),
						texture: Some(merged_texture),
						sdf_info: sm.sdf_info,
						instance_transforms: sm.instance_transforms.clone(),
						instance_colors: sm.instance_colors.clone(),
						instance_normals: sm.instance_normals.clone(),
						instance_joints: sm.instance_joints.clone(),
						instance_weights: sm.instance_weights.clone(),
						zones: sm.zones.clone(),
					}
				})
				.collect(),
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		}
	}

	#[allow(clippy::too_many_arguments)]
	pub fn bake(
		&self,
		against: &[&Surface],
		self_occlude: bool,
		rays: usize,
		radius: f32,
		strength: f32,
		bias: f32,
		target: AoTarget,
		resolution: usize,
		curvature: f32,
		shade_samples: usize,
		mut shade: Option<BakeShade<'_>>,
		want_border_distance: bool,
	) -> std::result::Result<Self, String> {
		use rayon::prelude::*;
		let do_ao = rays > 0 && radius > 0.0 && strength > 0.0;
		let do_curvature = curvature.abs() > 1e-6;
		if !do_ao && !do_curvature && shade.is_none() {
			return Ok(self.clone());
		}

		#[derive(Clone, Copy)]
		struct Tri {
			a: [f32; 3],
			e1: [f32; 3],
			e2: [f32; 3],
			bmin: [f32; 3],
			bmax: [f32; 3],
			center: [f32; 3],
		}
		struct BvhNode {
			bmin: [f32; 3],
			bmax: [f32; 3],
			left_or_start: usize,
			right: usize,
			count: usize, // 0 => internal node (children: left_or_start, right)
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
		let normalize3 = |v: [f32; 3], fallback: [f32; 3]| -> [f32; 3] {
			let len = dot(v, v).sqrt();
			if len > 1e-8 {
				[v[0] / len, v[1] / len, v[2] / len]
			} else {
				fallback
			}
		};
		let linear_to_srgb_u8 = |c: f32| -> u8 {
			let c = c.clamp(0.0, 1.0);
			let s = if c <= 0.003_130_8 {
				c * 12.92
			} else {
				1.055 * c.powf(1.0 / 2.4) - 0.055
			};
			(s * 255.0).round().clamp(0.0, 255.0) as u8
		};

		let mut tris = Vec::new();
		if do_ao {
			let push_surface_tris = |surface: &Surface, out_tris: &mut Vec<Tri>| {
				for sm in &surface.submeshes {
					for tri in &sm.indices {
						let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
						if i0 >= sm.positions.len()
							|| i1 >= sm.positions.len()
							|| i2 >= sm.positions.len()
						{
							continue;
						}
						let (a, b, c) = (sm.positions[i0], sm.positions[i1], sm.positions[i2]);
						let bmin = [
							a[0].min(b[0]).min(c[0]),
							a[1].min(b[1]).min(c[1]),
							a[2].min(b[2]).min(c[2]),
						];
						let bmax = [
							a[0].max(b[0]).max(c[0]),
							a[1].max(b[1]).max(c[1]),
							a[2].max(b[2]).max(c[2]),
						];
						let center = [
							(bmin[0] + bmax[0]) * 0.5,
							(bmin[1] + bmax[1]) * 0.5,
							(bmin[2] + bmax[2]) * 0.5,
						];
						out_tris.push(Tri {
							a,
							e1: sub(b, a),
							e2: sub(c, a),
							bmin,
							bmax,
							center,
						});
					}
				}
			};
			if self_occlude {
				push_surface_tris(self, &mut tris);
			}
			for occluder in against {
				push_surface_tris(occluder, &mut tris);
			}
		}
		let has_ao_bvh = do_ao && !tris.is_empty();
		if !has_ao_bvh && shade.is_none() {
			return Ok(self.clone());
		}

		fn build_bvh(tris: &mut [Tri], start: usize, end: usize, nodes: &mut Vec<BvhNode>) -> usize {
			let mut bmin = [f32::INFINITY; 3];
			let mut bmax = [f32::NEG_INFINITY; 3];
			for t in &tris[start..end] {
				for k in 0..3 {
					bmin[k] = bmin[k].min(t.bmin[k]);
					bmax[k] = bmax[k].max(t.bmax[k]);
				}
			}
			let node_idx = nodes.len();
			let count = end - start;
			if count <= 8 {
				nodes.push(BvhNode {
					bmin,
					bmax,
					left_or_start: start,
					right: 0,
					count,
				});
				return node_idx;
			}
			let ext = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];
			let axis = if ext[1] > ext[0] && ext[1] >= ext[2] {
				1
			} else if ext[2] > ext[0] && ext[2] > ext[1] {
				2
			} else {
				0
			};
			let mid = start + count / 2;
			tris[start..end].select_nth_unstable_by(mid - start, |x, y| {
				x.center[axis].total_cmp(&y.center[axis])
			});
			nodes.push(BvhNode {
				bmin,
				bmax,
				left_or_start: 0,
				right: 0,
				count: 0,
			});
			let left = build_bvh(tris, start, mid, nodes);
			let right = build_bvh(tris, mid, end, nodes);
			nodes[node_idx].left_or_start = left;
			nodes[node_idx].right = right;
			node_idx
		}

		let mut nodes = Vec::new();
		if has_ao_bvh {
			nodes.reserve(tris.len());
			let total_tris = tris.len();
			build_bvh(&mut tris, 0, total_tris, &mut nodes);
		}

		let ray_hits_aabb = |orig: [f32; 3], inv_dir: [f32; 3], bmin: [f32; 3], bmax: [f32; 3], t_max: f32| -> bool {
			let mut t0 = 0.0f32;
			let mut t1 = t_max;
			for k in 0..3 {
				let near = (bmin[k] - orig[k]) * inv_dir[k];
				let far = (bmax[k] - orig[k]) * inv_dir[k];
				let (mn, mx) = if near <= far { (near, far) } else { (far, near) };
				t0 = t0.max(mn);
				t1 = t1.min(mx);
				if t1 < t0 {
					return false;
				}
			}
			true
		};

		let ray_hits_any = |orig: [f32; 3], dir: [f32; 3], t_min: f32, t_max: f32| -> bool {
			if nodes.is_empty() {
				return false;
			}
			let inv_dir = [
				if dir[0].abs() > 1e-12 { 1.0 / dir[0] } else { 1e12 },
				if dir[1].abs() > 1e-12 { 1.0 / dir[1] } else { 1e12 },
				if dir[2].abs() > 1e-12 { 1.0 / dir[2] } else { 1e12 },
			];
			let mut stack = [0usize; 64];
			let mut sp = 1usize;
			while sp > 0 {
				sp -= 1;
				let node = &nodes[stack[sp]];
				if !ray_hits_aabb(orig, inv_dir, node.bmin, node.bmax, t_max) {
					continue;
				}
				if node.count > 0 {
					for t in &tris[node.left_or_start..node.left_or_start + node.count] {
						let pvec = cross(dir, t.e2);
						let det = dot(t.e1, pvec);
						if det.abs() < 1e-9 {
							continue;
						}
						let inv_det = 1.0 / det;
						let tvec = sub(orig, t.a);
						let u = dot(tvec, pvec) * inv_det;
						if !(0.0..=1.0).contains(&u) {
							continue;
						}
						let qvec = cross(tvec, t.e1);
						let v = dot(dir, qvec) * inv_det;
						if v < 0.0 || u + v > 1.0 {
							continue;
						}
						let dist = dot(t.e2, qvec) * inv_det;
						if dist > t_min && dist < t_max {
							return true;
						}
					}
				} else if sp + 2 <= stack.len() {
					stack[sp] = node.left_or_start;
					stack[sp + 1] = node.right;
					sp += 2;
				}
			}
			false
		};

		let effective_bias = if bias > 0.0 {
			bias
		} else {
			(radius * 0.008).max(1e-4)
		};
		let golden_angle = 2.399_963_2_f32;
		let cast_ao_at = |position: [f32; 3], normal: [f32; 3], phase_seed: usize| -> f32 {
			let nn = normalize3(normal, [0.0, 1.0, 0.0]);
			let up = if nn[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
			let t1 = normalize3(cross(up, nn), [1.0, 0.0, 0.0]);
			let t2 = cross(nn, t1);
			let orig = [
				position[0] + nn[0] * effective_bias,
				position[1] + nn[1] * effective_bias,
				position[2] + nn[2] * effective_bias,
			];
			let phase = (phase_seed as f32) * 1.618_034;
			let mut hits = 0u32;
			for r in 0..rays {
				let f = (r as f32 + 0.5) / rays as f32;
				let sin_theta = f.sqrt();
				let cos_theta = (1.0 - f).max(0.0).sqrt();
				let phi = (r as f32) * golden_angle + phase;
				let lx = sin_theta * phi.cos();
				let ly = sin_theta * phi.sin();
				let lz = cos_theta;
				let dir = [
					t1[0] * lx + t2[0] * ly + nn[0] * lz,
					t1[1] * lx + t2[1] * ly + nn[1] * lz,
					t1[2] * lx + t2[2] * ly + nn[2] * lz,
				];
				if ray_hits_any(orig, dir, effective_bias * 0.5, radius) {
					hits += 1;
				}
			}
			let occ = (hits as f32) / (rays as f32);
			(1.0 - occ * strength).clamp(0.0, 1.0)
		};

		let mut out_submeshes = Vec::with_capacity(self.submeshes.len());
		for sm in &self.submeshes {
			let normals = if sm.normals.len() == sm.positions.len() {
				sm.normals.clone()
			} else {
				Self::compute_smooth_normals(&sm.positions, &sm.indices)
			};
			let mut tri_zones: Vec<&str> = vec![""; sm.indices.len()];
			for zr in &sm.zones {
				for &[start, end] in &zr.ranges {
					let s = start.min(tri_zones.len());
					let e = end.min(tri_zones.len());
					for tz in &mut tri_zones[s..e] {
						*tz = zr.name.as_str();
					}
				}
			}

			match target {
				AoTarget::Vertex => {
					let mut colors = if sm.colors.len() == sm.positions.len() {
						sm.colors.clone()
					} else {
						vec![[1.0f32, 1.0, 1.0]; sm.positions.len()]
					};
					let mut out_normals = sm.normals.clone();
					let mut out_material = sm.material.clone();
					if let Some(ref mut shade_fn) = shade {
						let mut vert_zones: Vec<&str> = vec![""; sm.positions.len()];
						for (ti, tri) in sm.indices.iter().enumerate() {
							let tz = tri_zones[ti];
							if tz.is_empty() {
								continue;
							}
							for &vi in tri {
								let idx = vi as usize;
								if idx < vert_zones.len() && vert_zones[idx].is_empty() {
									vert_zones[idx] = tz;
								}
							}
						}
						let mut rough_sum = 0.0f32;
						let mut rough_count = 0usize;
						let mut metal_sum = 0.0f32;
						let mut metal_count = 0usize;
						let mut has_custom_normals = false;
						for (vi, (&pos, &norm)) in sm.positions.iter().zip(normals.iter()).enumerate() {
							let uv = sm.uvs.get(vi).copied().unwrap_or([0.0, 0.0]);
							let vcol = sm.colors.get(vi).copied().unwrap_or([1.0, 1.0, 1.0]);
							let s = match shade_fn {
								BakeShade::Sequential(f) => f(pos, norm, uv, vcol, vert_zones[vi], 1000.0, 0.0)?,
								BakeShade::Parallel(f) => f(pos, norm, uv, vcol, vert_zones[vi], 1000.0, 0.0)?,
							};
							if let Some(c) = s.color {
								colors[vi] = c;
							}
							if let Some(n) = s.normal {
								if !has_custom_normals {
									has_custom_normals = true;
									if out_normals.len() != sm.positions.len() {
										out_normals = normals.clone();
									}
								}
								out_normals[vi] = normalize3(n, norm);
							}
							if let Some(r) = s.roughness {
								rough_sum += r.clamp(0.0, 1.0);
								rough_count += 1;
							}
							if let Some(m) = s.metallic {
								metal_sum += m.clamp(0.0, 1.0);
								metal_count += 1;
							}
						}
						if rough_count > 0 {
							out_material.roughness = rough_sum / rough_count as f32;
						}
						if metal_count > 0 {
							out_material.metallic = metal_sum / metal_count as f32;
						}
					}
					if has_ao_bvh {
						let positions = sm.positions.as_slice();
						let normals_slice = normals.as_slice();
						colors.par_iter_mut().enumerate().for_each(|(vi, col)| {
							let ao = cast_ao_at(positions[vi], normals_slice[vi], vi);
							col[0] *= ao;
							col[1] *= ao;
							col[2] *= ao;
						});
					}
					if do_curvature && !sm.indices.is_empty() {
						let n_verts = sm.positions.len();
						let mut accum = vec![[0.0f32; 3]; n_verts];
						let mut counts = vec![0u32; n_verts];
						let mut edge_len_sum = vec![0.0f32; n_verts];
						for tri in &sm.indices {
							let edges = [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])];
							for (a, b) in edges {
								let ai = a as usize;
								let bi = b as usize;
								let pa = sm.positions[ai];
								let pb = sm.positions[bi];
								let d = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
								let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
								accum[ai][0] += pb[0];
								accum[ai][1] += pb[1];
								accum[ai][2] += pb[2];
								counts[ai] += 1;
								edge_len_sum[ai] += len;
								accum[bi][0] += pa[0];
								accum[bi][1] += pa[1];
								accum[bi][2] += pa[2];
								counts[bi] += 1;
								edge_len_sum[bi] += len;
							}
						}
						let strength_c = curvature;
						for vi in 0..n_verts {
							if counts[vi] == 0 {
								continue;
							}
							let inv = 1.0 / counts[vi] as f32;
							let avg_p = [accum[vi][0] * inv, accum[vi][1] * inv, accum[vi][2] * inv];
							let avg_len = (edge_len_sum[vi] * inv).max(1e-6);
							let p = sm.positions[vi];
							let n = normals[vi];
							// Positive when vertex juts outward relative to neighbors (convex ridge),
							// negative in crevices (concave cavity).
							let lap = [p[0] - avg_p[0], p[1] - avg_p[1], p[2] - avg_p[2]];
							let signed_curv = ((lap[0] * n[0] + lap[1] * n[1] + lap[2] * n[2]) / avg_len)
								.clamp(-1.0, 1.0);
							let mult = (1.0 + signed_curv * strength_c).clamp(0.15, 2.0);
							colors[vi][0] = (colors[vi][0] * mult).clamp(0.0, 1.0);
							colors[vi][1] = (colors[vi][1] * mult).clamp(0.0, 1.0);
							colors[vi][2] = (colors[vi][2] * mult).clamp(0.0, 1.0);
						}
					}
					out_submeshes.push(SubMesh {
						positions: sm.positions.clone(),
						normals: out_normals,
						tangents: sm.tangents.clone(),
						colors,
						uvs: sm.uvs.clone(),
						biome_weights: sm.biome_weights.clone(),
						joints: sm.joints.clone(),
						weights: sm.weights.clone(),
						skin_index: sm.skin_index,
						indices: sm.indices.clone(),
						material: out_material,
						texture: sm.texture.clone(),
						sdf_info: sm.sdf_info,
						instance_transforms: sm.instance_transforms.clone(),
						instance_colors: sm.instance_colors.clone(),
						instance_normals: sm.instance_normals.clone(),
						instance_joints: sm.instance_joints.clone(),
						instance_weights: sm.instance_weights.clone(),
						zones: sm.zones.clone(),
					});
				},
				AoTarget::Texture => {
					if sm.uvs.len() != sm.positions.len() || sm.indices.is_empty() {
						return Err(
							"bake with target \"texture\" requires a UV-mapped mesh".to_string(),
						);
					}
					let (width, height) = if resolution > 0 {
						(resolution, resolution)
					} else {
						match &sm.texture {
							Some(tex) => (tex.width.max(1) as usize, tex.height.max(1) as usize),
							None => (256, 256),
						}
					};
					let texel_count = width * height;
					let has_tangents = sm.tangents.len() == sm.positions.len();
					let mut samples: Vec<Option<(usize, [f32; 3], [f32; 3], [f32; 4], [f32; 2], [f32; 3])>> = vec![None; texel_count];
					let has_colors = sm.colors.len() == sm.positions.len();

					for (tri_idx, tri) in sm.indices.iter().enumerate() {
						let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
						if i0 >= sm.positions.len() || i1 >= sm.positions.len() || i2 >= sm.positions.len() {
							continue;
						}
						let uv0 = [sm.uvs[i0][0] * width as f32, sm.uvs[i0][1] * height as f32];
						let uv1 = [sm.uvs[i1][0] * width as f32, sm.uvs[i1][1] * height as f32];
						let uv2 = [sm.uvs[i2][0] * width as f32, sm.uvs[i2][1] * height as f32];
						let min_x = uv0[0].min(uv1[0]).min(uv2[0]).floor().max(0.0) as usize;
						let max_x = uv0[0].max(uv1[0]).max(uv2[0]).ceil().min((width - 1) as f32) as usize;
						let min_y = uv0[1].min(uv1[1]).min(uv2[1]).floor().max(0.0) as usize;
						let max_y = uv0[1].max(uv1[1]).max(uv2[1]).ceil().min((height - 1) as f32) as usize;
						let denom = (uv1[1] - uv2[1]) * (uv0[0] - uv2[0])
							+ (uv2[0] - uv1[0]) * (uv0[1] - uv2[1]);
						if denom.abs() < 1e-8 {
							continue;
						}
						let inv_denom = 1.0 / denom;
						let (p0, p1, p2) = (sm.positions[i0], sm.positions[i1], sm.positions[i2]);
						let (n0, n1, n2) = (normals[i0], normals[i1], normals[i2]);
						let tri_tan = if !has_tangents {
							let e1 = sub(p1, p0);
							let e2 = sub(p2, p0);
							let du1 = sm.uvs[i1][0] - sm.uvs[i0][0];
							let dv1 = sm.uvs[i1][1] - sm.uvs[i0][1];
							let du2 = sm.uvs[i2][0] - sm.uvs[i0][0];
							let dv2 = sm.uvs[i2][1] - sm.uvs[i0][1];
							let r_det = du1 * dv2 - du2 * dv1;
							if r_det.abs() > 1e-8 {
								let inv_r = 1.0 / r_det;
								let raw_t = [
									(e1[0] * dv2 - e2[0] * dv1) * inv_r,
									(e1[1] * dv2 - e2[1] * dv1) * inv_r,
									(e1[2] * dv2 - e2[2] * dv1) * inv_r,
								];
								let raw_b = [
									(e2[0] * du1 - e1[0] * du2) * inv_r,
									(e2[1] * du1 - e1[1] * du2) * inv_r,
									(e2[2] * du1 - e1[2] * du2) * inv_r,
								];
								let avg_n = normalize3(
									[n0[0] + n1[0] + n2[0], n0[1] + n1[1] + n2[1], n0[2] + n1[2] + n2[2]],
									[0.0, 1.0, 0.0],
								);
								let handed = if dot(cross(avg_n, raw_t), raw_b) < 0.0 {
									-1.0
								} else {
									1.0
								};
								let unit_t = normalize3(raw_t, [1.0, 0.0, 0.0]);
								[unit_t[0], unit_t[1], unit_t[2], handed]
							} else {
								[1.0, 0.0, 0.0, 1.0]
							}
						} else {
							[1.0, 0.0, 0.0, 1.0]
						};
						for py in min_y..=max_y {
							let cy = py as f32 + 0.5;
							for px in min_x..=max_x {
								let cx = px as f32 + 0.5;
								let w0 = ((uv1[1] - uv2[1]) * (cx - uv2[0])
									+ (uv2[0] - uv1[0]) * (cy - uv2[1]))
									* inv_denom;
								let w1 = ((uv2[1] - uv0[1]) * (cx - uv2[0])
									+ (uv0[0] - uv2[0]) * (cy - uv2[1]))
									* inv_denom;
								let w2 = 1.0 - w0 - w1;
								if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
									let pos = [
										p0[0] * w0 + p1[0] * w1 + p2[0] * w2,
										p0[1] * w0 + p1[1] * w1 + p2[1] * w2,
										p0[2] * w0 + p1[2] * w1 + p2[2] * w2,
									];
									let norm = [
										n0[0] * w0 + n1[0] * w1 + n2[0] * w2,
										n0[1] * w0 + n1[1] * w1 + n2[1] * w2,
										n0[2] * w0 + n1[2] * w1 + n2[2] * w2,
									];
									let tan = if has_tangents {
										let (t0, t1, t2) = (sm.tangents[i0], sm.tangents[i1], sm.tangents[i2]);
										[
											t0[0] * w0 + t1[0] * w1 + t2[0] * w2,
											t0[1] * w0 + t1[1] * w1 + t2[1] * w2,
											t0[2] * w0 + t1[2] * w1 + t2[2] * w2,
											if t0[3] < 0.0 { -1.0 } else { 1.0 },
										]
									} else {
										tri_tan
									};
									let uv = [
										sm.uvs[i0][0] * w0 + sm.uvs[i1][0] * w1 + sm.uvs[i2][0] * w2,
										sm.uvs[i0][1] * w0 + sm.uvs[i1][1] * w1 + sm.uvs[i2][1] * w2,
									];
									let vcol = if has_colors {
										let (c0, c1, c2) = (sm.colors[i0], sm.colors[i1], sm.colors[i2]);
										[
											c0[0] * w0 + c1[0] * w1 + c2[0] * w2,
											c0[1] * w0 + c1[1] * w1 + c2[1] * w2,
											c0[2] * w0 + c1[2] * w1 + c2[2] * w2,
										]
									} else {
										[1.0, 1.0, 1.0]
									};
									samples[py * width + px] = Some((tri_idx, pos, norm, tan, uv, vcol));
								}
							}
						}
					}

					if samples.iter().all(|s| s.is_none()) {
						return Err(
							"bake with target \"texture\" found no rasterizable UV area (all UV triangles are degenerate or outside [0, 1]); call unwrap_box_uvs(...) first".to_string(),
						);
					}

					let same_size_existing = sm.texture.as_deref().filter(|t| {
						t.width as usize == width && t.height as usize == height
					});

					let mut baked_occlusion: Option<Vec<u8>> = if has_ao_bvh {
						let mut occlusion: Vec<u8> = samples
							.par_iter()
							.enumerate()
							.map(|(texel_index, sample)| match sample {
								Some((_, pos, norm, _, _, _)) => {
									let ao = cast_ao_at(*pos, *norm, texel_index);
									(ao * 255.0 + 0.5).clamp(0.0, 255.0) as u8
								},
								None => 255,
							})
							.collect();

						// Multi-pass 8-neighbor gutter dilation so bilinear filtering and mipmaps
						// never bleed unhit background texels across UV chart seams.
						let mut occ_filled: Vec<bool> = samples.iter().map(|s| s.is_some()).collect();
						for _ in 0..4 {
							let snapshot = occlusion.clone();
							let filled_snap = occ_filled.clone();
							let mut changed = false;
							for py in 0..height {
								for px in 0..width {
									let idx = py * width + px;
									if filled_snap[idx] {
										continue;
									}
									let mut sum = 0u32;
									let mut count = 0u32;
									for dy in -1isize..=1 {
										for dx in -1isize..=1 {
											if dx == 0 && dy == 0 {
												continue;
											}
											let nx = px as isize + dx;
											let ny = py as isize + dy;
											if nx >= 0 && nx < width as isize && ny >= 0 && ny < height as isize {
												let n_idx = ny as usize * width + nx as usize;
												if filled_snap[n_idx] {
													sum += snapshot[n_idx] as u32;
													count += 1;
												}
											}
										}
									}
									if count > 0 {
										occlusion[idx] = (sum / count) as u8;
										occ_filled[idx] = true;
										changed = true;
									}
								}
							}
							if !changed {
								break;
							}
						}
						Some(occlusion)
					} else {
						None
					};

					let mut baked_rgb: Option<Vec<u8>> = None;
					let mut baked_mr: Option<Vec<u8>> = None;
					let mut baked_normal: Option<Vec<u8>> = None;
					let mut baked_emissive: Option<Vec<u8>> = None;

					if let Some(ref mut shade_fn) = shade {
						let mut rgb_buf = same_size_existing
							.and_then(|t| t.rgb.clone())
							.unwrap_or_else(|| vec![255u8; texel_count * 3]);
						let mut emissive_buf = same_size_existing
							.and_then(|t| t.emissive_rgb.clone())
							.unwrap_or_else(|| vec![0u8; texel_count * 3]);
						let default_r = (sm.material.roughness.clamp(0.0, 1.0) * 255.0).round() as u8;
						let default_m = (sm.material.metallic.clamp(0.0, 1.0) * 255.0).round() as u8;
						let mut mr_buf = same_size_existing
							.and_then(|t| t.metallic_roughness_rgb.clone())
							.unwrap_or_else(|| {
								let mut buf = vec![0u8; texel_count * 3];
								for i in 0..texel_count {
									buf[i * 3 + 1] = default_r;
									buf[i * 3 + 2] = default_m;
								}
								buf
							});
						let mut normal_buf = same_size_existing
							.and_then(|t| t.normal_rgb.clone())
							.unwrap_or_else(|| {
								let mut buf = vec![128u8; texel_count * 3];
								for i in 0..texel_count {
									buf[i * 3 + 2] = 255;
								}
								buf
							});
						let mut has_color = false;
						let mut has_mr = false;
						let mut has_normal = false;
						let mut has_emissive = false;

						let grid_n = if shade_samples <= 1 {
							1usize
						} else {
							(shade_samples as f32).sqrt().ceil().clamp(2.0, 4.0) as usize
						};
						let mut sub_offsets: Vec<[f32; 2]> = Vec::with_capacity(grid_n * grid_n);
						for gy in 0..grid_n {
							for gx in 0..grid_n {
								sub_offsets.push([
									(gx as f32 + 0.5) / grid_n as f32,
									(gy as f32 + 0.5) / grid_n as f32,
								]);
							}
						}

						// Precompute vertex border distances once per submesh (BVH-accelerated)
						// and barycentrically interpolate per sample inside the texel loop.
						let vertex_border_dists: Vec<f32> = if want_border_distance {
							Self::submesh_border_distances(sm)
						} else {
							Vec::new()
						};

						// Borrow plain slices so `shade_texel` is `Sync` (avoiding capturing `&SubMesh`).
						let sm_indices = sm.indices.as_slice();
						let sm_positions = sm.positions.as_slice();
						let sm_uvs = sm.uvs.as_slice();
						let sm_colors = sm.colors.as_slice();

						// Helper to shade a single texel given a read-only or mutable callback.
						let shade_texel = |idx: usize,
							sample: &(usize, [f32; 3], [f32; 3], [f32; 4], [f32; 2], [f32; 3]),
							rgb_out: &mut [u8],
							emissive_out: &mut [u8],
							mr_out: &mut [u8],
							normal_out: &mut [u8],
							call: &mut dyn FnMut([f32; 3], [f32; 3], [f32; 2], [f32; 3], &str, f32, f32) -> std::result::Result<ShadeSample, String>|
						 -> std::result::Result<(bool, bool, bool, bool), String> {
							let (tri_idx, pos, norm, tan, uv, vcol) = sample;
							let zone = tri_zones[*tri_idx];
							let unit_n = normalize3(*norm, [0.0, 1.0, 0.0]);

							let raw_t = [
								tan[0] - unit_n[0] * dot([tan[0], tan[1], tan[2]], unit_n),
								tan[1] - unit_n[1] * dot([tan[0], tan[1], tan[2]], unit_n),
								tan[2] - unit_n[2] * dot([tan[0], tan[1], tan[2]], unit_n),
							];
							let up = if unit_n[1].abs() < 0.9 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
							let fallback_t = normalize3(cross(up, unit_n), [1.0, 0.0, 0.0]);
							let t_vec = normalize3(raw_t, fallback_t);
							let handed = if tan[3] < 0.0 { -1.0 } else { 1.0 };
							let b_vec = [
								(unit_n[1] * t_vec[2] - unit_n[2] * t_vec[1]) * handed,
								(unit_n[2] * t_vec[0] - unit_n[0] * t_vec[2]) * handed,
								(unit_n[0] * t_vec[1] - unit_n[1] * t_vec[0]) * handed,
							];

							let mut c_sum = [0.0f32; 3];
							let mut c_cnt = 0u32;
							let mut e_sum = [0.0f32; 3];
							let mut e_cnt = 0u32;
							let mut r_sum = 0.0f32;
							let mut r_cnt = 0u32;
							let mut m_sum = 0.0f32;
							let mut m_cnt = 0u32;
							let mut n_sum = [0.0f32; 3];
							let mut n_cnt = 0u32;

							let mut accumulate = |s: ShadeSample, sn_base: [f32; 3]| {
								if let Some(c) = s.color {
									c_sum[0] += c[0];
									c_sum[1] += c[1];
									c_sum[2] += c[2];
									c_cnt += 1;
								}
								if let Some(e) = s.emissive {
									e_sum[0] += e[0];
									e_sum[1] += e[1];
									e_sum[2] += e[2];
									e_cnt += 1;
								}
								if let Some(r) = s.roughness {
									r_sum += r.clamp(0.0, 1.0);
									r_cnt += 1;
								}
								if let Some(m) = s.metallic {
									m_sum += m.clamp(0.0, 1.0);
									m_cnt += 1;
								}
								if let Some(sn) = s.normal {
									let world_sn = normalize3(sn, sn_base);
									n_sum[0] += world_sn[0];
									n_sum[1] += world_sn[1];
									n_sum[2] += world_sn[2];
									n_cnt += 1;
								}
							};

							let tri_texel = sm_indices[*tri_idx];
							let (ti0, ti1, ti2) = (tri_texel[0] as usize, tri_texel[1] as usize, tri_texel[2] as usize);
							let (tp0, tp1, tp2) = (sm_positions[ti0], sm_positions[ti1], sm_positions[ti2]);
							let interp_border_dist = |w0: f32, w1: f32, w2: f32| -> f32 {
								if vertex_border_dists.is_empty() {
									1000.0
								} else {
									vertex_border_dists[ti0] * w0
										+ vertex_border_dists[ti1] * w1
										+ vertex_border_dists[ti2] * w2
								}
							};
							let center_border_dist = if vertex_border_dists.is_empty() {
								1000.0
							} else {
								let e0 = [tp1[0] - tp0[0], tp1[1] - tp0[1], tp1[2] - tp0[2]];
								let e1 = [tp2[0] - tp0[0], tp2[1] - tp0[1], tp2[2] - tp0[2]];
								let e2 = [pos[0] - tp0[0], pos[1] - tp0[1], pos[2] - tp0[2]];
								let d00 = dot(e0, e0);
								let d01 = dot(e0, e1);
								let d11 = dot(e1, e1);
								let d20 = dot(e2, e0);
								let d21 = dot(e2, e1);
								let denom = d00 * d11 - d01 * d01;
								if denom.abs() > 1e-12 {
									let inv = 1.0 / denom;
									let v = ((d11 * d20 - d01 * d21) * inv).clamp(0.0, 1.0);
									let w = ((d00 * d21 - d01 * d20) * inv).clamp(0.0, 1.0);
									let u = (1.0 - v - w).clamp(0.0, 1.0);
									let s = (u + v + w).max(1e-6);
									interp_border_dist(u / s, v / s, w / s)
								} else {
									(vertex_border_dists[ti0] + vertex_border_dists[ti1] + vertex_border_dists[ti2])
										/ 3.0
								}
							};
							let e1 = [tp1[0] - tp0[0], tp1[1] - tp0[1], tp1[2] - tp0[2]];
							let e2 = [tp2[0] - tp0[0], tp2[1] - tp0[1], tp2[2] - tp0[2]];
							let cx = e1[1] * e2[2] - e1[2] * e2[1];
							let cy = e1[2] * e2[0] - e1[0] * e2[2];
							let cz = e1[0] * e2[1] - e1[1] * e2[0];
							let world_area = 0.5 * (cx * cx + cy * cy + cz * cz).sqrt();
							let (tu0, tu1, tu2) = (sm_uvs[ti0], sm_uvs[ti1], sm_uvs[ti2]);
							let uv_px_area = 0.5
								* ((tu1[0] - tu0[0]) * (tu2[1] - tu0[1]) - (tu2[0] - tu0[0]) * (tu1[1] - tu0[1])).abs()
								* (width as f32 * height as f32);
							let texel_world_size = if uv_px_area > 1e-8 && world_area > 1e-12 {
								(world_area / uv_px_area).sqrt()
							} else {
								0.0
							};
							if grid_n == 1 {
								let s = call(*pos, unit_n, *uv, *vcol, zone, center_border_dist, texel_world_size)?;
								accumulate(s, unit_n);
							} else {
								let tri = sm_indices[*tri_idx];
								let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
								let uv0 = [sm_uvs[i0][0] * width as f32, sm_uvs[i0][1] * height as f32];
								let uv1 = [sm_uvs[i1][0] * width as f32, sm_uvs[i1][1] * height as f32];
								let uv2 = [sm_uvs[i2][0] * width as f32, sm_uvs[i2][1] * height as f32];
								let denom = (uv1[1] - uv2[1]) * (uv0[0] - uv2[0])
									+ (uv2[0] - uv1[0]) * (uv0[1] - uv2[1]);
								let px = idx % width;
								let py = idx / width;
								let mut hits = 0u32;
								if denom.abs() >= 1e-8 {
									let inv_denom = 1.0 / denom;
									let (p0, p1, p2) = (sm_positions[i0], sm_positions[i1], sm_positions[i2]);
									let (n0, n1, n2) = (normals[i0], normals[i1], normals[i2]);
									for &[ox, oy] in &sub_offsets {
										let cx = px as f32 + ox;
										let cy = py as f32 + oy;
										let w0 = ((uv1[1] - uv2[1]) * (cx - uv2[0])
											+ (uv2[0] - uv1[0]) * (cy - uv2[1]))
											* inv_denom;
										let w1 = ((uv2[1] - uv0[1]) * (cx - uv2[0])
											+ (uv0[0] - uv2[0]) * (cy - uv2[1]))
											* inv_denom;
										let w2 = 1.0 - w0 - w1;
										if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
											let spos = [
												p0[0] * w0 + p1[0] * w1 + p2[0] * w2,
												p0[1] * w0 + p1[1] * w1 + p2[1] * w2,
												p0[2] * w0 + p1[2] * w1 + p2[2] * w2,
											];
											let snorm = normalize3(
												[
													n0[0] * w0 + n1[0] * w1 + n2[0] * w2,
													n0[1] * w0 + n1[1] * w1 + n2[1] * w2,
													n0[2] * w0 + n1[2] * w1 + n2[2] * w2,
												],
												unit_n,
											);
											let suv = [
												sm_uvs[i0][0] * w0 + sm_uvs[i1][0] * w1 + sm_uvs[i2][0] * w2,
												sm_uvs[i0][1] * w0 + sm_uvs[i1][1] * w1 + sm_uvs[i2][1] * w2,
											];
											let svcol = if has_colors {
												let (c0, c1, c2) = (sm_colors[i0], sm_colors[i1], sm_colors[i2]);
												[
													c0[0] * w0 + c1[0] * w1 + c2[0] * w2,
													c0[1] * w0 + c1[1] * w1 + c2[1] * w2,
													c0[2] * w0 + c1[2] * w1 + c2[2] * w2,
												]
											} else {
												*vcol
											};
											let s = call(spos, snorm, suv, svcol, zone, interp_border_dist(w0, w1, w2), texel_world_size)?;
											accumulate(s, snorm);
											hits += 1;
										}
									}
								}
								if hits == 0 {
									let s = call(*pos, unit_n, *uv, *vcol, zone, center_border_dist, texel_world_size)?;
									accumulate(s, unit_n);
								}
							}

							let mut c_flag = false;
							let mut e_flag = false;
							let mut mr_flag = false;
							let mut n_flag = false;
							if c_cnt > 0 {
								let inv = 1.0 / c_cnt as f32;
								rgb_out[0] = linear_to_srgb_u8(c_sum[0] * inv);
								rgb_out[1] = linear_to_srgb_u8(c_sum[1] * inv);
								rgb_out[2] = linear_to_srgb_u8(c_sum[2] * inv);
								c_flag = true;
							}
							if e_cnt > 0 {
								let inv = 1.0 / e_cnt as f32;
								emissive_out[0] = linear_to_srgb_u8(e_sum[0] * inv);
								emissive_out[1] = linear_to_srgb_u8(e_sum[1] * inv);
								emissive_out[2] = linear_to_srgb_u8(e_sum[2] * inv);
								e_flag = true;
							}
							if r_cnt > 0 || m_cnt > 0 {
								if r_cnt > 0 {
									mr_out[1] = ((r_sum / r_cnt as f32).clamp(0.0, 1.0) * 255.0).round() as u8;
								}
								if m_cnt > 0 {
									mr_out[2] = ((m_sum / m_cnt as f32).clamp(0.0, 1.0) * 255.0).round() as u8;
								}
								mr_flag = true;
							}
							if n_cnt > 0 {
								let world_sn = normalize3(n_sum, unit_n);
								let tx = dot(world_sn, t_vec);
								let ty = dot(world_sn, b_vec);
								let tz = dot(world_sn, unit_n);
								normal_out[0] = ((tx * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
								normal_out[1] = ((ty * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
								normal_out[2] = ((tz * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
								n_flag = true;
							}
							Ok((c_flag, e_flag, mr_flag, n_flag))
						};

						match shade_fn {
							BakeShade::Parallel(par_fn) => {
								use std::sync::atomic::{AtomicBool, Ordering};
								let a_color = AtomicBool::new(false);
								let a_emissive = AtomicBool::new(false);
								let a_mr = AtomicBool::new(false);
								let a_normal = AtomicBool::new(false);
								let res: std::result::Result<(), String> = samples
									.par_iter()
									.zip(rgb_buf.par_chunks_exact_mut(3))
									.zip(emissive_buf.par_chunks_exact_mut(3))
									.zip(mr_buf.par_chunks_exact_mut(3))
									.zip(normal_buf.par_chunks_exact_mut(3))
									.enumerate()
									.try_for_each(|(idx, ((((sample, rgb_out), em_out), mr_out), nrm_out))| {
										let Some(sample) = sample else {
											return Ok(());
										};
										let mut adapter = |p, n, uv, c, z: &str, bd, tw| par_fn(p, n, uv, c, z, bd, tw);
										let (cf, ef, mrf, nf) = shade_texel(idx, sample, rgb_out, em_out, mr_out, nrm_out, &mut adapter)?;
										if cf { a_color.store(true, Ordering::Relaxed); }
										if ef { a_emissive.store(true, Ordering::Relaxed); }
										if mrf { a_mr.store(true, Ordering::Relaxed); }
										if nf { a_normal.store(true, Ordering::Relaxed); }
										Ok(())
									});
								res?;
								has_color = a_color.load(Ordering::Relaxed);
								has_emissive = a_emissive.load(Ordering::Relaxed);
								has_mr = a_mr.load(Ordering::Relaxed);
								has_normal = a_normal.load(Ordering::Relaxed);
							},
							BakeShade::Sequential(seq_fn) => {
								for (idx, sample) in samples.iter().enumerate() {
									let Some(sample) = sample else {
										continue;
									};
									let base = idx * 3;
									let (cf, ef, mrf, nf) = shade_texel(
										idx,
										sample,
										&mut rgb_buf[base..base + 3],
										&mut emissive_buf[base..base + 3],
										&mut mr_buf[base..base + 3],
										&mut normal_buf[base..base + 3],
										*seq_fn,
									)?;
									has_color |= cf;
									has_emissive |= ef;
									has_mr |= mrf;
									has_normal |= nf;
								}
							},
						}

						let dilate_rgb = |buf: &mut Vec<u8>| {
							let mut filled: Vec<bool> = samples.iter().map(|s| s.is_some()).collect();
							for _ in 0..4 {
								let snapshot = buf.clone();
								let filled_snap = filled.clone();
								let mut changed = false;
								for py in 0..height {
									for px in 0..width {
										let idx = py * width + px;
										if filled_snap[idx] {
											continue;
										}
										let mut sum = [0u32; 3];
										let mut count = 0u32;
										for dy in -1isize..=1 {
											for dx in -1isize..=1 {
												if dx == 0 && dy == 0 {
													continue;
												}
												let nx = px as isize + dx;
												let ny = py as isize + dy;
												if nx >= 0 && nx < width as isize && ny >= 0 && ny < height as isize {
													let n_idx = ny as usize * width + nx as usize;
													if filled_snap[n_idx] {
														sum[0] += snapshot[n_idx * 3] as u32;
														sum[1] += snapshot[n_idx * 3 + 1] as u32;
														sum[2] += snapshot[n_idx * 3 + 2] as u32;
														count += 1;
													}
												}
											}
										}
										if count > 0 {
											buf[idx * 3] = (sum[0] / count) as u8;
											buf[idx * 3 + 1] = (sum[1] / count) as u8;
											buf[idx * 3 + 2] = (sum[2] / count) as u8;
											filled[idx] = true;
											changed = true;
										}
									}
								}
								if !changed {
									break;
								}
							}
						};

						if has_color {
							dilate_rgb(&mut rgb_buf);
							baked_rgb = Some(rgb_buf);
						}
						if has_mr {
							dilate_rgb(&mut mr_buf);
							baked_mr = Some(mr_buf);
						}
						if has_normal {
							dilate_rgb(&mut normal_buf);
							baked_normal = Some(normal_buf);
						}
						if has_emissive {
							dilate_rgb(&mut emissive_buf);
							baked_emissive = Some(emissive_buf);
						}
					}

					let baked_has_rgb = baked_rgb.is_some();
					let new_tex = match same_size_existing {
						Some(existing) => {
							let mut cloned = existing.clone();
							if let Some(occ) = baked_occlusion.take() {
								cloned.occlusion = Some(occ);
							}
							if let Some(rgb) = baked_rgb {
								cloned.rgb = Some(rgb);
							}
							if let Some(mr) = baked_mr {
								cloned.metallic_roughness_rgb = Some(mr);
							}
							if let Some(nrm) = baked_normal {
								cloned.normal_rgb = Some(nrm);
							}
							if let Some(em) = baked_emissive {
								cloned.emissive_rgb = Some(em);
							}
							Rc::new(cloned)
						},
						None => Rc::new(TextureData {
							width: width as u32,
							height: height as u32,
							rgb: baked_rgb,
							alpha: None,
							normal_rgb: baked_normal,
							metallic_roughness_rgb: baked_mr,
							biome_mask: None,
							occlusion: baked_occlusion,
							emissive_rgb: baked_emissive,
						}),
					};

					// Avoid double-multiplying vertex COLOR_0 * baseColorTexture when albedo is baked into the texture.
					let out_colors = if baked_has_rgb {
						Vec::new()
					} else {
						sm.colors.clone()
					};

					out_submeshes.push(SubMesh {
						positions: sm.positions.clone(),
						normals: sm.normals.clone(),
						tangents: sm.tangents.clone(),
						colors: out_colors,
						uvs: sm.uvs.clone(),
						biome_weights: sm.biome_weights.clone(),
						joints: sm.joints.clone(),
						weights: sm.weights.clone(),
						skin_index: sm.skin_index,
						indices: sm.indices.clone(),
						material: sm.material.clone(),
						texture: Some(new_tex),
						sdf_info: sm.sdf_info,
						instance_transforms: sm.instance_transforms.clone(),
						instance_colors: sm.instance_colors.clone(),
						instance_normals: sm.instance_normals.clone(),
						instance_joints: sm.instance_joints.clone(),
						instance_weights: sm.instance_weights.clone(),
						zones: sm.zones.clone(),
					});
				},
			}
		}

		Ok(Self {
			submeshes: out_submeshes,
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		})
	}

	pub fn with_material(
		&self,
		roughness: f32,
		metallic: f32,
		name: Option<String>,
		alpha_cutoff: Option<f32>,
		alpha_mode: Option<AlphaMode>,
	) -> Self {
		self.with_material_ext(
			roughness,
			metallic,
			name,
			alpha_cutoff,
			alpha_mode,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
			None,
		)
	}

	#[allow(clippy::too_many_arguments)]
	pub fn with_material_ext(
		&self,
		roughness: f32,
		metallic: f32,
		name: Option<String>,
		alpha_cutoff: Option<f32>,
		alpha_mode: Option<AlphaMode>,
		sheen_color: Option<[f32; 3]>,
		sheen_roughness: Option<f32>,
		anisotropy_strength: Option<f32>,
		anisotropy_rotation: Option<f32>,
		clearcoat: Option<f32>,
		clearcoat_roughness: Option<f32>,
		emissive: Option<[f32; 3]>,
		emissive_strength: Option<f32>,
		normal_scale: Option<f32>,
		transmission: Option<f32>,
		ior: Option<f32>,
		thickness: Option<f32>,
		attenuation_color: Option<[f32; 3]>,
		attenuation_distance: Option<f32>,
		iridescence: Option<f32>,
		iridescence_ior: Option<f32>,
	) -> Self {
		let r = roughness.clamp(0.0, 1.0);
		let m = metallic.clamp(0.0, 1.0);
		let ac = alpha_cutoff.map(|c| c.clamp(0.0, 1.0));
		let sc = sheen_color.map(|c| [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)]);
		let sr = sheen_roughness.map(|v| v.clamp(0.0, 1.0));
		let aniso_s = anisotropy_strength.map(|v| v.clamp(0.0, 1.0));
		let cc = clearcoat.map(|v| v.clamp(0.0, 1.0));
		let cc_r = clearcoat_roughness.map(|v| v.clamp(0.0, 1.0));
		let em = emissive.map(|c| [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)]);
		let em_s = emissive_strength.map(|v| v.max(0.0));
		let ns = normal_scale.map(|v| v.max(0.0));
		let tr = transmission.map(|v| v.clamp(0.0, 1.0));
		let ior_v = ior.map(|v| v.max(1.0));
		let thick = thickness.map(|v| v.max(0.0));
		let att_c = attenuation_color.map(|c| [c[0].clamp(0.0, 1.0), c[1].clamp(0.0, 1.0), c[2].clamp(0.0, 1.0)]);
		let att_d = attenuation_distance.map(|v| v.max(1e-4));
		let irid = iridescence.map(|v| v.clamp(0.0, 1.0));
		let irid_ior = iridescence_ior.map(|v| v.max(1.0));
		let keep_names = self.submeshes.len() > 1
			&& crate::eval::trace::should_keep_submeshes(name.as_deref());
		Self {
			submeshes: self
				.submeshes
				.iter()
				.map(|sm| {
					let mat_name = if keep_names {
						sm.material.name.clone().or_else(|| name.clone())
					} else {
						name.clone()
					};
					SubMesh {
					positions: sm.positions.clone(),
					normals: sm.normals.clone(),
					tangents: sm.tangents.clone(),
					colors: sm.colors.clone(),
					uvs: sm.uvs.clone(),
					biome_weights: sm.biome_weights.clone(),
					joints: sm.joints.clone(),
					weights: sm.weights.clone(),
					skin_index: sm.skin_index,
					indices: sm.indices.clone(),
					material: PbrMaterial {
						name: mat_name,
						roughness: r,
						metallic: m,
						alpha_cutoff: ac,
						alpha_mode,
						sheen_color: sc.or(sm.material.sheen_color),
						sheen_roughness: sr.or(sm.material.sheen_roughness),
						anisotropy_strength: aniso_s.or(sm.material.anisotropy_strength),
						anisotropy_rotation: anisotropy_rotation.or(sm.material.anisotropy_rotation),
						clearcoat: cc.or(sm.material.clearcoat),
						clearcoat_roughness: cc_r.or(sm.material.clearcoat_roughness),
						emissive: em.or(sm.material.emissive),
						emissive_strength: em_s.or(sm.material.emissive_strength),
						normal_scale: ns.or(sm.material.normal_scale),
						transmission: tr.or(sm.material.transmission),
						ior: ior_v.or(sm.material.ior),
						thickness: thick.or(sm.material.thickness),
						attenuation_color: att_c.or(sm.material.attenuation_color),
						attenuation_distance: att_d.or(sm.material.attenuation_distance),
						iridescence: irid.or(sm.material.iridescence),
						iridescence_ior: irid_ior.or(sm.material.iridescence_ior),
						transferred_normals: sm.material.transferred_normals,
						allowed_contacts: sm.material.allowed_contacts.clone(),
					},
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
				.collect(),
			joints: self.joints.clone(),
			skins: self.skins.clone(),
			placements: self.placements.clone(),
		}
	}

	pub fn with_allowed_contact(
		&self,
		partner: String,
		max_depth: Option<f32>,
		reason: Option<String>,
	) -> Self {
		let mut out = self.clone();
		for sm in &mut out.submeshes {
			if let Some(existing) = sm.material.allowed_contacts.iter_mut().find(|c| c.partner == partner) {
				existing.max_depth = max_depth;
				existing.reason = reason.clone();
			} else {
				sm.material.allowed_contacts.push(AllowedContact {
					partner: partner.clone(),
					max_depth,
					reason: reason.clone(),
				});
			}
		}
		out
	}

	/// Assigns non-overlapping 3x2 box-projected UVs per submesh based on each triangle's
	/// dominant face normal, splitting only UV seam vertices while preserving smooth normals
	/// and all other vertex attributes.
	pub fn unwrap_box_uvs(&self, gutter: f32) -> Surface {
		let pad = gutter.clamp(0.0, 0.25);
		let out_submeshes = self
			.submeshes
			.iter()
			.map(|sm| {
				if sm.positions.is_empty() || sm.indices.is_empty() {
					return sm.clone();
				}
				let mut min_p = [f32::INFINITY; 3];
				let mut max_p = [f32::NEG_INFINITY; 3];
				for p in &sm.positions {
					for axis in 0..3 {
						if p[axis] < min_p[axis] {
							min_p[axis] = p[axis];
						}
						if p[axis] > max_p[axis] {
							max_p[axis] = p[axis];
						}
					}
				}
				let ext = [
					(max_p[0] - min_p[0]).max(1e-6),
					(max_p[1] - min_p[1]).max(1e-6),
					(max_p[2] - min_p[2]).max(1e-6),
				];
				let cell_w = 1.0 / 3.0;
				let cell_h = 1.0 / 2.0;
				let has_normals = sm.normals.len() == sm.positions.len();
				let has_tangents = sm.tangents.len() == sm.positions.len();
				let has_colors = sm.colors.len() == sm.positions.len();
				let has_biome = sm.biome_weights.len() == sm.positions.len();
				let has_joints = sm.joints.len() == sm.positions.len();
				let has_weights = sm.weights.len() == sm.positions.len();

				let mut remap: std::collections::HashMap<(usize, u8), u32> =
					std::collections::HashMap::with_capacity(sm.positions.len());
				let mut positions = Vec::with_capacity(sm.positions.len());
				let mut normals = if has_normals { Vec::with_capacity(sm.positions.len()) } else { Vec::new() };
				let mut tangents = if has_tangents { Vec::with_capacity(sm.positions.len()) } else { Vec::new() };
				let mut colors = if has_colors { Vec::with_capacity(sm.positions.len()) } else { Vec::new() };
				let mut uvs = Vec::with_capacity(sm.positions.len());
				let mut biome_weights = if has_biome { Vec::with_capacity(sm.positions.len()) } else { Vec::new() };
				let mut joints = if has_joints { Vec::with_capacity(sm.positions.len()) } else { Vec::new() };
				let mut weights = if has_weights { Vec::with_capacity(sm.positions.len()) } else { Vec::new() };
				let mut indices = Vec::with_capacity(sm.indices.len());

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
					let fn_raw = [
						e1[1] * e2[2] - e1[2] * e2[1],
						e1[2] * e2[0] - e1[0] * e2[2],
						e1[0] * e2[1] - e1[1] * e2[0],
					];
					let ax = fn_raw[0].abs();
					let ay = fn_raw[1].abs();
					let az = fn_raw[2].abs();
					let face_id: u8 = if ax >= ay && ax >= az {
						if fn_raw[0] >= 0.0 { 0 } else { 1 }
					} else if ay >= ax && ay >= az {
						if fn_raw[1] >= 0.0 { 2 } else { 3 }
					} else if fn_raw[2] >= 0.0 {
						4
					} else {
						5
					};
					let (col, row) = ((face_id % 3) as f32, (face_id / 3) as f32);
					let mut out_tri = [0u32; 3];
					for (corner, &orig_vi) in [i0, i1, i2].iter().enumerate() {
						let new_vi = if let Some(&existing) = remap.get(&(orig_vi, face_id)) {
							existing
						} else {
							let p = sm.positions[orig_vi];
							let nx = (p[0] - min_p[0]) / ext[0];
							let ny = (p[1] - min_p[1]) / ext[1];
							let nz = (p[2] - min_p[2]) / ext[2];
							let (lu, lv) = match face_id {
								0 => (nz, ny),
								1 => (1.0 - nz, ny),
								2 => (nx, nz),
								3 => (nx, 1.0 - nz),
								4 => (nx, ny),
								_ => (1.0 - nx, ny),
							};
							let su = pad + lu.clamp(0.0, 1.0) * (1.0 - 2.0 * pad);
							let sv = pad + lv.clamp(0.0, 1.0) * (1.0 - 2.0 * pad);
							let u = (col + su) * cell_w;
							let v = (row + sv) * cell_h;
							let id = positions.len() as u32;
							positions.push(p);
							if has_normals {
								normals.push(sm.normals[orig_vi]);
							}
							if has_tangents {
								tangents.push(sm.tangents[orig_vi]);
							}
							if has_colors {
								colors.push(sm.colors[orig_vi]);
							}
							uvs.push([u, v]);
							if has_biome {
								biome_weights.push(sm.biome_weights[orig_vi]);
							}
							if has_joints {
								joints.push(sm.joints[orig_vi]);
							}
							if has_weights {
								weights.push(sm.weights[orig_vi]);
							}
							remap.insert((orig_vi, face_id), id);
							id
						};
						out_tri[corner] = new_vi;
					}
					indices.push(out_tri);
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

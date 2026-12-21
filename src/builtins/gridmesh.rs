use std::rc::Rc;
use crate::{
	eval::{
		Value, extract, Environment, EvaluatedArg, FromValue, Result,
		Span, TypeError,
		builtins::{register_with_named_args as register, Args},
	},
	ast::{
		Type, TypeKind,
		span::{Spanned, nospan},
		Parameter,
	},
};
use super::{vec3, rgb3};
use crate::surface::{Surface, TextureData};

pub(super) fn register_gridmesh<'t>(env: &mut Environment<'t>) {
	register(
		env,
		"gridmesh",
		vec![
			Parameter {
				name: nospan("eval_point"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(f32::expected_type()), nospan(f32::expected_type())],
						return_type: Box::new(nospan(Type {
							kind: TypeKind::Record(vec![
								("position", nospan(vec3::expected_type())),
								("color", nospan(rgb3::expected_type())),
							]),
							alias: Some("Vertex"),
						})),
					},
					alias: None,
				}),
				default: None,
			},
			Parameter {
				name: nospan("res_u"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(4))),
			},
			Parameter {
				name: nospan("res_v"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(4))),
			},
			Parameter {
				name: nospan("tex_res"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|env, args: &mut Args| {
			let res_u = args.get_or("res_u", 4)?;
			let res_v = args.get_or("res_v", 4)?;
			let eval_point = args.get::<Value>("eval_point")?;
			let tex_res = args.get_or("tex_res", 0usize)?;
			let mut positions = Vec::new();
			let mut normals: Vec<[f32; 3]> = Vec::new();
			let mut has_normal = false;
			let mut explicit_tangents: Vec<Option<[f32; 3]>> = Vec::new();
			let mut vertex_grid_coords: Vec<(usize, usize)> = Vec::new();
			let mut grid_positions: Vec<[f32; 3]> = vec![[0.0; 3]; (res_u + 1) * (res_v + 1)];
			let mut colors = Vec::new();
			let mut uvs = Vec::new();
			let mut biome_weights: Vec<f32> = Vec::new();
			let mut has_biome_weight = false;
			let mut vert_joints: Vec<[u16; 4]> = Vec::new();
			let mut vert_weights: Vec<[f32; 4]> = Vec::new();
			let mut has_skin = false;
			let mut grid_idx = vec![vec![0u32; res_v + 1]; res_u + 1];

			let eps_sq = 1e-8;
			let span = args.call_span;

			struct EvalSample {
				pos: vec3,
				col: rgb3,
				normal: Option<vec3>,
				tangent: Option<vec3>,
				biome_weight: Option<f32>,
				alpha: Option<f32>,
				bump: Option<f32>,
				roughness: Option<f32>,
				metallic: Option<f32>,
				skin: Option<([u16; 4], [f32; 4])>,
			}

			struct GridmeshJit {
				closure: crate::eval::jit::CompiledClosure,
				u_slot: usize,
				v_slot: usize,
				max_slots: usize,
				pos_slots: [usize; 3],
				col_slots: [usize; 3],
				norm_slots: Option<[usize; 3]>,
				tangent_slots: Option<[usize; 3]>,
				bw_slot: Option<usize>,
				alpha_slot: Option<usize>,
				bump_slot: Option<usize>,
				roughness_slot: Option<usize>,
				metallic_slot: Option<usize>,
				joint_slot: Option<usize>,
				joints_slots: Option<[usize; 4]>,
				weights_slots: Option<[usize; 4]>,
			}

			impl GridmeshJit {
				fn new(closure: crate::eval::jit::CompiledClosure) -> Option<Self> {
					if closure.input_slots() != 2 {
						return None;
					}
					let out_slots = closure.float_output_slots()?;
					let max_slots = out_slots.max(4);
					if max_slots > 64 {
						return None;
					}
					let norm_slots = match (
						closure.ret_record_float_slot("normal", Some("x")),
						closure.ret_record_float_slot("normal", Some("y")),
						closure.ret_record_float_slot("normal", Some("z")),
					) {
						(Some(nx), Some(ny), Some(nz)) => Some([nx, ny, nz]),
						_ => None,
					};
					let tangent_slots = match (
						closure.ret_record_float_slot("tangent", Some("x")),
						closure.ret_record_float_slot("tangent", Some("y")),
						closure.ret_record_float_slot("tangent", Some("z")),
					) {
						(Some(tx), Some(ty), Some(tz)) => Some([tx, ty, tz]),
						_ => None,
					};
					let joints_slots = match (
						closure.ret_record_int_slot("joints", Some("j0")),
						closure.ret_record_int_slot("joints", Some("j1")),
						closure.ret_record_int_slot("joints", Some("j2")),
						closure.ret_record_int_slot("joints", Some("j3")),
					) {
						(Some(a), Some(b), Some(c), Some(d)) => Some([a, b, c, d]),
						_ => None,
					};
					let weights_slots = match (
						closure.ret_record_float_slot("weights", Some("w0")),
						closure.ret_record_float_slot("weights", Some("w1")),
						closure.ret_record_float_slot("weights", Some("w2")),
						closure.ret_record_float_slot("weights", Some("w3")),
					) {
						(Some(a), Some(b), Some(c), Some(d)) => Some([a, b, c, d]),
						_ => None,
					};
					Some(Self {
						u_slot: closure.param_float_slot("u")?,
						v_slot: closure.param_float_slot("v")?,
						max_slots,
						pos_slots: [
							closure.ret_record_float_slot("position", Some("x"))?,
							closure.ret_record_float_slot("position", Some("y"))?,
							closure.ret_record_float_slot("position", Some("z"))?,
						],
						col_slots: [
							closure.ret_record_float_slot("color", Some("r"))?,
							closure.ret_record_float_slot("color", Some("g"))?,
							closure.ret_record_float_slot("color", Some("b"))?,
						],
						norm_slots,
						tangent_slots,
						bw_slot: closure.ret_record_float_slot("biome_weight", None),
						alpha_slot: closure.ret_record_float_slot("alpha", None),
						bump_slot: closure.ret_record_float_slot("bump", None),
						roughness_slot: closure.ret_record_float_slot("roughness", None),
						metallic_slot: closure.ret_record_float_slot("metallic", None),
						joint_slot: closure.ret_record_int_slot("joint", None),
						joints_slots,
						weights_slots,
						closure,
					})
				}

				#[inline]
				fn eval(&self, u: f32, v: f32) -> EvalSample {
					let mut buf = [0u64; 64];
					let slots = &mut buf[..self.max_slots];
					slots[self.u_slot] = u.to_bits() as u64;
					slots[self.v_slot] = v.to_bits() as u64;
					self.closure.call_raw(slots);
					let f = |slot: usize| f32::from_bits(slots[slot] as u32);
					let iv = |slot: usize| slots[slot] as i64;
					let skin = if let (Some(js), Some(ws)) = (self.joints_slots, self.weights_slots) {
						Some((
							[iv(js[0]).max(0) as u16, iv(js[1]).max(0) as u16, iv(js[2]).max(0) as u16, iv(js[3]).max(0) as u16],
							[f(ws[0]), f(ws[1]), f(ws[2]), f(ws[3])],
						))
					} else if let Some(j) = self.joint_slot {
						Some(([iv(j).max(0) as u16, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]))
					} else {
						None
					};
					EvalSample {
						pos: vec3([f(self.pos_slots[0]), f(self.pos_slots[1]), f(self.pos_slots[2])]),
						col: rgb3([f(self.col_slots[0]), f(self.col_slots[1]), f(self.col_slots[2])]),
						normal: self.norm_slots.map(|s| vec3([f(s[0]), f(s[1]), f(s[2])])),
						tangent: self.tangent_slots.map(|s| vec3([f(s[0]), f(s[1]), f(s[2])])),
						biome_weight: self.bw_slot.map(f),
						alpha: self.alpha_slot.map(f),
						bump: self.bump_slot.map(f),
						roughness: self.roughness_slot.map(f),
						metallic: self.metallic_slot.map(f),
						skin,
					}
				}
			}

			let jit_eval = if !crate::eval::jit::disabled() {
				let closure = crate::eval::jit::compile_closure_checked(&eval_point).map_err(|reason| {
					TypeError::JitCompileError {
						context: "gridmesh(eval_point)",
						reason,
						span,
					}
				})?;
				GridmeshJit::new(closure)
			} else {
				None
			};

			let eval_uv = |env: &mut Environment<'t>, u: f32, v: f32| -> Result<'t, EvalSample> {
				let p = env.invoke_callable(
					Spanned::new(eval_point.clone(), span),
					&[
						EvaluatedArg {
							name: Some(Spanned::new("u", span)),
							value: Spanned::new(Value::Float(u), span),
							span,
						},
						EvaluatedArg {
							name: Some(Spanned::new("v", span)),
							value: Spanned::new(Value::Float(v), span),
							span,
						},
					],
					span,
				)?;
				let Value::Record(ref p) = p else {
					return Err(TypeError::Mismatch {
						expected: Spanned::new(
							Type {
								kind: TypeKind::Record(vec![
									("position", Spanned::new(vec3::expected_type(), Span::default())),
									("color", Spanned::new(rgb3::expected_type(), Span::default())),
								]),
								alias: Some("vertex"),
							},
							Span::default(),
						),
						actual: Spanned::new(p.type_of(), Span::default()),
					});
				};
				let opt_f32 = |field: &str| -> Result<'t, Option<f32>> {
					p.iter()
						.find(|(k, _)| *k == field)
						.map(|(_, v)| f32::from_value(v, span))
						.transpose()
				};
				let opt_vec3 = |field: &str| -> Result<'t, Option<vec3>> {
					p.iter()
						.find(|(k, _)| *k == field)
						.map(|(_, v)| vec3::from_value(v, span))
						.transpose()
				};
				let opt_skin = || -> Result<'t, Option<([u16; 4], [f32; 4])>> {
					if let (Some((_, jv)), Some((_, wv))) = (
						p.iter().find(|(k, _)| *k == "joints"),
						p.iter().find(|(k, _)| *k == "weights"),
					) {
						let (Value::Record(jf), Value::Record(wf)) = (jv, wv) else {
							return Err(TypeError::Mismatch {
								expected: nospan(Type::anonymous(TypeKind::Integer)),
								actual: Spanned::new(jv.type_of(), span),
							});
						};
						let js = [
							extract::<i64>(jf, "j0", span)?.max(0) as u16,
							extract::<i64>(jf, "j1", span)?.max(0) as u16,
							extract::<i64>(jf, "j2", span)?.max(0) as u16,
							extract::<i64>(jf, "j3", span)?.max(0) as u16,
						];
						let ws = [
							extract::<f32>(wf, "w0", span)?,
							extract::<f32>(wf, "w1", span)?,
							extract::<f32>(wf, "w2", span)?,
							extract::<f32>(wf, "w3", span)?,
						];
						Ok(Some((js, ws)))
					} else if let Some((_, jv)) = p.iter().find(|(k, _)| *k == "joint") {
						let j = i64::from_value(jv, span)?.max(0) as u16;
						Ok(Some(([j, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])))
					} else {
						Ok(None)
					}
				};
				Ok(EvalSample {
					pos: extract::<vec3>(p, "position", span)?,
					col: extract::<rgb3>(p, "color", span)?,
					normal: opt_vec3("normal")?,
					tangent: opt_vec3("tangent")?,
					biome_weight: opt_f32("biome_weight")?,
					alpha: opt_f32("alpha")?,
					bump: opt_f32("bump")?,
					roughness: opt_f32("roughness")?,
					metallic: opt_f32("metallic")?,
					skin: opt_skin()?,
				})
			};

			let grid_samples: Option<Vec<EvalSample>> = jit_eval.as_ref().map(|jit| {
				use rayon::prelude::*;
				let stride = res_v + 1;
				let total = (res_u + 1) * stride;
				(0..total)
					.into_par_iter()
					.map(|idx| {
						let i = idx / stride;
						let j = idx % stride;
						jit.eval(i as f32 / res_u as f32, j as f32 / res_v as f32)
					})
					.collect()
			});

			for i in 0..=res_u {
				let u = i as f32 / res_u as f32;
				let mut row_anchor: Option<(u32, [f32; 3])> = None;

				for j in 0..=res_v {
					let v = j as f32 / res_v as f32;
					let sample = match &grid_samples {
						Some(samples) => &samples[i * (res_v + 1) + j],
						None => &eval_uv(env, u, v)?,
					};
					let vec3(position) = sample.pos;
					grid_positions[i * (res_v + 1) + j] = position;
					let rgb3(color) = sample.col;
					let bw = sample.biome_weight;

					// Detect collapsed edges (e.g. apex tip at u=1.0 or base at u=0.0)
					let mut deduplicated_id = None;
					if let Some((anchor_id, anchor_pt)) = row_anchor {
						let dx = position[0] - anchor_pt[0];
						let dy = position[1] - anchor_pt[1];
						let dz = position[2] - anchor_pt[2];
						if (dx * dx + dy * dy + dz * dz) < eps_sq {
							deduplicated_id = Some(anchor_id);
						}
					}

					let v_id = match deduplicated_id {
						Some(id) => id,
						None => {
							let new_id = positions.len() as u32;
							positions.push(position);
							vertex_grid_coords.push((i, j));
							explicit_tangents.push(sample.tangent.as_ref().map(|vec3(t)| *t));
							if let Some(vec3(n)) = sample.normal {
								if !has_normal {
									has_normal = true;
									normals.resize(positions.len() - 1, [0.0, 1.0, 0.0]);
								}
								let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
								normals.push(if len > 1e-8 {
									[n[0] / len, n[1] / len, n[2] / len]
								} else {
									[0.0, 1.0, 0.0]
								});
							} else if has_normal {
								normals.push([0.0, 1.0, 0.0]);
							}
							if let Some((js, ws)) = sample.skin {
								if !has_skin {
									has_skin = true;
									vert_joints.resize(positions.len() - 1, [0, 0, 0, 0]);
									vert_weights.resize(positions.len() - 1, [1.0, 0.0, 0.0, 0.0]);
								}
								vert_joints.push(js);
								vert_weights.push(ws);
							} else if has_skin {
								vert_joints.push([0, 0, 0, 0]);
								vert_weights.push([1.0, 0.0, 0.0, 0.0]);
							}
							uvs.push([u, v]);
							if tex_res == 0 {
								colors.push(color);
								if let Some(w) = bw {
									if !has_biome_weight {
										has_biome_weight = true;
										biome_weights.resize(positions.len() - 1, 0.0);
									}
									biome_weights.push(w.clamp(0.0, 1.0));
								} else if has_biome_weight {
									biome_weights.push(0.0);
								}
							}
							if row_anchor.is_none() {
								row_anchor = Some((new_id, position));
							}
							new_id
						},
					};

					grid_idx[i][j] = v_id;
				}
			}

			// 2. Triangulate cells using shortest-diagonal Delaunay split and fan collapse
			let mut indices: Vec<[u32; 3]> = Vec::new();

			for i in 0..res_u {
				for j in 0..res_v {
					let v00 = grid_idx[i][j];
					let v10 = grid_idx[i + 1][j];
					let v11 = grid_idx[i + 1][j + 1];
					let v01 = grid_idx[i][j + 1];

					// Case A: Tip collapsed (top edge is a single point)
					if v10 == v11 {
						if v00 != v10 && v01 != v10 && v00 != v01 {
							indices.push([v00, v10, v01]);
						}
						continue;
					}

					// Case B: Base collapsed (bottom edge is a single point)
					if v00 == v01 {
						if v00 != v10 && v00 != v11 && v10 != v11 {
							indices.push([v00, v10, v11]);
						}
						continue;
					}

					// Case C: Standard quad cell -> choose diagonal minimizing 3D chord length
					let p00 = positions[v00 as usize];
					let p10 = positions[v10 as usize];
					let p11 = positions[v11 as usize];
					let p01 = positions[v01 as usize];

					let dist_diag1_sq = {
						let dx = p00[0] - p11[0];
						let dy = p00[1] - p11[1];
						let dz = p00[2] - p11[2];
						dx * dx + dy * dy + dz * dz
					};

					let dist_diag2_sq = {
						let dx = p10[0] - p01[0];
						let dy = p10[1] - p01[1];
						let dz = p10[2] - p01[2];
						dx * dx + dy * dy + dz * dz
					};

					if dist_diag1_sq <= dist_diag2_sq {
						// Split (v00 -> v11): creates triangles (v00, v10, v11) and (v00, v11, v01)
						indices.push([v00, v10, v11]);
						indices.push([v00, v11, v01]);
					} else {
						// Split (v10 -> v01): creates triangles (v00, v10, v01) and (v10, v11, v01)
						indices.push([v00, v10, v01]);
						indices.push([v10, v11, v01]);
					}
				}
			}

			// 3. Compute per-vertex tangents from explicit `tangent` or parametric `dP/du`, orthogonalized against normal
			let tangent_normals = if has_normal && normals.len() == positions.len() {
				normals.clone()
			} else {
				Surface::compute_smooth_normals(&positions, &indices)
			};
			let grid_pos = |gi: usize, gj: usize| -> [f32; 3] { grid_positions[gi * (res_v + 1) + gj] };
			let sub_vec = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
			let dot_vec = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
			let cross_vec = |a: [f32; 3], b: [f32; 3]| {
				[
					a[1] * b[2] - a[2] * b[1],
					a[2] * b[0] - a[0] * b[2],
					a[0] * b[1] - a[1] * b[0],
				]
			};
			let mut tangents: Vec<[f32; 4]> = Vec::with_capacity(positions.len());
			for vertex_index in 0..positions.len() {
				let (gi, gj) = vertex_grid_coords[vertex_index];
				let dp_du = if res_u == 0 {
					[1.0, 0.0, 0.0]
				} else if gi > 0 && gi < res_u {
					sub_vec(grid_pos(gi + 1, gj), grid_pos(gi - 1, gj))
				} else if gi == 0 {
					sub_vec(grid_pos(1, gj), grid_pos(0, gj))
				} else {
					sub_vec(grid_pos(res_u, gj), grid_pos(res_u - 1, gj))
				};
				let dp_dv = if res_v == 0 {
					[0.0, 0.0, 1.0]
				} else if gj > 0 && gj < res_v {
					sub_vec(grid_pos(gi, gj + 1), grid_pos(gi, gj - 1))
				} else if gj == 0 {
					sub_vec(grid_pos(gi, 1), grid_pos(gi, 0))
				} else {
					sub_vec(grid_pos(gi, res_v), grid_pos(gi, res_v - 1))
				};
				let unit_normal = tangent_normals[vertex_index];
				let raw_tangent = explicit_tangents[vertex_index].unwrap_or(dp_du);
				let proj = dot_vec(unit_normal, raw_tangent);
				let ortho = [
					raw_tangent[0] - unit_normal[0] * proj,
					raw_tangent[1] - unit_normal[1] * proj,
					raw_tangent[2] - unit_normal[2] * proj,
				];
				let ortho_len = dot_vec(ortho, ortho).sqrt();
				let unit_tangent = if ortho_len > 1e-8 {
					[ortho[0] / ortho_len, ortho[1] / ortho_len, ortho[2] / ortho_len]
				} else {
					let fallback_up = if unit_normal[1].abs() < 0.9 {
						[0.0, 1.0, 0.0]
					} else {
						[1.0, 0.0, 0.0]
					};
					let fallback = cross_vec(fallback_up, unit_normal);
					let fallback_len = dot_vec(fallback, fallback).sqrt().max(1e-8);
					[
						fallback[0] / fallback_len,
						fallback[1] / fallback_len,
						fallback[2] / fallback_len,
					]
				};
				let bitangent_geo = cross_vec(unit_normal, unit_tangent);
				let handedness = if dot_vec(bitangent_geo, dp_dv) < 0.0 {
					-1.0
				} else {
					1.0
				};
				tangents.push([unit_tangent[0], unit_tangent[1], unit_tangent[2], handedness]);
			}

			//println!("GridMesh generated: {} vertices, {} triangles", positions.len(), indices.len());
			if tex_res > 0 {
				let w = tex_res as u32;
				let h = tex_res as u32;
				let texel_count = tex_res * tex_res;
				let mut rgb = Vec::with_capacity(texel_count * 3);
				let mut alpha_buf = Vec::new();
				let mut has_alpha = false;
				let mut bump_buf = Vec::new();
				let mut has_bump = false;
				let mut mr_buf = Vec::new();
				let mut has_mr = false;
				let mut mask = Vec::new();
				let mut has_mask = false;
				let linear_to_srgb_u8 = |c: f32| -> u8 {
					let c = c.clamp(0.0, 1.0);
					let s = if c <= 0.0031308 {
						12.92 * c
					} else {
						1.055 * c.powf(1.0 / 2.4) - 0.055
					};
					(s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
				};
				let norm_u8 = |x: f32| -> u8 { (x.clamp(0.0, 1.0) * 255.0 + 0.5).clamp(0.0, 255.0) as u8 };

				let tex_samples: Option<Vec<EvalSample>> = jit_eval.as_ref().map(|jit| {
					use rayon::prelude::*;
					(0..texel_count)
						.into_par_iter()
						.map(|idx| {
							let py = idx / tex_res;
							let px = idx % tex_res;
							let u = (px as f32 + 0.5) / tex_res as f32;
							let v = (py as f32 + 0.5) / tex_res as f32;
							jit.eval(u, v)
						})
						.collect()
				});

				// Row 0 = top of image (v = 0 in glTF UV space)
				for py in 0..tex_res {
					let v = (py as f32 + 0.5) / tex_res as f32;
					for px in 0..tex_res {
						let u = (px as f32 + 0.5) / tex_res as f32;
						let idx = py * tex_res + px;
						let sample = match &tex_samples {
							Some(samples) => &samples[idx],
							None => &eval_uv(env, u, v)?,
						};
						let rgb3(color) = sample.col;
						rgb.push(linear_to_srgb_u8(color[0]));
						rgb.push(linear_to_srgb_u8(color[1]));
						rgb.push(linear_to_srgb_u8(color[2]));
						if let Some(a) = sample.alpha {
							if !has_alpha {
								has_alpha = true;
								alpha_buf.resize(idx, 255);
							}
							alpha_buf.push(norm_u8(a));
						} else if has_alpha {
							alpha_buf.push(255);
						}

						if let Some(b) = sample.bump {
							if !has_bump {
								has_bump = true;
								bump_buf.resize(idx, 0.0);
							}
							bump_buf.push(b);
						} else if has_bump {
							bump_buf.push(0.0);
						}

						if sample.roughness.is_some() || sample.metallic.is_some() {
							if !has_mr {
								has_mr = true;
								mr_buf.resize(idx * 3, 0);
								for k in 0..idx {
									mr_buf[k * 3 + 1] = 153; // default roughness 0.6
								}
							}
							mr_buf.push(0);
							mr_buf.push(norm_u8(sample.roughness.unwrap_or(0.6)));
							mr_buf.push(norm_u8(sample.metallic.unwrap_or(0.0)));
						} else if has_mr {
							mr_buf.push(0);
							mr_buf.push(153);
							mr_buf.push(0);
						}

						if let Some(bw_val) = sample.biome_weight {
							if !has_mask {
								has_mask = true;
								mask.resize(idx, 0);
							}
							mask.push(norm_u8(bw_val));
						} else if has_mask {
							mask.push(0);
						}
					}
				}

				let normal_rgb = if has_bump && tex_res >= 2 {
					let mut n_rgb = Vec::with_capacity(texel_count * 3);
					let scale = tex_res as f32 * 0.5;
					for py in 0..tex_res {
						let y0 = py.saturating_sub(1);
						let y1 = (py + 1).min(tex_res - 1);
						let dy_span = if py == 0 || py == tex_res - 1 { 1.0 } else { 2.0 };
						for px in 0..tex_res {
							let x0 = px.saturating_sub(1);
							let x1 = (px + 1).min(tex_res - 1);
							let dx_span = if px == 0 || px == tex_res - 1 { 1.0 } else { 2.0 };
							let dh_du = (bump_buf[py * tex_res + x1] - bump_buf[py * tex_res + x0]) * (scale * 2.0 / dx_span);
							let dh_dv = (bump_buf[y1 * tex_res + px] - bump_buf[y0 * tex_res + px]) * (scale * 2.0 / dy_span);
							let nx = -dh_du;
							let ny = -dh_dv;
							let nz = 1.0f32;
							let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt();
							n_rgb.push(norm_u8(nx * inv_len * 0.5 + 0.5));
							n_rgb.push(norm_u8(ny * inv_len * 0.5 + 0.5));
							n_rgb.push(norm_u8(nz * inv_len * 0.5 + 0.5));
						}
					}
					Some(n_rgb)
				} else {
					None
				};

				let tex = Rc::new(TextureData {
					width: w,
					height: h,
					rgb: Some(rgb),
					alpha: if has_alpha { Some(alpha_buf) } else { None },
					normal_rgb,
					metallic_roughness_rgb: if has_mr { Some(mr_buf) } else { None },
					biome_mask: if has_mask { Some(mask) } else { None },
					occlusion: None,
				});
				let mut surf = Surface::from_textured_mesh(positions, uvs, indices, tex);
				if has_normal {
					surf.submeshes[0].normals = normals;
				}
				surf.submeshes[0].tangents = tangents;
				if has_skin {
					surf.submeshes[0].joints = vert_joints;
					surf.submeshes[0].weights = vert_weights;
				}
				Ok(Value::Surface(Rc::new(surf)))
			} else {
				let mut surf = Surface::from_mesh_with_biome(
					positions,
					colors,
					biome_weights,
					indices,
				);
				surf.submeshes[0].uvs = uvs;
				if has_normal {
					surf.submeshes[0].normals = normals;
				}
				surf.submeshes[0].tangents = tangents;
				if has_skin {
					surf.submeshes[0].joints = vert_joints;
					surf.submeshes[0].weights = vert_weights;
				}
				Ok(Value::Surface(Rc::new(surf)))
			}
		},
	);
}

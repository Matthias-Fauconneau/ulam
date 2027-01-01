use super::*;

#[allow(unused_doc_comments)] // `///` lines above `register(...)` are extracted by `docs.rs` for `ulam --builtins`.
pub(super) fn register_primitives<'t>(env: &mut Environment<'t>) {
	register(
		env,
		"sdf_mesh",
		vec![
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
				name: nospan("res"),
				ty: nospan(SdfResArg::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(64))),
			},
			Parameter {
				name: nospan("eval_sdf"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(vec3::expected_type())],
						return_type: Box::new(nospan(f32::expected_type())),
					},
					alias: None,
				}),
				default: None,
			},
			Parameter {
				name: nospan("shade"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(vec3::expected_type()), nospan(vec3::expected_type())],
						return_type: Box::new(nospan(rgb3::expected_type())),
					},
					alias: None,
				}),
				default: None,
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
				name: nospan("refine"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Type::anonymous(TypeKind::Record(vec![
						("min", nospan(vec3::expected_type())),
						("max", nospan(vec3::expected_type())),
						("scale", nospan(usize::expected_type())),
					])),
				))))),
				default: Some(nospan(crate::ast::Expr::List(vec![]))),
			},
			Parameter {
				name: nospan("ao_steps"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("ao_radius"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.08))),
			},
			Parameter {
				name: nospan("ao_strength"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(1.0))),
			},
			Parameter {
				name: nospan("unwrap"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String(String::new()))),
			},
			Parameter {
				name: nospan("mode"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String("dc".to_string()))),
			},
		],
		Rc::<Surface>::expected_type(),
		|env, args: &mut Args| {
			let vec3(min) = args.get::<vec3>("min")?;
			let vec3(max) = args.get::<vec3>("max")?;
			let res_arg = args.get_or("res", SdfResArg::Isotropic(64))?;
			let eval_sdf = args.get::<Value>("eval_sdf")?;
			let shade = args.get::<Value>("shade")?;
			let res_x = args.named::<usize>("res_x")?;
			let res_y = args.named::<usize>("res_y")?;
			let res_z = args.named::<usize>("res_z")?;
			let refine_vals = args.get_or("refine", Vec::<Value>::new())?;
			let ao_steps = args.get_or("ao_steps", 0usize)?;
			let ao_radius = args.get_or("ao_radius", 0.08f32)?;
			let mode_str = args.get_or("mode", "dc".to_string())?;
			let ao_strength = args.get_or("ao_strength", 1.0f32)?;
			let unwrap_mode = args.get_or("unwrap", String::new())?;
			let span = args.call_span;

			let extract_mode = match mode_str.as_str() {
				"dc" | "dual_contouring" => crate::sdf::SdfExtractMode::DualContouring,
				"surface_nets" | "sn" => crate::sdf::SdfExtractMode::SurfaceNets,
				_ => {
					return Err(TypeError::Mismatch {
						expected: Spanned::new(
							Type {
								kind: TypeKind::String,
								alias: Some("sdf_mesh mode (\"dc\" | \"surface_nets\")"),
							},
							span,
						),
						actual: Spanned::new(Type::anonymous(TypeKind::String), span),
					});
				}
			};

			#[derive(Clone, Copy, PartialEq, Eq)]
			enum UnwrapMode {
				None,
				Box,
				UvUnwrap,
			}
			let unwrap_mode_parsed = match unwrap_mode.as_str() {
				"" => UnwrapMode::None,
				"box" => UnwrapMode::Box,
				"uvunwrap" => UnwrapMode::UvUnwrap,
				_ => {
					return Err(TypeError::Mismatch {
						expected: Spanned::new(
							Type {
								kind: TypeKind::String,
								alias: Some("unwrap mode (\"\" | \"box\" | \"uvunwrap\")"),
							},
							span,
						),
						actual: Spanned::new(Type::anonymous(TypeKind::String), span),
					});
				},
			};

			let mut refine_boxes = Vec::with_capacity(refine_vals.len());
			let refine_record_ty = Type::anonymous(TypeKind::Record(vec![
				("min", nospan(vec3::expected_type())),
				("max", nospan(vec3::expected_type())),
				("scale", nospan(usize::expected_type())),
			]));
			for rv in &refine_vals {
				match rv {
					Value::Record(fields) => {
						let available: Vec<&'t str> = fields.iter().map(|(k, _)| *k).collect();
						let min_v = fields.iter().find(|(k, _)| *k == "min").map(|(_, v)| v).ok_or_else(|| {
							TypeError::MissingField {
								field_name: "min",
								available: available.clone(),
								similar: None,
								base_span: span,
								field_span: span,
							}
						})?;
						let max_v = fields.iter().find(|(k, _)| *k == "max").map(|(_, v)| v).ok_or_else(|| {
							TypeError::MissingField {
								field_name: "max",
								available: available.clone(),
								similar: None,
								base_span: span,
								field_span: span,
							}
						})?;
						let scale_v = fields.iter().find(|(k, _)| *k == "scale").map(|(_, v)| v);
						let vec3(r_min) = vec3::from_value(min_v, span)?;
						let vec3(r_max) = vec3::from_value(max_v, span)?;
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
					other => {
						return Err(TypeError::Mismatch {
							expected: nospan(refine_record_ty.clone()),
							actual: Spanned::new(other.type_of(), span),
						});
					}
				}
			}

			let mut res_counts = match res_arg {
				SdfResArg::Isotropic(r) => crate::sdf::isotropic_grid_resolution(min, max, r),
				SdfResArg::Anisotropic(counts) => counts,
			};
			if let Some(rx) = res_x {
				res_counts[0] = rx;
			}
			if let Some(ry) = res_y {
				res_counts[1] = ry;
			}
			if let Some(rz) = res_z {
				res_counts[2] = rz;
			}

			let region_grid = crate::eval::interval::compile_sdf_regions(&eval_sdf, min, max, res_counts);
			let compiled_sdf = if region_grid.is_none() && !crate::eval::jit::disabled() {
				crate::eval::jit::check_closure_undefined_vars(&eval_sdf)?;
				Some(crate::eval::jit::compile_closure_checked(&eval_sdf).map_err(|reason| {
					TypeError::JitCompileError {
						context: "sdf_mesh(eval_sdf)",
						reason,
						span,
					}
				})?)
			} else {
				None
			};
			let jit_sdf = match region_grid.as_ref() {
				Some(reg) => crate::sdf::SdfJit::with_regions(reg),
				None => compiled_sdf.as_ref().and_then(crate::sdf::SdfJit::new),
			};
			let mut eval_error: Option<TypeError<'t>> = None;

			let mesh = crate::sdf::extract_sdf_mesh_refined(
				min,
				max,
				res_counts,
				&refine_boxes,
				extract_mode,
				jit_sdf.as_ref(),
				|p| {
				if eval_error.is_some() {
					return 1.0;
				}
				let pos_val = Value::Record(Rc::new(vec![
					("x", Value::Float(p[0])),
					("y", Value::Float(p[1])),
					("z", Value::Float(p[2])),
				]));
				match env.invoke_callable(
					Spanned::new(eval_sdf.clone(), span),
					&[EvaluatedArg {
						name: None,
						value: Spanned::new(pos_val, span),
						span,
					}],
					span,
				) {
					Ok(val) => match f32::from_value(&val, span) {
						Ok(d) => d,
						Err(err) => {
							eval_error = Some(err);
							1.0
						}
					},
					Err(err) => {
						eval_error = Some(err);
						1.0
					}
				}
			});
			if let Some(err) = eval_error {
				return Err(err);
			}

			let mut positions = mesh.positions;
			let mut normals: Vec<[f32; 3]> = Vec::new();
			let mut has_custom_normals = false;
			let mut tangents: Vec<[f32; 4]> = Vec::new();
			let mut has_custom_tangents = false;
			let mut vert_joints: Vec<[u16; 4]> = Vec::new();
			let mut vert_weights: Vec<[f32; 4]> = Vec::new();
			let mut has_skin = false;
			let mut colors = Vec::with_capacity(positions.len());
			let mut roughnesses: Vec<f32> = Vec::with_capacity(positions.len());
			let mut metallics: Vec<f32> = Vec::with_capacity(positions.len());
			let mut has_pbr_attrs = false;
			let mut part_names: Vec<String> = Vec::new();
			let mut has_parts = false;

			for (i, (&pos, &norm)) in positions.clone().iter().zip(mesh.normals.iter()).enumerate() {
				let pos_val = Value::Record(Rc::new(vec![
					("x", Value::Float(pos[0])),
					("y", Value::Float(pos[1])),
					("z", Value::Float(pos[2])),
				]));
				let norm_val = Value::Record(Rc::new(vec![
					("x", Value::Float(norm[0])),
					("y", Value::Float(norm[1])),
					("z", Value::Float(norm[2])),
				]));
				let shaded = env.invoke_callable(
					Spanned::new(shade.clone(), span),
					&[
						EvaluatedArg {
							name: None,
							value: Spanned::new(pos_val, span),
							span,
						},
						EvaluatedArg {
							name: None,
							value: Spanned::new(norm_val, span),
							span,
						},
					],
					span,
				)?;
				let mut v_rough = 0.6f32;
				let mut v_metal = 0.0f32;
				let mut v_part: Option<String> = None;
				let col = match shaded {
					Value::Record(ref fields) => {
						if let Some((_, pos_override)) = fields.iter().find(|(k, _)| *k == "position") {
							let vec3(new_p) = vec3::from_value(pos_override, span)?;
							positions[i] = new_p;
						}
						if let Some((_, norm_override)) = fields.iter().find(|(k, _)| *k == "normal") {
							let vec3(new_n) = vec3::from_value(norm_override, span)?;
							if !has_custom_normals {
								has_custom_normals = true;
								normals.extend_from_slice(&mesh.normals[..i]);
							}
							let len = (new_n[0] * new_n[0] + new_n[1] * new_n[1] + new_n[2] * new_n[2]).sqrt();
							normals.push(if len > 1e-8 {
								[new_n[0] / len, new_n[1] / len, new_n[2] / len]
							} else {
								norm
							});
						} else if has_custom_normals {
							normals.push(norm);
						}
						let effective_normal = if has_custom_normals {
							normals[i]
						} else {
							norm
						};
						if let Some((_, tangent_override)) = fields.iter().find(|(k, _)| *k == "tangent") {
							let vec3(raw_tangent) = vec3::from_value(tangent_override, span)?;
							if !has_custom_tangents {
								has_custom_tangents = true;
								for prev_index in 0..i {
									let prev_normal = if has_custom_normals {
										normals[prev_index]
									} else {
										mesh.normals[prev_index]
									};
									tangents.push(orthogonal_tangent_vec4([1.0, 0.0, 0.0], prev_normal));
								}
							}
							tangents.push(orthogonal_tangent_vec4(raw_tangent, effective_normal));
						} else if has_custom_tangents {
							tangents.push(orthogonal_tangent_vec4([1.0, 0.0, 0.0], effective_normal));
						}
						if let (Some((_, jv)), Some((_, wv))) = (
							fields.iter().find(|(k, _)| *k == "joints"),
							fields.iter().find(|(k, _)| *k == "weights"),
						) {
							let (Value::Record(jf), Value::Record(wf)) = (jv, wv) else {
								return Err(TypeError::Mismatch {
									expected: nospan(Type::anonymous(TypeKind::Integer)),
									actual: Spanned::new(jv.type_of(), span),
								});
							};
							if !has_skin {
								has_skin = true;
								vert_joints.resize(i, [0, 0, 0, 0]);
								vert_weights.resize(i, [1.0, 0.0, 0.0, 0.0]);
							}
							vert_joints.push([
								extract::<i64>(jf, "j0", span)?.max(0) as u16,
								extract::<i64>(jf, "j1", span)?.max(0) as u16,
								extract::<i64>(jf, "j2", span)?.max(0) as u16,
								extract::<i64>(jf, "j3", span)?.max(0) as u16,
							]);
							vert_weights.push([
								extract::<f32>(wf, "w0", span)?,
								extract::<f32>(wf, "w1", span)?,
								extract::<f32>(wf, "w2", span)?,
								extract::<f32>(wf, "w3", span)?,
							]);
						} else if let Some((_, jv)) = fields.iter().find(|(k, _)| *k == "joint") {
							let j = i64::from_value(jv, span)?.max(0) as u16;
							if !has_skin {
								has_skin = true;
								vert_joints.resize(i, [0, 0, 0, 0]);
								vert_weights.resize(i, [1.0, 0.0, 0.0, 0.0]);
							}
							vert_joints.push([j, 0, 0, 0]);
							vert_weights.push([1.0, 0.0, 0.0, 0.0]);
						} else if has_skin {
							vert_joints.push([0, 0, 0, 0]);
							vert_weights.push([1.0, 0.0, 0.0, 0.0]);
						}
						if let Some((_, r_val)) = fields.iter().find(|(k, _)| *k == "roughness") {
							v_rough = f32::from_value(r_val, span)?.clamp(0.0, 1.0);
							has_pbr_attrs = true;
						}
						if let Some((_, m_val)) = fields.iter().find(|(k, _)| *k == "metallic") {
							v_metal = f32::from_value(m_val, span)?.clamp(0.0, 1.0);
							has_pbr_attrs = true;
						}
						if let Some((_, part_val)) = fields.iter().find(|(k, _)| *k == "part") {
							let p_name = String::from_value(part_val, span)?;
							if !p_name.is_empty() {
								if !has_parts {
									has_parts = true;
									part_names.resize(i, String::new());
								}
								v_part = Some(p_name);
							}
						}
						if let Some((_, col_val)) = fields.iter().find(|(k, _)| *k == "color") {
							let rgb3(c) = rgb3::from_value(col_val, span)?;
							c
						} else {
							let rgb3(c) = rgb3::from_value(&shaded, span)?;
							c
						}
					}
					_ => return Err(TypeError::Mismatch {
						expected: nospan(rgb3::expected_type()),
						actual: Spanned::new(shaded.type_of(), span),
					}),
				};
				colors.push(col);
				roughnesses.push(v_rough);
				metallics.push(v_metal);
				if has_parts {
					part_names.push(v_part.unwrap_or_default());
				}
			}

			if ao_steps > 0 && ao_radius > 0.0 && ao_strength > 0.0 && !positions.is_empty() {
				if let Some(ref reg) = region_grid {
					use rayon::prelude::*;
					let ao_factors: Vec<f32> = (0..positions.len())
						.into_par_iter()
						.map(|vi| {
							let n = if has_custom_normals { normals[vi] } else { mesh.normals[vi] };
							sdf_normal_ao(positions[vi], n, ao_steps, ao_radius, ao_strength, |p| reg.eval_at(p))
						})
						.collect();
					for (color, ao) in colors.iter_mut().zip(ao_factors.into_iter()) {
						color[0] *= ao;
						color[1] *= ao;
						color[2] *= ao;
					}
				} else if let Some(ref compiled) = compiled_sdf
					&& compiled.input_slots() == 3
					&& compiled.float_output_slots() == Some(1)
					&& let (Some(sx), Some(sy), Some(sz)) = (
						compiled.record_float_field_slot(0, "x"),
						compiled.record_float_field_slot(0, "y"),
						compiled.record_float_field_slot(0, "z"),
					)
				{
					use rayon::prelude::*;
					let ao_factors: Vec<f32> = (0..positions.len())
						.into_par_iter()
						.map(|vi| {
							let n = if has_custom_normals { normals[vi] } else { mesh.normals[vi] };
							sdf_normal_ao(positions[vi], n, ao_steps, ao_radius, ao_strength, |p| {
								let mut buf = [0u64; 4];
								buf[sx] = p[0].to_bits() as u64;
								buf[sy] = p[1].to_bits() as u64;
								buf[sz] = p[2].to_bits() as u64;
								compiled.call_raw(&mut buf);
								f32::from_bits(buf[0] as u32)
							})
						})
						.collect();
					for (color, ao) in colors.iter_mut().zip(ao_factors.into_iter()) {
						color[0] *= ao;
						color[1] *= ao;
						color[2] *= ao;
					}
				} else {
					let mut ao_eval_error: Option<TypeError<'t>> = None;
					for vi in 0..positions.len() {
						let n = if has_custom_normals { normals[vi] } else { mesh.normals[vi] };
						let ao = sdf_normal_ao(positions[vi], n, ao_steps, ao_radius, ao_strength, |p| {
							if ao_eval_error.is_some() {
								return ao_radius;
							}
							let pos_val = Value::Record(Rc::new(vec![
								("x", Value::Float(p[0])),
								("y", Value::Float(p[1])),
								("z", Value::Float(p[2])),
							]));
							match env.invoke_callable(
								Spanned::new(eval_sdf.clone(), span),
								&[EvaluatedArg {
									name: None,
									value: Spanned::new(pos_val, span),
									span,
								}],
								span,
							) {
								Ok(val) => match f32::from_value(&val, span) {
									Ok(d) => d,
									Err(err) => {
										ao_eval_error = Some(err);
										ao_radius
									},
								},
								Err(err) => {
									ao_eval_error = Some(err);
									ao_radius
								},
							}
						});
						if let Some(err) = ao_eval_error {
							return Err(err);
						}
						colors[vi][0] *= ao;
						colors[vi][1] *= ao;
						colors[vi][2] *= ao;
					}
				}
			}

			let mut indices = mesh.indices;
			let (uvs, texture) = match unwrap_mode_parsed {
				UnwrapMode::Box => {
					let box_uvs = box_uv_unwrap(
						&mut positions,
						&mut normals,
						&mut tangents,
						&mut colors,
						&mut vert_joints,
						&mut vert_weights,
						&mut part_names,
						&mut indices,
					);
					(box_uvs, None)
				},
				UnwrapMode::UvUnwrap => {
					let chart_uvs = uvunwrap_uv_unwrap(
						&mut positions,
						&mut normals,
						&mut tangents,
						&mut colors,
						&mut vert_joints,
						&mut vert_weights,
						&mut part_names,
						&mut indices,
						None,
						&refine_boxes,
						uvunwrap::Packing::Shape,
					)
					.map_err(|_| TypeError::Mismatch {
						expected: Spanned::new(
							Type {
								kind: TypeKind::Surface,
								alias: Some("valid mesh for uvunwrap"),
							},
							span,
						),
						actual: Spanned::new(Type::anonymous(TypeKind::Surface), span),
					})?;
					(chart_uvs, None)
				},
				UnwrapMode::None if has_pbr_attrs => {
					const LUT_SIZE: usize = 32;
					let mut mr_rgb = Vec::with_capacity(LUT_SIZE * LUT_SIZE * 3);
					for iy in 0..LUT_SIZE {
						let m_byte = ((iy as f32 / (LUT_SIZE - 1) as f32) * 255.0).round() as u8;
						for ix in 0..LUT_SIZE {
							let r_byte = ((ix as f32 / (LUT_SIZE - 1) as f32) * 255.0).round() as u8;
							mr_rgb.push(0);
							mr_rgb.push(r_byte);
							mr_rgb.push(m_byte);
						}
					}
					let uvs = roughnesses
						.iter()
						.zip(metallics.iter())
						.map(|(&r, &m)| [
							(0.5 + r * (LUT_SIZE - 1) as f32) / LUT_SIZE as f32,
							(0.5 + m * (LUT_SIZE - 1) as f32) / LUT_SIZE as f32,
						])
						.collect();
					let tex = Rc::new(crate::surface::TextureData {
						width: LUT_SIZE as u32,
						height: LUT_SIZE as u32,
						rgb: None,
						alpha: None,
						normal_rgb: None,
						metallic_roughness_rgb: Some(mr_rgb),
						biome_mask: None,
						occlusion: None,
						emissive_rgb: None,
					});
					(uvs, Some(tex))
				},
				UnwrapMode::None => (Vec::new(), None),
			};

			let sdf_info = Some(crate::surface::SdfGridInfo {
				res: mesh.grid_res,
				min_voxel: mesh.min_voxel,
				max_voxel: mesh.max_voxel,
			});

			let submeshes = if has_parts {
				use std::collections::HashMap;
				let mut group_order: Vec<String> = Vec::new();
				let mut group_map: HashMap<String, usize> = HashMap::new();
				let mut group_tris: Vec<Vec<[u32; 3]>> = Vec::new();

				for tri in &indices {
					let p_name = &part_names[tri[0] as usize];
					let g_idx = if let Some(&idx) = group_map.get(p_name) {
						idx
					} else {
						let idx = group_order.len();
						group_order.push(p_name.clone());
						group_map.insert(p_name.clone(), idx);
						group_tris.push(Vec::new());
						idx
					};
					group_tris[g_idx].push(*tri);
				}

				let mut out = Vec::with_capacity(group_order.len());
				for (g_idx, name) in group_order.into_iter().enumerate() {
					let mut vert_remap: HashMap<u32, u32> = HashMap::new();
					let mut sub_pos = Vec::new();
					let mut sub_norm = Vec::new();
					let mut sub_tang = Vec::new();
					let mut sub_col = Vec::new();
					let mut sub_uv = Vec::new();
					let mut sub_joints = Vec::new();
					let mut sub_weights = Vec::new();
					let mut sub_indices = Vec::with_capacity(group_tris[g_idx].len());

					for tri in &group_tris[g_idx] {
						let mut remapped = [0u32; 3];
						for k in 0..3 {
							let old_v = tri[k];
							remapped[k] = if let Some(&nv) = vert_remap.get(&old_v) {
								nv
							} else {
								let nv = sub_pos.len() as u32;
								vert_remap.insert(old_v, nv);
								let oi = old_v as usize;
								sub_pos.push(positions[oi]);
								if !normals.is_empty() {
									sub_norm.push(normals[oi]);
								}
								if !tangents.is_empty() {
									sub_tang.push(tangents[oi]);
								}
								sub_col.push(colors[oi]);
								if !uvs.is_empty() {
									sub_uv.push(uvs[oi]);
								}
								if !vert_joints.is_empty() {
									sub_joints.push(vert_joints[oi]);
									sub_weights.push(vert_weights[oi]);
								}
								nv
							};
						}
						sub_indices.push(remapped);
					}

					let mut mat = crate::surface::PbrMaterial::default();
					if !name.is_empty() {
						mat.name = Some(name);
					}
					out.push(crate::surface::SubMesh {
						positions: sub_pos,
						normals: sub_norm,
						tangents: sub_tang,
						colors: sub_col,
						uvs: sub_uv,
						biome_weights: Vec::new(),
						joints: sub_joints,
						weights: sub_weights,
						skin_index: None,
						indices: sub_indices,
						material: mat,
						texture: texture.clone(),
						sdf_info,
						instance_transforms: Vec::new(),
						instance_colors: Vec::new(),
						instance_normals: Vec::new(),
						instance_joints: Vec::new(),
						instance_weights: Vec::new(),
						zones: Vec::new(),
					});
				}
				out
			} else {
				vec![crate::surface::SubMesh {
					positions,
					normals,
					tangents,
					colors,
					uvs,
					biome_weights: Vec::new(),
					joints: vert_joints,
					weights: vert_weights,
					skin_index: None,
					indices,
					material: crate::surface::PbrMaterial::default(),
					texture,
					sdf_info,
					instance_transforms: Vec::new(),
					instance_colors: Vec::new(),
					instance_normals: Vec::new(),
					instance_joints: Vec::new(),
					instance_weights: Vec::new(),
					zones: Vec::new(),
				}]
			};

			Ok(Value::Surface(Rc::new(Surface {
				submeshes,
				joints: Vec::new(),
				skins: Vec::new(),
				placements: Vec::new(),
			})))
		},
	);

	/// Evaluates the signed distance from `p` to a tubular `curve` sampled into `segments`
	/// tapered capsule segments, with radius `radius(t)` evaluated along `t` in `[0, 1]`.
	register(
		env,
		"sdf_tube",
		vec![
			Parameter {
				name: nospan("p"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("curve"),
				ty: nospan(Rc::<CubicPath>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("radius"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(f32::expected_type())],
						return_type: Box::new(nospan(f32::expected_type())),
					},
					alias: None,
				}),
				default: None,
			},
			Parameter {
				name: nospan("segments"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(8))),
			},
		],
		f32::expected_type(),
		|env, args: &mut Args| {
			let vec3(p) = args.get::<vec3>("p")?;
			let curve = args.get::<Rc<CubicPath>>("curve")?;
			let radius_fn = args.get::<Value>("radius")?;
			let segments = args.get_or("segments", 8usize)?.clamp(1, 128);
			let span = args.call_span;
			let mut pts = Vec::with_capacity(segments + 1);
			let mut radii = Vec::with_capacity(segments + 1);
			for i in 0..=segments {
				let t = i as f32 / segments as f32;
				pts.push(curve.eval(t).0);
				let r_val = env.invoke_callable(
					Spanned::new(radius_fn.clone(), span),
					&[EvaluatedArg {
						name: None,
						value: Spanned::new(Value::Float(t), span),
						span,
					}],
					span,
				)?;
				radii.push(f32::from_value(&r_val, span)?);
			}
			Ok(Value::Float(sdf_capsule_chain_core(p, &pts, &radii)))
		},
	);

	/// Evaluates `eval(p)` only when the sphere distance `length(p - center) - radius`
	/// is at most `margin`; otherwise returns that conservative lower-bound distance directly.
	/// Useful for skipping heavy SDF subtrees (limbs, paws, facial details) far from `p`.
	register(
		env,
		"sdf_bounded",
		vec![
			Parameter {
				name: nospan("p"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("center"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("radius"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("eval"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(vec3::expected_type())],
						return_type: Box::new(nospan(f32::expected_type())),
					},
					alias: None,
				}),
				default: None,
			},
			Parameter {
				name: nospan("margin"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.08))),
			},
		],
		f32::expected_type(),
		|env, args: &mut Args| {
			let vec3(p) = args.get::<vec3>("p")?;
			let vec3(center) = args.get::<vec3>("center")?;
			let radius = args.get::<f32>("radius")?;
			let eval_fn = args.get::<Value>("eval")?;
			let margin = args.get_or("margin", 0.08f32)?;
			let dx = p[0] - center[0];
			let dy = p[1] - center[1];
			let dz = p[2] - center[2];
			let d_bound = (dx * dx + dy * dy + dz * dz).sqrt() - radius;
			if d_bound > margin {
				return Ok(Value::Float(d_bound));
			}
			let span = args.call_span;
			let p_val = Value::Record(Rc::new(vec![
				("x", Value::Float(p[0])),
				("y", Value::Float(p[1])),
				("z", Value::Float(p[2])),
			]));
			let out = env.invoke_callable(
				Spanned::new(eval_fn, span),
				&[EvaluatedArg {
					name: None,
					value: Spanned::new(p_val, span),
					span,
				}],
				span,
			)?;
			Ok(Value::Float(f32::from_value(&out, span)?))
		},
	);

	/// Evaluates `eval(p)` only when the signed distance from `p` to the axis-aligned box
	/// `[min_corner, max_corner]` is at most `margin`; otherwise returns that conservative
	/// lower-bound distance directly.
	register(
		env,
		"sdf_bounded_box",
		vec![
			Parameter {
				name: nospan("p"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("min_corner"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("max_corner"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("eval"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(vec3::expected_type())],
						return_type: Box::new(nospan(f32::expected_type())),
					},
					alias: None,
				}),
				default: None,
			},
			Parameter {
				name: nospan("margin"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.08))),
			},
		],
		f32::expected_type(),
		|env, args: &mut Args| {
			let vec3(p) = args.get::<vec3>("p")?;
			let vec3(min_c) = args.get::<vec3>("min_corner")?;
			let vec3(max_c) = args.get::<vec3>("max_corner")?;
			let eval_fn = args.get::<Value>("eval")?;
			let margin = args.get_or("margin", 0.08f32)?;
			let d_bound = aabb_signed_distance(p, min_c, max_c);
			if d_bound > margin {
				return Ok(Value::Float(d_bound));
			}
			let span = args.call_span;
			let p_val = Value::Record(Rc::new(vec![
				("x", Value::Float(p[0])),
				("y", Value::Float(p[1])),
				("z", Value::Float(p[2])),
			]));
			let out = env.invoke_callable(
				Spanned::new(eval_fn, span),
				&[EvaluatedArg {
					name: None,
					value: Spanned::new(p_val, span),
					span,
				}],
				span,
			)?;
			Ok(Value::Float(f32::from_value(&out, span)?))
		},
	);

	/// Evaluates `eval_sdf` on a `res × res` 2D cross-section plane (`"yz"` at `x = offset`,
	/// `"xz"` at `y = offset`, or `"xy"` at `z = offset`), saves a color-coded PNG with iso-distance
	/// contours and a crisp zero-isosurface highlight, and returns the written file path.
	register(
		env,
		"sdf_slice",
		vec![
			Parameter {
				name: nospan("eval_sdf"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(vec3::expected_type())],
						return_type: Box::new(nospan(f32::expected_type())),
					},
					alias: None,
				}),
				default: None,
			},
			Parameter {
				name: nospan("plane"),
				ty: nospan(String::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("offset"),
				ty: nospan(f32::expected_type()),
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
				name: nospan("res"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(256))),
			},
			Parameter {
				name: nospan("path"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String("slice.png".to_string()))),
			},
		],
		String::expected_type(),
		|env, args: &mut Args| {
			let eval_sdf = args.get::<Value>("eval_sdf")?;
			let plane = args.get::<String>("plane")?;
			let offset = args.get::<f32>("offset")?;
			let vec3(min) = args.get::<vec3>("min")?;
			let vec3(max) = args.get::<vec3>("max")?;
			let resolution = args.get_or("res", 256usize)?.max(1);
			let path = args.get_or("path", "slice.png".to_string())?;
			let span = args.call_span;

			#[derive(Clone, Copy)]
			enum SlicePlane {
				Yz,
				Xz,
				Xy,
			}
			let slice_plane = match plane.as_str() {
				"yz" => SlicePlane::Yz,
				"xz" => SlicePlane::Xz,
				"xy" => SlicePlane::Xy,
				_ => {
					return Err(TypeError::Mismatch {
						expected: Spanned::new(
							Type {
								kind: TypeKind::String,
								alias: Some("slice plane (\"yz\" | \"xz\" | \"xy\")"),
							},
							span,
						),
						actual: Spanned::new(Type::anonymous(TypeKind::String), span),
					});
				},
			};

			let (horizontal_min, horizontal_max, vertical_min, vertical_max) = match slice_plane {
				SlicePlane::Yz => (min[2], max[2], min[1], max[1]),
				SlicePlane::Xz => (min[0], max[0], min[2], max[2]),
				SlicePlane::Xy => (min[0], max[0], min[1], max[1]),
			};
			let point_for_pixel = |px: usize, py: usize| -> [f32; 3] {
				let denom = (resolution - 1).max(1) as f32;
				let u = px as f32 / denom;
				let v = 1.0 - py as f32 / denom;
				let h = horizontal_min + (horizontal_max - horizontal_min) * u;
				let vert = vertical_min + (vertical_max - vertical_min) * v;
				match slice_plane {
					SlicePlane::Yz => [offset, vert, h],
					SlicePlane::Xz => [h, offset, vert],
					SlicePlane::Xy => [h, vert, offset],
				}
			};

			let compiled_sdf = crate::eval::jit::compile_closure(&eval_sdf);
			let distances: Vec<f32> = if let Some(ref compiled) = compiled_sdf
				&& compiled.input_slots() == 3
				&& compiled.float_output_slots() == Some(1)
				&& let (Some(sx), Some(sy), Some(sz)) = (
					compiled.record_float_field_slot(0, "x"),
					compiled.record_float_field_slot(0, "y"),
					compiled.record_float_field_slot(0, "z"),
				)
			{
				use rayon::prelude::*;
				(0..resolution * resolution)
					.into_par_iter()
					.map(|index| {
						let px = index % resolution;
						let py = index / resolution;
						let p = point_for_pixel(px, py);
						let mut buf = [0u64; 4];
						buf[sx] = p[0].to_bits() as u64;
						buf[sy] = p[1].to_bits() as u64;
						buf[sz] = p[2].to_bits() as u64;
						compiled.call_raw(&mut buf);
						f32::from_bits(buf[0] as u32)
					})
					.collect()
			} else {
				let mut values = Vec::with_capacity(resolution * resolution);
				for py in 0..resolution {
					for px in 0..resolution {
						let p = point_for_pixel(px, py);
						let pos_val = Value::Record(Rc::new(vec![
							("x", Value::Float(p[0])),
							("y", Value::Float(p[1])),
							("z", Value::Float(p[2])),
						]));
						let val = env.invoke_callable(
							Spanned::new(eval_sdf.clone(), span),
							&[EvaluatedArg {
								name: None,
								value: Spanned::new(pos_val, span),
								span,
							}],
							span,
						)?;
						values.push(f32::from_value(&val, span)?);
					}
				}
				values
			};

			let extent = (horizontal_max - horizontal_min)
				.abs()
				.max((vertical_max - vertical_min).abs())
				.max(1e-5);
			let rgb = render_sdf_slice_rgb(&distances, resolution, extent);

			let output_path = std::path::Path::new(&path);
			if let Some(parent) = output_path.parent()
				&& !parent.as_os_str().is_empty()
			{
				let _ = std::fs::create_dir_all(parent);
			}
			let file = std::fs::File::create(output_path).map_err(|_| TypeError::Mismatch {
				expected: Spanned::new(
					Type {
						kind: TypeKind::String,
						alias: Some("writable PNG output path"),
					},
					span,
				),
				actual: Spanned::new(Type::anonymous(TypeKind::String), span),
			})?;
			let encoder = image::codecs::png::PngEncoder::new(file);
			image::ImageEncoder::write_image(
				encoder,
				&rgb,
				resolution as u32,
				resolution as u32,
				image::ExtendedColorType::Rgb8,
			)
			.map_err(|_| TypeError::Mismatch {
				expected: Spanned::new(
					Type {
						kind: TypeKind::String,
						alias: Some("valid PNG image encoding"),
					},
					span,
				),
				actual: Spanned::new(Type::anonymous(TypeKind::String), span),
			})?;

			Ok(Value::String(path))
		},
	);

}

fn render_sdf_slice_rgb(distances: &[f32], resolution: usize, extent: f32) -> Vec<u8> {
	let cell_size = extent / resolution.max(1) as f32;
	let iso_width = cell_size * 1.1;
	let contour_step = (extent / 16.0).max(cell_size * 4.0);
	let contour_width = cell_size * 0.65;
	let depth_scale = extent * 0.35;
	let mut rgb = Vec::with_capacity(resolution * resolution * 3);

	for py in 0..resolution {
		for px in 0..resolution {
			let d = distances[py * resolution + px];
			if !d.is_finite() {
				rgb.extend_from_slice(&[255, 0, 255]);
				continue;
			}

			let mut crosses_zero = false;
			if px > 0 && d * distances[py * resolution + (px - 1)] < 0.0 {
				crosses_zero = true;
			} else if px + 1 < resolution && d * distances[py * resolution + (px + 1)] < 0.0 {
				crosses_zero = true;
			} else if py > 0 && d * distances[(py - 1) * resolution + px] < 0.0 {
				crosses_zero = true;
			} else if py + 1 < resolution && d * distances[(py + 1) * resolution + px] < 0.0 {
				crosses_zero = true;
			}

			if crosses_zero || d.abs() <= iso_width {
				let blend = (d.abs() / iso_width.max(1e-6)).clamp(0.0, 1.0);
				let r = 255.0f32;
				let g = 255.0 - 15.0 * blend;
				let b = 245.0 - 135.0 * blend;
				rgb.push(r.round() as u8);
				rgb.push(g.round() as u8);
				rgb.push(b.round() as u8);
				continue;
			}

			let ring_phase = d.abs() % contour_step;
			let ring_dist = ring_phase.min(contour_step - ring_phase);
			let on_contour = ring_dist <= contour_width;
			let falloff = (d.abs() / depth_scale.max(1e-6)).clamp(0.0, 1.0);

			let (base_r, base_g, base_b) = if d < 0.0 {
				// Interior: dark blue-gray deepening inward
				let shade = 1.0 - 0.55 * falloff;
				let contour_delta = if on_contour { 18.0 } else { 0.0 };
				(
					50.0 * shade + contour_delta,
					70.0 * shade + contour_delta,
					100.0 * shade + contour_delta,
				)
			} else {
				// Exterior: warm light gray with subtle iso-distance contour rings
				let shade = 1.0 - 0.16 * falloff;
				let contour_delta = if on_contour { -24.0 } else { 0.0 };
				(
					228.0 * shade + contour_delta,
					221.0 * shade + contour_delta,
					210.0 * shade + contour_delta,
				)
			};

			rgb.push(base_r.clamp(0.0, 255.0).round() as u8);
			rgb.push(base_g.clamp(0.0, 255.0).round() as u8);
			rgb.push(base_b.clamp(0.0, 255.0).round() as u8);
		}
	}

	rgb
}

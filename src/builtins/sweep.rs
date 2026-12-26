use std::rc::Rc;
use crate::{
	eval::{
		Value, Environment, EvaluatedArg, FromValue, Result,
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
use crate::{
	cubic_path::CubicPath,
	surface::Surface,
};

#[allow(unused_doc_comments)] // `///` lines above `register(...)` are extracted by `docs.rs` for `ulam --builtins`.
pub(super) fn register_sweep<'t>(env: &mut Environment<'t>) {
	/// Sweeps a twist-free parallel-transport (RMF) ribbon mesh along `curve` with flat card UVs
	/// (`u` in `[0, 1]` across width, `v` in `[0, 1]` root-to-tip), optional transverse `camber`
	/// cupping, optional `width_fn(v)` taper, optional `twist(v)` roll in radians, and optional
	/// `root_normal` scalp alignment so cards lie tangential to the growth surface without flipping.
	register(
		env,
		"sweep_ribbon",
		vec![
			Parameter {
				name: nospan("curve"),
				ty: nospan(Rc::<CubicPath>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("res_u"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(2))),
			},
			Parameter {
				name: nospan("res_v"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(10))),
			},
			Parameter {
				name: nospan("width"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.04))),
			},
			Parameter {
				name: nospan("width_fn"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("camber"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("twist"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("root_normal"),
				ty: nospan(vec3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("x", nospan(crate::ast::Expr::Float(0.0))),
					("y", nospan(crate::ast::Expr::Float(0.0))),
					("z", nospan(crate::ast::Expr::Float(0.0))),
				]))),
			},
			Parameter {
				name: nospan("color"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("joint"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Unary {
					op: crate::ast::UnaryOp::Neg,
					operand: Box::new(nospan(crate::ast::Expr::Integer(1))),
				})),
			},
		],
		Rc::<Surface>::expected_type(),
		|env, args: &mut Args| {
			let curve = args.get::<Rc<CubicPath>>("curve")?;
			let res_u = args.get_or::<i64>("res_u", 2)?.max(2) as usize;
			let res_v = args.get_or::<i64>("res_v", 10)?.max(2) as usize;
			let width = args.get_or::<f32>("width", 0.04)?;
			let width_fn = args
				.named::<Value>("width_fn")?
				.filter(|v| !matches!(v, Value::Bool(false)));
			let camber = args.get_or::<f32>("camber", 0.0)?;
			let twist_fn = args
				.named::<Value>("twist")?
				.filter(|v| !matches!(v, Value::Bool(false)));
			let vec3(root_normal) = args.get_or::<vec3>("root_normal", vec3([0.0, 0.0, 0.0]))?;
			let color_fn = args
				.named::<Value>("color")?
				.filter(|v| !matches!(v, Value::Bool(false)));
			let joint_idx = args.get_or::<i64>("joint", -1)?;
			let span = args.call_span;

			let n_len_sq = root_normal[0] * root_normal[0]
				+ root_normal[1] * root_normal[1]
				+ root_normal[2] * root_normal[2];
			let normal_hint = if n_len_sq > 1e-8 { Some(root_normal) } else { None };
			let frames = curve.eval_frames_rmf(res_v, normal_hint);

			let mut positions = Vec::with_capacity(res_u * res_v);
			let mut normals = Vec::with_capacity(res_u * res_v);
			let mut tangents = Vec::with_capacity(res_u * res_v);
			let mut uvs = Vec::with_capacity(res_u * res_v);
			let mut colors = Vec::with_capacity(res_u * res_v);
			let mut indices = Vec::with_capacity((res_u - 1) * (res_v - 1) * 2);

			for (iv, frame) in frames.iter().enumerate() {
				let v = (iv as f32) / ((res_v - 1) as f32);
				let w = if let Some(ref wf) = width_fn {
					let res = env.invoke_callable(
						Spanned::new(wf.clone(), span),
						&[EvaluatedArg {
							name: None,
							value: Spanned::new(Value::Float(v), span),
							span,
						}],
						span,
					)?;
					f32::from_value(&res, span)?
				} else {
					width
				};
				let tw = if let Some(ref tf) = twist_fn {
					let res = env.invoke_callable(
						Spanned::new(tf.clone(), span),
						&[EvaluatedArg {
							name: None,
							value: Spanned::new(Value::Float(v), span),
							span,
						}],
						span,
					)?;
					f32::from_value(&res, span)?
				} else {
					0.0
				};
				let (st, ct) = tw.sin_cos();
				let rx = [
					frame.right[0] * ct + frame.forward[0] * st,
					frame.right[1] * ct + frame.forward[1] * st,
					frame.right[2] * ct + frame.forward[2] * st,
				];
				let fx = [
					-frame.right[0] * st + frame.forward[0] * ct,
					-frame.right[1] * st + frame.forward[1] * ct,
					-frame.right[2] * st + frame.forward[2] * ct,
				];

				for iu in 0..res_u {
					let u = (iu as f32) / ((res_u - 1) as f32);
					let s = u * 2.0 - 1.0;
					let arch = camber * (1.0 - s * s);
					let px = frame.position[0] + rx[0] * (s * 0.5 * w) + fx[0] * arch;
					let py = frame.position[1] + rx[1] * (s * 0.5 * w) + fx[1] * arch;
					let pz = frame.position[2] + rx[2] * (s * 0.5 * w) + fx[2] * arch;
					positions.push([px, py, pz]);

					let slope = if camber.abs() > 1e-6 && w.abs() > 1e-5 {
						4.0 * camber * s / w
					} else {
						0.0
					};
					let nx = fx[0] + rx[0] * slope;
					let ny = fx[1] + rx[1] * slope;
					let nz = fx[2] + rx[2] * slope;
					let nlen = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-8);
					normals.push([nx / nlen, ny / nlen, nz / nlen]);
					// Unit tangent aligned with +U (card width direction) for clean normal-map shading
					let rlen = (rx[0] * rx[0] + rx[1] * rx[1] + rx[2] * rx[2]).sqrt().max(1e-8);
					tangents.push([rx[0] / rlen, rx[1] / rlen, rx[2] / rlen, 1.0]);
					uvs.push([u, v]);

					let col = if let Some(ref cf) = color_fn {
						let res = env.invoke_callable(
							Spanned::new(cf.clone(), span),
							&[
								EvaluatedArg {
									name: None,
									value: Spanned::new(Value::Float(u), span),
									span,
								},
								EvaluatedArg {
									name: None,
									value: Spanned::new(Value::Float(v), span),
									span,
								},
							],
							span,
						)?;
						let rgb3(c) = rgb3::from_value(&res, span)?;
						c
					} else {
						[1.0, 1.0, 1.0]
					};
					colors.push(col);
				}
			}

			for iv in 0..(res_v - 1) {
				for iu in 0..(res_u - 1) {
					let a = (iv * res_u + iu) as u32;
					let b = a + 1;
					let c = ((iv + 1) * res_u + iu) as u32;
					let d = c + 1;
					indices.push([a, b, d]);
					indices.push([a, d, c]);
				}
			}

			let (joints, weights) = if joint_idx >= 0 {
				let j = joint_idx as u16;
				let count = positions.len();
				(vec![[j, 0, 0, 0]; count], vec![[1.0, 0.0, 0.0, 0.0]; count])
			} else {
				(Vec::new(), Vec::new())
			};

			Ok(Value::Surface(Rc::new(Surface {
				submeshes: vec![crate::surface::SubMesh {
					positions,
					normals,
					tangents,
					colors,
					uvs,
					biome_weights: Vec::new(),
					joints,
					weights,
					skin_index: None,
					indices,
					material: crate::surface::PbrMaterial::default(),
					texture: None,
					sdf_info: None,
					instance_transforms: Vec::new(),
					instance_colors: Vec::new(),
					instance_normals: Vec::new(),
					instance_joints: Vec::new(),
					instance_weights: Vec::new(),
					zones: Vec::new(),
				}],
				joints: Vec::new(),
				skins: Vec::new(),
				placements: Vec::new(),
			})))
		},
	);

	/// Sweeps a closed 2D cross-section `profile(u, v)` returning `(x: float, y: float)` along
	/// `curve` using twist-free parallel-transport (RMF) frames. `u` wraps `[0, 1]` around the
	/// closed loop and `v` runs `[0, 1]` from root to tip.
	register(
		env,
		"sweep_profile",
		vec![
			Parameter {
				name: nospan("curve"),
				ty: nospan(Rc::<CubicPath>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("profile"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: None,
			},
			Parameter {
				name: nospan("resolution_u"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(12))),
			},
			Parameter {
				name: nospan("resolution_v"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(12))),
			},
			Parameter {
				name: nospan("twist"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("root_normal"),
				ty: nospan(vec3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("x", nospan(crate::ast::Expr::Float(0.0))),
					("y", nospan(crate::ast::Expr::Float(0.0))),
					("z", nospan(crate::ast::Expr::Float(0.0))),
				]))),
			},
			Parameter {
				name: nospan("color"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("cap_ends"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(true))),
			},
		],
		Rc::<Surface>::expected_type(),
		|env, args: &mut Args| {
			let curve = args.get::<Rc<CubicPath>>("curve")?;
			let profile_fn = args.get::<Value>("profile")?;
			let resolution_u = args.get_or::<i64>("resolution_u", 12)?.max(3) as usize;
			let resolution_v = args.get_or::<i64>("resolution_v", 12)?.max(2) as usize;
			let twist_fn = args
				.named::<Value>("twist")?
				.filter(|v| !matches!(v, Value::Bool(false)));
			let vec3(root_normal) = args.get_or::<vec3>("root_normal", vec3([0.0, 0.0, 0.0]))?;
			let color_fn = args
				.named::<Value>("color")?
				.filter(|v| !matches!(v, Value::Bool(false)));
			let cap_ends = args.get_or::<bool>("cap_ends", true)?;
			let span = args.call_span;

			let n_len_sq = root_normal[0] * root_normal[0]
				+ root_normal[1] * root_normal[1]
				+ root_normal[2] * root_normal[2];
			let normal_hint = if n_len_sq > 1e-8 { Some(root_normal) } else { None };
			let frames = curve.eval_frames_rmf(resolution_v, normal_hint);

			let cols = resolution_u + 1;
			let mut positions = Vec::with_capacity(cols * resolution_v + if cap_ends { 2 + cols * 2 } else { 0 });
			let mut normals = Vec::with_capacity(positions.capacity());
			let mut tangents = Vec::with_capacity(positions.capacity());
			let mut uvs = Vec::with_capacity(positions.capacity());
			let mut colors = Vec::with_capacity(positions.capacity());
			let mut indices = Vec::with_capacity(resolution_u * (resolution_v - 1) * 2 + if cap_ends { resolution_u * 2 } else { 0 });

			fn extract_xy<'t>(val: &Value<'t>, span: Span) -> Result<'t, (f32, f32)> {
				let expected_xy = || {
					nospan(Type::anonymous(TypeKind::Record(vec![
						("x", nospan(f32::expected_type())),
						("y", nospan(f32::expected_type())),
					])))
				};
				let fields = match val {
					Value::Record(fields) => fields,
					other => {
						return Err(TypeError::Mismatch {
							expected: expected_xy(),
							actual: Spanned::new(other.type_of(), span),
						});
					},
				};
				let get = |name: &'static str| -> Result<'t, f32> {
					let fv = fields.iter().find(|(k, _)| *k == name).map(|(_, v)| v).ok_or_else(|| {
						TypeError::Mismatch {
							expected: expected_xy(),
							actual: Spanned::new(val.type_of(), span),
						}
					})?;
					f32::from_value(fv, span)
				};
				Ok((get("x")?, get("y")?))
			}

			for (iv, frame) in frames.iter().enumerate() {
				let v = (iv as f32) / ((resolution_v - 1) as f32);
				let tw = if let Some(ref tf) = twist_fn {
					let res = env.invoke_callable(
						Spanned::new(tf.clone(), span),
						&[EvaluatedArg {
							name: None,
							value: Spanned::new(Value::Float(v), span),
							span,
						}],
						span,
					)?;
					f32::from_value(&res, span)?
				} else {
					0.0
				};
				let (st, ct) = tw.sin_cos();
				let rx = [
					frame.right[0] * ct + frame.forward[0] * st,
					frame.right[1] * ct + frame.forward[1] * st,
					frame.right[2] * ct + frame.forward[2] * st,
				];
				let fx = [
					-frame.right[0] * st + frame.forward[0] * ct,
					-frame.right[1] * st + frame.forward[1] * ct,
					-frame.right[2] * st + frame.forward[2] * ct,
				];

				for iu in 0..cols {
					let u = (iu as f32) / (resolution_u as f32);
					let u_eval = if iu == resolution_u { 0.0 } else { u };
					let prof_val = env.invoke_callable(
						Spanned::new(profile_fn.clone(), span),
						&[
							EvaluatedArg {
								name: None,
								value: Spanned::new(Value::Float(u_eval), span),
								span,
							},
							EvaluatedArg {
								name: None,
								value: Spanned::new(Value::Float(v), span),
								span,
							},
						],
						span,
					)?;
					let (px_local, py_local) = extract_xy(&prof_val, span)?;
					let px = frame.position[0] + rx[0] * px_local + fx[0] * py_local;
					let py = frame.position[1] + rx[1] * px_local + fx[1] * py_local;
					let pz = frame.position[2] + rx[2] * px_local + fx[2] * py_local;
					positions.push([px, py, pz]);
					normals.push([0.0, 0.0, 0.0]);
					let rlen = (rx[0] * rx[0] + rx[1] * rx[1] + rx[2] * rx[2]).sqrt().max(1e-8);
					tangents.push([rx[0] / rlen, rx[1] / rlen, rx[2] / rlen, 1.0]);
					uvs.push([u, v]);

					let col = if let Some(ref cf) = color_fn {
						let res = env.invoke_callable(
							Spanned::new(cf.clone(), span),
							&[
								EvaluatedArg {
									name: None,
									value: Spanned::new(Value::Float(u_eval), span),
									span,
								},
								EvaluatedArg {
									name: None,
									value: Spanned::new(Value::Float(v), span),
									span,
								},
							],
							span,
						)?;
						let rgb3(c) = rgb3::from_value(&res, span)?;
						c
					} else {
						[1.0, 1.0, 1.0]
					};
					colors.push(col);
				}
			}

			for iv in 0..(resolution_v - 1) {
				for iu in 0..resolution_u {
					let a = (iv * cols + iu) as u32;
					let b = a + 1;
					let c = ((iv + 1) * cols + iu) as u32;
					let d = c + 1;
					indices.push([a, b, d]);
					indices.push([a, d, c]);
				}
			}

			// Accumulate smooth outward vertex normals from swept quads.
			let cross3 = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
				[a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
			};
			let sub3 = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
				[a[0] - b[0], a[1] - b[1], a[2] - b[2]]
			};
			for tri in &indices {
				let p0 = positions[tri[0] as usize];
				let p1 = positions[tri[1] as usize];
				let p2 = positions[tri[2] as usize];
				let fnrm = cross3(sub3(p1, p0), sub3(p2, p0));
				for &idx in tri {
					let n = &mut normals[idx as usize];
					n[0] += fnrm[0];
					n[1] += fnrm[1];
					n[2] += fnrm[2];
				}
			}
			// Weld seam normals so u = 0 and u = 1 shade continuously.
			for iv in 0..resolution_v {
				let i0 = iv * cols;
				let i1 = iv * cols + resolution_u;
				let nx = normals[i0][0] + normals[i1][0];
				let ny = normals[i0][1] + normals[i1][1];
				let nz = normals[i0][2] + normals[i1][2];
				normals[i0] = [nx, ny, nz];
				normals[i1] = [nx, ny, nz];
			}
			for n in &mut normals {
				let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
				if len > 1e-8 {
					*n = [n[0] / len, n[1] / len, n[2] / len];
				} else {
					*n = [0.0, 1.0, 0.0];
				}
			}

			if cap_ends {
				// Start cap (v = 0)
				let f0 = &frames[0];
				let start_n = [-f0.up[0], -f0.up[1], -f0.up[2]];
				let start_center_idx = positions.len() as u32;
				let mut start_col = [0.0f32; 3];
				for iu in 0..resolution_u {
					let c = colors[iu];
					start_col = [start_col[0] + c[0], start_col[1] + c[1], start_col[2] + c[2]];
				}
				let inv_u = 1.0 / resolution_u as f32;
				positions.push(f0.position);
				normals.push(start_n);
				tangents.push([f0.right[0], f0.right[1], f0.right[2], 1.0]);
				uvs.push([0.5, 0.0]);
				colors.push([start_col[0] * inv_u, start_col[1] * inv_u, start_col[2] * inv_u]);
				let start_ring_base = positions.len() as u32;
				for iu in 0..cols {
					positions.push(positions[iu]);
					normals.push(start_n);
					tangents.push([f0.right[0], f0.right[1], f0.right[2], 1.0]);
					uvs.push(uvs[iu]);
					colors.push(colors[iu]);
				}
				for iu in 0..resolution_u {
					indices.push([start_center_idx, start_ring_base + iu as u32 + 1, start_ring_base + iu as u32]);
				}

				// End cap (v = 1)
				let f1 = &frames[resolution_v - 1];
				let end_n = f1.up;
				let end_row = (resolution_v - 1) * cols;
				let end_center_idx = positions.len() as u32;
				let mut end_col = [0.0f32; 3];
				for iu in 0..resolution_u {
					let c = colors[end_row + iu];
					end_col = [end_col[0] + c[0], end_col[1] + c[1], end_col[2] + c[2]];
				}
				positions.push(f1.position);
				normals.push(end_n);
				tangents.push([f1.right[0], f1.right[1], f1.right[2], 1.0]);
				uvs.push([0.5, 1.0]);
				colors.push([end_col[0] * inv_u, end_col[1] * inv_u, end_col[2] * inv_u]);
				let end_ring_base = positions.len() as u32;
				for iu in 0..cols {
					let src = end_row + iu;
					positions.push(positions[src]);
					normals.push(end_n);
					tangents.push([f1.right[0], f1.right[1], f1.right[2], 1.0]);
					uvs.push(uvs[src]);
					colors.push(colors[src]);
				}
				for iu in 0..resolution_u {
					indices.push([end_center_idx, end_ring_base + iu as u32, end_ring_base + iu as u32 + 1]);
				}
			}

			Ok(Value::Surface(Rc::new(Surface {
				submeshes: vec![crate::surface::SubMesh {
					positions,
					normals,
					tangents,
					colors,
					uvs,
					biome_weights: Vec::new(),
					joints: Vec::new(),
					weights: Vec::new(),
					skin_index: None,
					indices,
					material: crate::surface::PbrMaterial::default(),
					texture: None,
					sdf_info: None,
					instance_transforms: Vec::new(),
					instance_colors: Vec::new(),
					instance_normals: Vec::new(),
					instance_joints: Vec::new(),
					instance_weights: Vec::new(),
					zones: Vec::new(),
				}],
				joints: Vec::new(),
				skins: Vec::new(),
				placements: Vec::new(),
			})))
		},
	);


}

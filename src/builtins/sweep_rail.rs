use std::rc::Rc;

use crate::{
	ast::{
		span::{nospan, Spanned},
		Expr, Parameter, Type, TypeKind,
	},
	eval::{
		builtins::{register_with_named_args as register, Args},
		extract, Environment, EvaluatedArg, FromValue, Result, Span, TypeError, Value,
	},
	surface::Surface,
};

use super::{bandmesh::loop_type, rgb3, vec3};

#[derive(Clone, Copy)]
struct RailSample {
	position: [f32; 3],
	normal: [f32; 3],
	uv: [f32; 2],
}

#[derive(Clone, Copy)]
struct ProfilePoint {
	x: f32,
	y: f32,
	crease: bool,
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	[a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
	[a[0] - b[0], a[1] - b[1], a[2] - b[2]]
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
fn normalize3(a: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
	let l = len3(a);
	if l > 1e-8 {
		[a[0] / l, a[1] / l, a[2] / l]
	} else {
		fallback
	}
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
	[
		a[0] + (b[0] - a[0]) * t,
		a[1] + (b[1] - a[1]) * t,
		a[2] + (b[2] - a[2]) * t,
	]
}

#[inline]
fn lerp2(a: [f32; 2], b: [f32; 2], t: f32) -> [f32; 2] {
	[a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

fn parse_loop<'t>(val: &Value<'t>, span: Span) -> Result<'t, (Vec<RailSample>, bool)> {
	let Value::Record(fields) = val else {
		return Err(TypeError::Mismatch {
			expected: nospan(loop_type()),
			actual: Spanned::new(val.type_of(), span),
		});
	};
	let closed = extract::<bool>(fields, "closed", span)?;
	let points_val = extract::<Value>(fields, "points", span)?;
	let Value::List(points_list) = points_val else {
		return Err(TypeError::Mismatch {
			expected: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
				Type::anonymous(TypeKind::Record(vec![])),
			))))),
			actual: Spanned::new(points_val.type_of(), span),
		});
	};
	let mut samples = Vec::with_capacity(points_list.len());
	for item in points_list.iter() {
		let Value::Record(pf) = item else {
			return Err(TypeError::Mismatch {
				expected: nospan(Type::anonymous(TypeKind::Record(vec![]))),
				actual: Spanned::new(item.type_of(), span),
			});
		};
		let vec3(position) = extract::<vec3>(pf, "position", span)?;
		let vec3(raw_normal) = extract::<vec3>(pf, "normal", span)?;
		let normal = normalize3(raw_normal, [0.0, 1.0, 0.0]);
		let uv_val = extract::<Value>(pf, "uv", span)?;
		let Value::Record(uv_fields) = uv_val else {
			return Err(TypeError::Mismatch {
				expected: nospan(Type::anonymous(TypeKind::Record(vec![]))),
				actual: Spanned::new(uv_val.type_of(), span),
			});
		};
		let u = extract::<f32>(&uv_fields, "u", span)?;
		let v = extract::<f32>(&uv_fields, "v", span)?;
		samples.push(RailSample {
			position,
			normal,
			uv: [u, v],
		});
	}
	Ok((samples, closed))
}

fn parse_profile<'t>(val: &Value<'t>, span: Span) -> Result<'t, Vec<ProfilePoint>> {
	let Value::List(list) = val else {
		return Err(TypeError::Mismatch {
			expected: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
				Type::anonymous(TypeKind::Record(vec![])),
			))))),
			actual: Spanned::new(val.type_of(), span),
		});
	};
	let mut profile = Vec::with_capacity(list.len());
	for item in list.iter() {
		let Value::Record(fields) = item else {
			return Err(TypeError::Mismatch {
				expected: nospan(Type::anonymous(TypeKind::Record(vec![]))),
				actual: Spanned::new(item.type_of(), span),
			});
		};
		let x = extract::<f32>(fields, "x", span)?;
		let y = extract::<f32>(fields, "y", span)?;
		let crease = match fields.iter().find(|(k, _)| *k == "crease") {
			Some((_, v)) => bool::from_value(v, span)?,
			None => false,
		};
		profile.push(ProfilePoint { x, y, crease });
	}
	Ok(profile)
}

fn resample_rail(samples: &[RailSample], closed: bool, target_count: usize) -> Vec<RailSample> {
	let n = samples.len();
	if n < 2 || target_count == 0 {
		return samples.to_vec();
	}

	let seg_count = if closed { n } else { n - 1 };
	let mut cumulative = Vec::with_capacity(seg_count + 1);
	cumulative.push(0.0f32);
	let mut total = 0.0f32;
	for i in 0..seg_count {
		let a = samples[i].position;
		let b = samples[(i + 1) % n].position;
		total += len3(sub3(b, a));
		cumulative.push(total);
	}

	if total < 1e-8 {
		return (0..target_count).map(|_| samples[0]).collect();
	}

	let mut out = Vec::with_capacity(target_count);
	let mut seg_idx = 0usize;
	for i in 0..target_count {
		let frac = if closed {
			i as f32 / target_count as f32
		} else if target_count <= 1 {
			0.0
		} else {
			i as f32 / (target_count - 1) as f32
		};
		let target_dist = (frac * total).clamp(0.0, total);
		while seg_idx + 1 < seg_count && cumulative[seg_idx + 1] < target_dist {
			seg_idx += 1;
		}
		let d0 = cumulative[seg_idx];
		let d1 = cumulative[seg_idx + 1];
		let local_t = if d1 - d0 > 1e-8 {
			((target_dist - d0) / (d1 - d0)).clamp(0.0, 1.0)
		} else {
			0.0
		};
		let a = samples[seg_idx];
		let b = samples[(seg_idx + 1) % n];
		out.push(RailSample {
			position: lerp3(a.position, b.position, local_t),
			normal: normalize3(lerp3(a.normal, b.normal, local_t), a.normal),
			uv: lerp2(a.uv, b.uv, local_t),
		});
	}
	out
}

fn is_two_arg_fn(val: &Value<'_>) -> bool {
	matches!(val, Value::Function { parameters, .. } if parameters.len() == 2)
}

fn eval_scalar_param<'t>(
	env: &mut Environment<'t>,
	val: &Value<'t>,
	u: f32,
	v: f32,
	default: f32,
	span: Span,
) -> Result<'t, f32> {
	match val {
		Value::Bool(false) => Ok(default),
		Value::Float(f) => Ok(*f),
		Value::Integer(i) => Ok(*i as f32),
		Value::Function { parameters, .. } if parameters.len() == 2 => {
			let out = env.invoke_callable(
				Spanned::new(val.clone(), span),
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
			f32::from_value(&out, span)
		},
		Value::Function { .. } | Value::Builtin(_) => {
			let out = env.invoke_callable(
				Spanned::new(val.clone(), span),
				&[EvaluatedArg {
					name: None,
					value: Spanned::new(Value::Float(v), span),
					span,
				}],
				span,
			)?;
			f32::from_value(&out, span)
		},
		other => Err(TypeError::Mismatch {
			expected: nospan(f32::expected_type()),
			actual: Spanned::new(other.type_of(), span),
		}),
	}
}

fn eval_color_param<'t>(
	env: &mut Environment<'t>,
	val: &Value<'t>,
	u: f32,
	v: f32,
	default: [f32; 3],
	span: Span,
) -> Result<'t, [f32; 3]> {
	match val {
		Value::Bool(false) => Ok(default),
		Value::Record(_) => Ok(rgb3::from_value(val, span)?.0),
		Value::Function { .. } | Value::Builtin(_) => {
			let out = env.invoke_callable(
				Spanned::new(val.clone(), span),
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
			Ok(rgb3::from_value(&out, span)?.0)
		},
		other => Err(TypeError::Mismatch {
			expected: nospan(rgb3::expected_type()),
			actual: Spanned::new(other.type_of(), span),
		}),
	}
}

fn compute_station_tangent(samples: &[RailSample], i: usize, closed: bool) -> [f32; 3] {
	let n = samples.len();
	let raw = if closed && n >= 2 {
		sub3(samples[(i + 1) % n].position, samples[(i + n - 1) % n].position)
	} else if i == 0 {
		sub3(samples[1].position, samples[0].position)
	} else if i + 1 == n {
		sub3(samples[n - 1].position, samples[n - 2].position)
	} else {
		sub3(samples[i + 1].position, samples[i - 1].position)
	};
	normalize3(raw, [0.0, 0.0, 1.0])
}

#[allow(unused_doc_comments)] // `///` lines above `register(...)` are extracted by `docs.rs` for `ulam --builtins`.
pub(super) fn register_sweep_rail<'t>(env: &mut Environment<'t>) {
	/// Sweeps a 2D `profile` `[(x, y, crease)]` along a surface-normal-locked `rail_a: Loop`, or lofts across two rails when `rail_b: Loop` is provided. Supports arc-length resampling (`res_v`), creased profile corners for hard edges (`crease: true`), normal `offset(t)`, pitch `tilt(t)` in radians around the rail tangent, `width(t)`, `thickness(t)`, center-spine `ridge(t)`, closed `solid` shells with flat end caps on open rails, optional `color(u, v)`, and optional skin `joint`.
	let profile_elem_type = Type::anonymous(TypeKind::Record(vec![
		("x", nospan(f32::expected_type())),
		("y", nospan(f32::expected_type())),
		("crease", nospan(bool::expected_type())),
	]));
	register(
		env,
		"sweep_rail",
		vec![
			Parameter {
				name: nospan("rail_a"),
				ty: nospan(loop_type()),
				default: None,
			},
			Parameter {
				name: nospan("profile"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					profile_elem_type,
				))))),
				default: None,
			},
			Parameter {
				name: nospan("rail_b"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: Some(nospan(Expr::Bool(false))),
			},
			Parameter {
				name: nospan("res_v"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(Expr::Integer(0))),
			},
			Parameter {
				name: nospan("offset"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: Some(nospan(Expr::Bool(false))),
			},
			Parameter {
				name: nospan("tilt"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: Some(nospan(Expr::Bool(false))),
			},
			Parameter {
				name: nospan("width"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: Some(nospan(Expr::Bool(false))),
			},
			Parameter {
				name: nospan("thickness"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: Some(nospan(Expr::Bool(false))),
			},
			Parameter {
				name: nospan("ridge"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: Some(nospan(Expr::Bool(false))),
			},
			Parameter {
				name: nospan("solid"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(Expr::Bool(true))),
			},
			Parameter {
				name: nospan("color"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: Some(nospan(Expr::Bool(false))),
			},
			Parameter {
				name: nospan("joint"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(Expr::Integer(-1))),
			},
			Parameter {
				name: nospan("zone"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(Expr::String(String::new()))),
			},
		],
		Rc::<Surface>::expected_type(),
		|env, args: &mut Args| {
			let span = args.call_span;
			let rail_a_val = args.get::<Value>("rail_a")?;
			let profile_val = args.get::<Value>("profile")?;
			let rail_b_val = args.get_or("rail_b", Value::Bool(false))?;
			let res_v = args.get_or("res_v", 0usize)?;
			let offset_val = args.get_or("offset", Value::Bool(false))?;
			let tilt_val = args.get_or("tilt", Value::Bool(false))?;
			let width_val = args.get_or("width", Value::Bool(false))?;
			let thickness_val = args.get_or("thickness", Value::Bool(false))?;
			let ridge_val = args.get_or("ridge", Value::Bool(false))?;
			let solid = args.get_or("solid", true)?;
			let color_val = args.get_or("color", Value::Bool(false))?;
			let joint = args.get_or("joint", -1i64)?;
			let zone = args.get_or::<String>("zone", String::new())?;

			let (raw_a, closed_a) = parse_loop(&rail_a_val, span)?;
			let profile = parse_profile(&profile_val, span)?;
			let rail_b_opt = match rail_b_val {
				Value::Bool(false) => None,
				ref other => Some(parse_loop(other, span)?),
			};

			if raw_a.len() < 2 || profile.len() < 2 || (solid && profile.len() < 3) {
				return Ok(Value::Surface(Rc::new(Surface::from_mesh_with_biome(
					Vec::new(),
					Vec::new(),
					Vec::new(),
					Vec::new(),
				))));
			}
			if let Some((ref raw_b, _)) = rail_b_opt {
				if raw_b.len() < 2 {
					return Ok(Value::Surface(Rc::new(Surface::from_mesh_with_biome(
						Vec::new(),
						Vec::new(),
						Vec::new(),
						Vec::new(),
					))));
				}
			}

			let is_closed = match &rail_b_opt {
				Some((_, closed_b)) => closed_a && *closed_b,
				None => closed_a,
			};

			let target_n = if res_v > 0 {
				if is_closed {
					res_v.max(3)
				} else {
					res_v.max(2)
				}
			} else if let Some((ref raw_b, _)) = rail_b_opt {
				raw_a.len().max(raw_b.len())
			} else {
				raw_a.len()
			};

			let samples_a = if res_v > 0 || rail_b_opt.is_some() {
				resample_rail(&raw_a, closed_a, target_n)
			} else {
				raw_a
			};
			let samples_b = rail_b_opt
				.as_ref()
				.map(|(raw_b, closed_b)| resample_rail(raw_b, *closed_b, target_n));

			let n = samples_a.len();
			let m = profile.len();
			let seg_count = if solid { m } else { m - 1 };

			let mut px_min = f32::INFINITY;
			let mut px_max = f32::NEG_INFINITY;
			for pt in &profile {
				px_min = px_min.min(pt.x);
				px_max = px_max.max(pt.x);
			}
			let px_span = px_max - px_min;

			let default_color = [0.65f32, 0.70, 0.78];

			// Precompute station parameters & positions for each profile vertex (n x m).
			let mut station_tangents = Vec::with_capacity(n);
			let mut ring_positions: Vec<Vec<[f32; 3]>> = Vec::with_capacity(n);
			let mut ring_colors: Vec<Vec<[f32; 3]>> = Vec::with_capacity(n);
			let mut station_v = Vec::with_capacity(n);

			let off_2d = is_two_arg_fn(&offset_val);
			let tilt_2d = is_two_arg_fn(&tilt_val);
			let width_2d = is_two_arg_fn(&width_val);
			let thickness_2d = is_two_arg_fn(&thickness_val);
			let ridge_2d = is_two_arg_fn(&ridge_val);

			for i in 0..n {
				let v = if is_closed {
					i as f32 / n as f32
				} else {
					i as f32 / (n - 1).max(1) as f32
				};
				station_v.push(v);

				let off_v = if off_2d {
					0.0
				} else {
					eval_scalar_param(env, &offset_val, 0.5, v, 0.0, span)?
				};
				let tilt_v = if tilt_2d {
					0.0
				} else {
					eval_scalar_param(env, &tilt_val, 0.5, v, 0.0, span)?
				};
				let wid_v = if width_2d {
					1.0
				} else {
					eval_scalar_param(env, &width_val, 0.5, v, 1.0, span)?
				};
				let thk_v = if thickness_2d {
					1.0
				} else {
					eval_scalar_param(env, &thickness_val, 0.5, v, 1.0, span)?
				};
				let rdg_v = if ridge_2d {
					0.0
				} else {
					eval_scalar_param(env, &ridge_val, 0.5, v, 0.0, span)?
				};

				let tangent = if let Some(ref sb) = samples_b {
					let ta = compute_station_tangent(&samples_a, i, is_closed);
					let tb = compute_station_tangent(sb, i, is_closed);
					normalize3(add3(ta, tb), ta)
				} else {
					compute_station_tangent(&samples_a, i, is_closed)
				};
				station_tangents.push(tangent);

				let mut row_pos = Vec::with_capacity(m);
				let mut row_col = Vec::with_capacity(m);

				for k in 0..m {
					let pt = profile[k];
					let s_norm = if px_span.abs() > 1e-6 {
						((pt.x - px_min) / px_span).clamp(0.0, 1.0)
					} else {
						0.5
					};
					let ridge_factor = 1.0 - (2.0 * s_norm - 1.0).abs();

					let off = if off_2d {
						eval_scalar_param(env, &offset_val, s_norm, v, 0.0, span)?
					} else {
						off_v
					};
					let tilt_angle = if tilt_2d {
						eval_scalar_param(env, &tilt_val, s_norm, v, 0.0, span)?
					} else {
						tilt_v
					};
					let wid = if width_2d {
						eval_scalar_param(env, &width_val, s_norm, v, 1.0, span)?
					} else {
						wid_v
					};
					let thk = if thickness_2d {
						eval_scalar_param(env, &thickness_val, s_norm, v, 1.0, span)?
					} else {
						thk_v
					};
					let rdg = if ridge_2d {
						eval_scalar_param(env, &ridge_val, s_norm, v, 0.0, span)?
					} else {
						rdg_v
					};
					let (sin_t, cos_t) = tilt_angle.sin_cos();

					let world_pos = if let Some(ref sb) = samples_b {
						let a = samples_a[i];
						let b = sb[i];
						let s_scaled = (0.5 + (s_norm - 0.5) * wid).clamp(0.0, 1.0);
						let base_pos = lerp3(a.position, b.position, s_scaled);
						let raw_n = normalize3(lerp3(a.normal, b.normal, s_scaled), a.normal);
						let n_ortho = normalize3(
							sub3(raw_n, scale3(tangent, dot3(raw_n, tangent))),
							[0.0, 1.0, 0.0],
						);
						let binormal = normalize3(cross3(tangent, n_ortho), [1.0, 0.0, 0.0]);
						let n_tilted = add3(scale3(n_ortho, cos_t), scale3(binormal, sin_t));
						let h = off + pt.y * thk + rdg * ridge_factor;
						add3(base_pos, scale3(n_tilted, h))
					} else {
						let a = samples_a[i];
						let n_ortho = normalize3(
							sub3(a.normal, scale3(tangent, dot3(a.normal, tangent))),
							[0.0, 1.0, 0.0],
						);
						let binormal = normalize3(cross3(tangent, n_ortho), [1.0, 0.0, 0.0]);
						let n_tilted = add3(scale3(n_ortho, cos_t), scale3(binormal, sin_t));
						let b_tilted = sub3(scale3(binormal, cos_t), scale3(n_ortho, sin_t));
						let base_pos = add3(a.position, scale3(n_ortho, off));
						let h = pt.y * thk + rdg * ridge_factor;
						add3(base_pos, add3(scale3(b_tilted, pt.x * wid), scale3(n_tilted, h)))
					};

					let col = eval_color_param(env, &color_val, s_norm, v, default_color, span)?;
					row_pos.push(world_pos);
					row_col.push(col);
				}

				ring_positions.push(row_pos);
				ring_colors.push(row_col);
			}

			// Partition segments into smooth strips separated by `crease: true` corners.
			let mut positions: Vec<[f32; 3]> = Vec::new();
			let mut colors: Vec<[f32; 3]> = Vec::new();
			let mut uvs: Vec<[f32; 2]> = Vec::new();
			let mut normals: Vec<[f32; 3]> = Vec::new();
			let mut indices: Vec<[u32; 3]> = Vec::new();

			let mut seg_start_col: Vec<usize> = vec![0; seg_count];
			let mut seg_end_col: Vec<usize> = vec![0; seg_count];
			let mut col_profile_idx: Vec<usize> = Vec::new();
			let mut col_u: Vec<f32> = Vec::new();

			let mut cur_col = 0usize;
			for seg in 0..seg_count {
				let k0 = seg;
				let k1 = (seg + 1) % m;
				let is_first = seg == 0;
				let split_before = is_first || profile[k0].crease;
				if split_before {
					if !is_first {
						cur_col += 1;
					}
					col_profile_idx.push(k0);
					col_u.push(seg as f32 / seg_count as f32);
				}
				seg_start_col[seg] = cur_col;

				let is_last = seg + 1 == seg_count;
				let wrap_to_zero = solid && is_last && !profile[0].crease;
				if wrap_to_zero {
					seg_end_col[seg] = 0;
				} else {
					cur_col += 1;
					col_profile_idx.push(k1);
					col_u.push((seg + 1) as f32 / seg_count as f32);
					seg_end_col[seg] = cur_col;
				}
			}

			let col_count = col_profile_idx.len();
			let ring_count = if is_closed { n + 1 } else { n };

			for r in 0..ring_count {
				let i = r % n;
				let v_uv = if is_closed {
					r as f32 / n as f32
				} else {
					station_v[i]
				};
				for c in 0..col_count {
					let k = col_profile_idx[c];
					positions.push(ring_positions[i][k]);
					colors.push(ring_colors[i][k]);
					uvs.push([col_u[c], v_uv]);
				}
			}

			let v_seg_count = if is_closed { n } else { n - 1 };
			let wall_vert_count = ring_count * col_count;
			for r in 0..v_seg_count {
				let r0 = r * col_count;
				let r1 = (r + 1) * col_count;
				for seg in 0..seg_count {
					let c0 = seg_start_col[seg];
					let c1 = seg_end_col[seg];
					let v00 = (r0 + c0) as u32;
					let v01 = (r0 + c1) as u32;
					let v11 = (r1 + c1) as u32;
					let v10 = (r1 + c0) as u32;
					indices.push([v00, v01, v11]);
					indices.push([v00, v11, v10]);
				}
			}

			// Compute smooth normals strictly within each creased strip.
			normals.resize(wall_vert_count, [0.0, 0.0, 0.0]);
			for tri in &indices {
				let p0 = positions[tri[0] as usize];
				let p1 = positions[tri[1] as usize];
				let p2 = positions[tri[2] as usize];
				let fnrm = cross3(sub3(p1, p0), sub3(p2, p0));
				for &vid in tri {
					let dst = &mut normals[vid as usize];
					dst[0] += fnrm[0];
					dst[1] += fnrm[1];
					dst[2] += fnrm[2];
				}
			}
			for nrm in &mut normals {
				*nrm = normalize3(*nrm, [0.0, 1.0, 0.0]);
			}

			// If closed along v and ring 0 matches ring n, blend normals across the v seam.
			if is_closed {
				for c in 0..col_count {
					let a = c;
					let b = n * col_count + c;
					let avg = normalize3(add3(normals[a], normals[b]), normals[a]);
					normals[a] = avg;
					normals[b] = avg;
				}
			}

			// End caps for solid open rails (flat normals for crisp cap edges).
			if solid && !is_closed {
				let add_cap = |station_idx: usize,
				               cap_normal: [f32; 3],
				               flip: bool,
				               positions: &mut Vec<[f32; 3]>,
				               colors: &mut Vec<[f32; 3]>,
				               uvs: &mut Vec<[f32; 2]>,
				               normals: &mut Vec<[f32; 3]>,
				               indices: &mut Vec<[u32; 3]>| {
					let mut center = [0.0f32; 3];
					let mut center_col = [0.0f32; 3];
					for k in 0..m {
						center = add3(center, ring_positions[station_idx][k]);
						center_col = add3(center_col, ring_colors[station_idx][k]);
					}
					let inv_m = 1.0 / m as f32;
					center = scale3(center, inv_m);
					center_col = scale3(center_col, inv_m);

					let center_id = positions.len() as u32;
					positions.push(center);
					colors.push(center_col);
					uvs.push([0.5, 0.5]);
					normals.push(cap_normal);

					let rim_base = positions.len() as u32;
					for k in 0..m {
						positions.push(ring_positions[station_idx][k]);
						colors.push(ring_colors[station_idx][k]);
						uvs.push([k as f32 / m as f32, 0.5]);
						normals.push(cap_normal);
					}

					for k in 0..m {
						let a = rim_base + k as u32;
						let b = rim_base + ((k + 1) % m) as u32;
						if flip {
							indices.push([center_id, b, a]);
						} else {
							indices.push([center_id, a, b]);
						}
					}
				};

				add_cap(
					0,
					scale3(station_tangents[0], -1.0),
					true,
					&mut positions,
					&mut colors,
					&mut uvs,
					&mut normals,
					&mut indices,
				);
				add_cap(
					n - 1,
					station_tangents[n - 1],
					false,
					&mut positions,
					&mut colors,
					&mut uvs,
					&mut normals,
					&mut indices,
				);
			}

			let mut surf = Surface::from_mesh_with_biome(positions, colors, Vec::new(), indices);
			surf.submeshes[0].uvs = uvs;
			surf.submeshes[0].normals = normals;
			if !zone.is_empty() && !surf.submeshes[0].indices.is_empty() {
				let tri_count = surf.submeshes[0].indices.len();
				surf.submeshes[0].zones.push(crate::surface::ZoneRange {
					name: zone,
					ranges: vec![[0, tri_count]],
				});
			}
			if joint >= 0 {
				let vert_count = surf.submeshes[0].positions.len();
				let j = joint as u16;
				surf.submeshes[0].joints = vec![[j, 0, 0, 0]; vert_count];
				surf.submeshes[0].weights = vec![[1.0, 0.0, 0.0, 0.0]; vert_count];
			}

			Ok(Value::Surface(Rc::new(surf)))
		},
	);
}

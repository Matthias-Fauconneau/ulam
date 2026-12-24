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
	hole_sdf: Option<f32>,
	skin: Option<([u16; 4], [f32; 4])>,
}

struct BandmeshJit {
	closure: crate::eval::jit::CompiledClosure,
	u_slot: usize,
	t_slot: usize,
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
	hole_sdf_slot: Option<usize>,
	joint_slot: Option<usize>,
	joints_slots: Option<[usize; 4]>,
	weights_slots: Option<[usize; 4]>,
}

impl BandmeshJit {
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
			u_slot: closure.param_float_slot_at(0)?,
			t_slot: closure.param_float_slot_at(1)?,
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
			hole_sdf_slot: closure.ret_record_float_slot("hole_sdf", None),
			joint_slot: closure.ret_record_int_slot("joint", None),
			joints_slots,
			weights_slots,
			closure,
		})
	}

	#[inline]
	fn eval(&self, u: f32, t: f32) -> EvalSample {
		let mut buf = [0u64; 64];
		let slots = &mut buf[..self.max_slots];
		slots[self.u_slot] = u.to_bits() as u64;
		slots[self.t_slot] = t.to_bits() as u64;
		self.closure.call_raw(slots);
		let f = |slot: usize| f32::from_bits(slots[slot] as u32);
		let iv = |slot: usize| slots[slot] as i64;
		let skin = if let (Some(js), Some(ws)) = (self.joints_slots, self.weights_slots) {
			Some((
				[
					iv(js[0]).max(0) as u16,
					iv(js[1]).max(0) as u16,
					iv(js[2]).max(0) as u16,
					iv(js[3]).max(0) as u16,
				],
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
			hole_sdf: self.hole_sdf_slot.map(f),
			skin,
		}
	}
}

struct BandSpec<'t> {
	field: Value<'t>,
	res_v: usize,
	v0: f32,
	v1: f32,
	crease: bool,
	u_closed: bool,
	zone: Option<String>,
	jit: Option<BandmeshJit>,
}

fn check_band_param_names(band_index: usize, field: &Value<'_>) {
	if let Value::Function { parameters, .. } = field {
		if parameters.len() == 2 {
			let p0 = parameters[0].name.inner;
			let p1 = parameters[1].name.inner;
			if p0 != "u" || p1 != "t" {
				eprintln!(
					"warning: bandmesh bands[{band_index}].field declares parameters ({p0}, {p1}); expected (u, t)"
				);
			}
		}
	}
}

fn opt_bool<'t>(
	fields: &[(&'t str, Value<'t>)],
	key: &str,
	default: bool,
	span: Span,
) -> Result<'t, bool> {
	match fields.iter().find(|(k, _)| *k == key) {
		Some((_, v)) => bool::from_value(v, span),
		None => Ok(default),
	}
}

fn opt_zone<'t>(fields: &[(&'t str, Value<'t>)], span: Span) -> Result<'t, Option<String>> {
	match fields.iter().find(|(k, _)| *k == "zone") {
		Some((_, v)) => {
			let s = String::from_value(v, span)?;
			if s.is_empty() {
				Ok(None)
			} else {
				Ok(Some(s))
			}
		},
		None => Ok(None),
	}
}

fn eval_field_interp<'t>(
	env: &mut Environment<'t>,
	field: &Value<'t>,
	u: f32,
	t: f32,
	span: Span,
) -> Result<'t, EvalSample> {
	let p = env.invoke_callable(
		Spanned::new(field.clone(), span),
		&[
			EvaluatedArg {
				name: None,
				value: Spanned::new(Value::Float(u), span),
				span,
			},
			EvaluatedArg {
				name: None,
				value: Spanned::new(Value::Float(t), span),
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
					alias: Some("Vertex"),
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
		hole_sdf: opt_f32("hole_sdf")?,
		skin: opt_skin()?,
	})
}

pub(super) fn uv_type<'t>() -> Type<'t> {
	Type {
		kind: TypeKind::Record(vec![
			("u", nospan(f32::expected_type())),
			("v", nospan(f32::expected_type())),
		]),
		alias: Some("uv"),
	}
}

pub(super) fn loop_point_type<'t>() -> Type<'t> {
	Type {
		kind: TypeKind::Record(vec![
			("position", nospan(vec3::expected_type())),
			("normal", nospan(vec3::expected_type())),
			("uv", nospan(uv_type())),
		]),
		alias: None,
	}
}

pub(super) fn loop_type<'t>() -> Type<'t> {
	Type {
		kind: TypeKind::Record(vec![
			(
				"points",
				nospan(Type::anonymous(TypeKind::List(Box::new(nospan(loop_point_type()))))),
			),
			("closed", nospan(bool::expected_type())),
		]),
		alias: Some("Loop"),
	}
}

#[allow(unused_doc_comments)] // `///` lines above `register(...)` are extracted by `docs.rs` for `ulam --builtins`.
pub(super) fn register_bandmesh<'t>(env: &mut Environment<'t>) {
	/// Builds a surface and clipped hole boundary loops from one or more parametric `Band` strips `(field, res_v, v0, v1, crease, u_closed)` sampled over `u in [0, 1]` and band-local `t in [0, 1]`. Uncreased seams share vertices for smooth normals; creased seams split vertices for hard edges; `u_closed` wraps `u = 1` back to `u = 0` when untextured. If `field` returns an optional `hole_sdf` float (`< 0` inside hole, `>= 0` solid), triangles crossing zero are clipped with edge-cut deduplication and `field(u, t)` re-evaluation at cut points (geometry only; ignored during `tex_res` texture baking). Returns `(surface, loops)` where each `Loop` is `(points: [(position, normal, uv)], closed)` ordered with consistent triangle-induced winding.
	let return_type = Type {
		kind: TypeKind::Record(vec![
			("surface", nospan(Rc::<Surface>::expected_type())),
			(
				"loops",
				nospan(Type::anonymous(TypeKind::List(Box::new(nospan(loop_type()))))),
			),
		]),
		alias: None,
	};
	register(
		env,
		"bandmesh",
		vec![
			Parameter {
				name: nospan("bands"),
				ty: nospan(Type {
					kind: TypeKind::List(Box::new(nospan(Type {
						kind: TypeKind::Record(vec![
							(
								"field",
								nospan(Type {
									kind: TypeKind::Function {
										parameter_types: vec![
											nospan(f32::expected_type()),
											nospan(f32::expected_type()),
										],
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
							),
							("res_v", nospan(usize::expected_type())),
							("v0", nospan(f32::expected_type())),
							("v1", nospan(f32::expected_type())),
							("crease", nospan(bool::expected_type())),
							("u_closed", nospan(bool::expected_type())),
						]),
						alias: Some("Band"),
					}))),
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
				name: nospan("tex_res"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
		],
		return_type,
		|env, args: &mut Args| {
			let bands_val = args.get::<Value>("bands")?;
			let res_u = args.get_or("res_u", 4usize)?;
			let tex_res = args.get_or("tex_res", 0usize)?;
			let span = args.call_span;

			let Value::List(raw_bands) = bands_val else {
				return Err(TypeError::Mismatch {
					expected: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
						Type::anonymous(TypeKind::Record(vec![])),
					))))),
					actual: Spanned::new(bands_val.type_of(), span),
				});
			};

			if raw_bands.is_empty() {
				let empty_surface = Surface::from_mesh_with_biome(
					Vec::new(),
					Vec::new(),
					Vec::new(),
					Vec::new(),
				);
				return Ok(Value::Record(Rc::new(vec![
					("surface", Value::Surface(Rc::new(empty_surface))),
					("loops", Value::List(Rc::new(Vec::new()))),
				])));
			}

			let mut parsed_bands: Vec<(Value<'t>, usize, f32, f32, bool, bool, Option<String>)> =
				Vec::with_capacity(raw_bands.len());
			for (band_index, item) in raw_bands.iter().enumerate() {
				let Value::Record(fields) = item else {
					return Err(TypeError::Mismatch {
						expected: nospan(Type::anonymous(TypeKind::Record(vec![]))),
						actual: Spanned::new(item.type_of(), span),
					});
				};
				let field = extract::<Value>(fields, "field", span)?;
				let res_v = extract::<usize>(fields, "res_v", span)?;
				let v0 = extract::<f32>(fields, "v0", span)?;
				let v1 = extract::<f32>(fields, "v1", span)?;
				let crease = opt_bool(fields, "crease", false, span)?;
				let u_closed = opt_bool(fields, "u_closed", false, span)?;
				let zone = opt_zone(fields, span)?;

				check_band_param_names(band_index, &field);
				parsed_bands.push((field, res_v, v0, v1, crease, u_closed, zone));
			}

			let compiled_closures: Vec<Option<crate::eval::jit::CompiledClosure>> =
				if !crate::eval::jit::disabled() {
					let field_refs: Vec<&Value<'t>> =
						parsed_bands.iter().map(|(field, ..)| field).collect();
					let closures =
						crate::eval::jit::compile_closures_checked(&field_refs).map_err(|reason| {
							TypeError::JitCompileError {
								context: "bandmesh(field)",
								reason,
								span,
							}
						})?;
					closures.into_iter().map(Some).collect()
				} else {
					(0..parsed_bands.len()).map(|_| None).collect()
				};

			let mut bands: Vec<BandSpec<'t>> = Vec::with_capacity(parsed_bands.len());
			let mut v_min = f32::INFINITY;
			let mut v_max = f32::NEG_INFINITY;

			for ((field, res_v, v0, v1, crease, u_closed, zone), closure) in
				parsed_bands.into_iter().zip(compiled_closures)
			{
				let jit = closure.and_then(BandmeshJit::new);

				v_min = v_min.min(v0.min(v1));
				v_max = v_max.max(v0.max(v1));

				bands.push(BandSpec {
					field,
					res_v,
					v0,
					v1,
					crease,
					u_closed,
					zone,
					jit,
				});
			}

			let v_span = v_max - v_min;
			let map_v_uv = |v_world: f32| -> f32 {
				if tex_res > 0 && v_span.abs() > 1e-8 {
					(v_world - v_min) / v_span
				} else {
					v_world
				}
			};

			let mut positions: Vec<[f32; 3]> = Vec::new();
			let mut normals: Vec<[f32; 3]> = Vec::new();
			let mut has_normal = false;
			let mut explicit_tangents: Vec<Option<[f32; 3]>> = Vec::new();
			let mut vertex_tangent_basis: Vec<([f32; 3], [f32; 3])> = Vec::new();
			let mut colors: Vec<[f32; 3]> = Vec::new();
			let mut uvs: Vec<[f32; 2]> = Vec::new();
			let mut biome_weights: Vec<f32> = Vec::new();
			let mut has_biome_weight = false;
			let mut vert_joints: Vec<[u16; 4]> = Vec::new();
			let mut vert_weights: Vec<[f32; 4]> = Vec::new();
			let mut has_skin = false;
			let mut hole_sdf_values: Vec<f32> = Vec::new();
			let mut has_hole_sdf = false;
			let mut edge_cut_cache: std::collections::HashMap<(u32, u32), u32> =
				std::collections::HashMap::new();
			let mut cut_segments: Vec<(u32, u32)> = Vec::new();
			let mut indices: Vec<[u32; 3]> = Vec::new();

			let eps_sq = 1e-8f32;
			let sub_vec = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
			let dot_vec = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
			let cross_vec = |a: [f32; 3], b: [f32; 3]| {
				[
					a[1] * b[2] - a[2] * b[1],
					a[2] * b[0] - a[0] * b[2],
					a[0] * b[1] - a[1] * b[0],
				]
			};
			let lerp3 = |a: [f32; 3], b: [f32; 3], f: f32| {
				[
					a[0] + (b[0] - a[0]) * f,
					a[1] + (b[1] - a[1]) * f,
					a[2] + (b[2] - a[2]) * f,
				]
			};
			let dist_sq = |a: [f32; 3], b: [f32; 3]| {
				let dx = a[0] - b[0];
				let dy = a[1] - b[1];
				let dz = a[2] - b[2];
				dx * dx + dy * dy + dz * dz
			};

			let mut prev_end_row: Option<Vec<u32>> = None;
			let mut prev_end_pos: Option<Vec<[f32; 3]>> = None;
			let mut prev_end_v: f32 = 0.0;
			let mut zones: Vec<crate::surface::ZoneRange> = Vec::new();

			for (band_index, band) in bands.iter().enumerate() {
				let zone_start_tri = indices.len();
				let res_v = band.res_v;
				let stride = res_v + 1;
				let mut grid_positions: Vec<[f32; 3]> = vec![[0.0; 3]; (res_u + 1) * stride];
				let mut grid_idx = vec![vec![0u32; stride]; res_u + 1];

				let band_samples: Option<Vec<EvalSample>> = band.jit.as_ref().map(|jit| {
					use rayon::prelude::*;
					let total = (res_u + 1) * stride;
					(0..total)
						.into_par_iter()
						.map(|idx| {
							let i = idx / stride;
							let j = idx % stride;
							let u = if res_u == 0 { 0.0 } else { i as f32 / res_u as f32 };
							let t = if res_v == 0 { 0.0 } else { j as f32 / res_v as f32 };
							jit.eval(u, t)
						})
						.collect()
				});

				// First pass: evaluate samples and populate grid positions for derivatives.
				let mut interp_samples: Vec<EvalSample> = if band_samples.is_none() {
					Vec::with_capacity((res_u + 1) * stride)
				} else {
					Vec::new()
				};

				for i in 0..=res_u {
					let u = if res_u == 0 { 0.0 } else { i as f32 / res_u as f32 };
					for j in 0..=res_v {
						let t = if res_v == 0 { 0.0 } else { j as f32 / res_v as f32 };
						let flat = i * stride + j;
						let pos = match &band_samples {
							Some(samples) => samples[flat].pos.0,
							None => {
								let s = eval_field_interp(env, &band.field, u, t, span)?;
								let p = s.pos.0;
								interp_samples.push(s);
								p
							},
						};
						grid_positions[flat] = pos;
					}
				}

				let samples_slice: &[EvalSample] = match &band_samples {
					Some(s) => s.as_slice(),
					None => interp_samples.as_slice(),
				};

				let grid_pos = |gi: usize, gj: usize| -> [f32; 3] { grid_positions[gi * stride + gj] };

				let compute_basis = |gi: usize, gj: usize| -> ([f32; 3], [f32; 3]) {
					let dp_du = if res_u == 0 {
						[1.0, 0.0, 0.0]
					} else if band.u_closed && res_u >= 2 && (gi == 0 || gi == res_u) {
						sub_vec(grid_pos(1, gj), grid_pos(res_u - 1, gj))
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
					(dp_du, dp_dv)
				};

				let mut end_row: Vec<u32> = Vec::with_capacity(res_u + 1);
				let mut end_pos: Vec<[f32; 3]> = Vec::with_capacity(res_u + 1);

				let can_stitch_prev = band_index > 0
					&& !band.crease
					&& prev_end_row.is_some()
					&& (tex_res == 0 || (band.v0 - prev_end_v).abs() < 1e-6);

				for i in 0..=res_u {
					let u = if res_u == 0 { 0.0 } else { i as f32 / res_u as f32 };
					let mut row_anchor: Option<(u32, [f32; 3])> = None;

					for j in 0..=res_v {
						let t = if res_v == 0 { 0.0 } else { j as f32 / res_v as f32 };
						let v_world = band.v0 + (band.v1 - band.v0) * t;
						let v_uv = map_v_uv(v_world);
						let sample = &samples_slice[i * stride + j];
						let vec3(position) = sample.pos;
						let rgb3(color) = sample.col;
						let bw = sample.biome_weight;

						let mut deduplicated_id: Option<u32> = None;

						// Seam reuse from previous band when uncreased and coincident.
						if j == 0 && can_stitch_prev {
							if let (Some(prev_ids), Some(prev_pts)) =
								(prev_end_row.as_ref(), prev_end_pos.as_ref())
							{
								if dist_sq(position, prev_pts[i]) < eps_sq {
									deduplicated_id = Some(prev_ids[i]);
								}
							}
						}

						// Wrap u=res_u back to u=0 when u_closed and untextured.
						if deduplicated_id.is_none() && band.u_closed && i == res_u && tex_res == 0 {
							let seam_id = grid_idx[0][j];
							let seam_pt = positions[seam_id as usize];
							if dist_sq(position, seam_pt) < eps_sq {
								deduplicated_id = Some(seam_id);
							}
						}

						// Collapsed edge along v at fixed u (e.g. apex tip or pole).
						if deduplicated_id.is_none() {
							if let Some((anchor_id, anchor_pt)) = row_anchor {
								if dist_sq(position, anchor_pt) < eps_sq {
									deduplicated_id = Some(anchor_id);
								}
							}
						}

						let v_id = match deduplicated_id {
							Some(id) => {
								if row_anchor.is_none() {
									row_anchor = Some((id, position));
								}
								id
							},
							None => {
								let new_id = positions.len() as u32;
								positions.push(position);
								vertex_tangent_basis.push(compute_basis(i, j));
								explicit_tangents.push(sample.tangent.as_ref().map(|vec3(tg)| *tg));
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
										vert_weights
											.resize(positions.len() - 1, [1.0, 0.0, 0.0, 0.0]);
									}
									vert_joints.push(js);
									vert_weights.push(ws);
								} else if has_skin {
									vert_joints.push([0, 0, 0, 0]);
									vert_weights.push([1.0, 0.0, 0.0, 0.0]);
								}
								if let Some(raw_sdf) = sample.hole_sdf {
									if !has_hole_sdf {
										has_hole_sdf = true;
										hole_sdf_values.resize(positions.len() - 1, 1.0);
									}
									let sdf_val = if raw_sdf.is_finite() { raw_sdf } else { 1.0 };
									hole_sdf_values.push(sdf_val);
								} else if has_hole_sdf {
									hole_sdf_values.push(1.0);
								}
								uvs.push([u, v_uv]);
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

					end_row.push(grid_idx[i][res_v]);
					end_pos.push(grid_pos(i, res_v));
				}

				// Triangulate band cells using shortest-diagonal split and fan collapse,
				// clipping triangles against hole_sdf == 0 when present.
				let mut tris: Vec<[(u32, f32, f32); 3]> = Vec::with_capacity(res_u * res_v * 2);
				for i in 0..res_u {
					let u0 = if res_u == 0 { 0.0 } else { i as f32 / res_u as f32 };
					let u1 = if res_u == 0 { 0.0 } else { (i + 1) as f32 / res_u as f32 };
					for j in 0..res_v {
						let t0 = if res_v == 0 { 0.0 } else { j as f32 / res_v as f32 };
						let t1 = if res_v == 0 { 0.0 } else { (j + 1) as f32 / res_v as f32 };
						let v00 = grid_idx[i][j];
						let v10 = grid_idx[i + 1][j];
						let v11 = grid_idx[i + 1][j + 1];
						let v01 = grid_idx[i][j + 1];

						let c00 = (v00, u0, t0);
						let c10 = (v10, u1, t0);
						let c11 = (v11, u1, t1);
						let c01 = (v01, u0, t1);

						if v10 == v11 {
							tris.push([c00, c10, c01]);
							continue;
						}

						if v00 == v01 {
							tris.push([c00, c10, c11]);
							continue;
						}

						let p00 = positions[v00 as usize];
						let p10 = positions[v10 as usize];
						let p11 = positions[v11 as usize];
						let p01 = positions[v01 as usize];

						if dist_sq(p00, p11) <= dist_sq(p10, p01) {
							tris.push([c00, c10, c11]);
							tris.push([c00, c11, c01]);
						} else {
							tris.push([c00, c10, c01]);
							tris.push([c10, c11, c01]);
						}
					}
				}

				if !has_hole_sdf {
					for [c0, c1, c2] in tris {
						if c0.0 != c1.0 && c1.0 != c2.0 && c0.0 != c2.0 {
							indices.push([c0.0, c1.0, c2.0]);
						}
					}
				} else {
					let mut clip_tri_calls: Vec<(u32, u32, u32, f32, f32, f32, f32, f32, f32, u8)> =
						Vec::new();
					for [c0, c1, c2] in tris {
						if c0.0 == c1.0 || c1.0 == c2.0 || c0.0 == c2.0 {
							continue;
						}
						let in0 = hole_sdf_values[c0.0 as usize] < 0.0;
						let in1 = hole_sdf_values[c1.0 as usize] < 0.0;
						let in2 = hole_sdf_values[c2.0 as usize] < 0.0;
						let kept = (!in0 as u8) + (!in1 as u8) + (!in2 as u8);
						match kept {
							3 => indices.push([c0.0, c1.0, c2.0]),
							0 => {},
							1 => {
								let (k0, k1, k2) = if !in0 {
									(c0, c1, c2)
								} else if !in1 {
									(c1, c2, c0)
								} else {
									(c2, c0, c1)
								};
								clip_tri_calls.push((
									k0.0, k1.0, k2.0, k0.1, k0.2, k1.1, k1.2, k2.1, k2.2, 1,
								));
							},
							2 => {
								let (k0, k1, k2) = if in2 {
									(c0, c1, c2)
								} else if in0 {
									(c1, c2, c0)
								} else {
									(c2, c0, c1)
								};
								clip_tri_calls.push((
									k0.0, k1.0, k2.0, k0.1, k0.2, k1.1, k1.2, k2.1, k2.2, 2,
								));
							},
							_ => unreachable!(),
						}
					}

					let mut cut_edge = |env: &mut Environment<'t>,
					                    a: (u32, f32, f32),
					                    b: (u32, f32, f32)|
					 -> Result<'t, u32> {
						let (va, ua, ta) = a;
						let (vb, ub, tb) = b;
						let key = if va < vb { (va, vb) } else { (vb, va) };
						if let Some(&cached) = edge_cut_cache.get(&key) {
							return Ok(cached);
						}
						let sa = hole_sdf_values[va as usize];
						let sb = hole_sdf_values[vb as usize];
						let denom = sa - sb;
						let alpha = if denom.abs() > 1e-12 {
							(sa / denom).clamp(0.0, 1.0)
						} else {
							0.5
						};
						if !alpha.is_finite() {
							return Ok(if sa >= 0.0 { va } else { vb });
						}
						if alpha <= 1e-6 {
							return Ok(va);
						}
						if alpha >= 1.0 - 1e-6 {
							return Ok(vb);
						}
						let u_cut = ua + (ub - ua) * alpha;
						let t_cut = ta + (tb - ta) * alpha;
						let sample = match &band.jit {
							Some(jit) => jit.eval(u_cut, t_cut),
							None => eval_field_interp(env, &band.field, u_cut, t_cut, span)?,
						};
						let new_id = positions.len() as u32;
						positions.push(sample.pos.0);
						let ba = vertex_tangent_basis[va as usize];
						let bb = vertex_tangent_basis[vb as usize];
						vertex_tangent_basis
							.push((lerp3(ba.0, bb.0, alpha), lerp3(ba.1, bb.1, alpha)));
						explicit_tangents.push(sample.tangent.as_ref().map(|vec3(tg)| *tg));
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
							let n = lerp3(normals[va as usize], normals[vb as usize], alpha);
							let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
							normals.push(if len > 1e-8 {
								[n[0] / len, n[1] / len, n[2] / len]
							} else {
								[0.0, 1.0, 0.0]
							});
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
							let src = if alpha < 0.5 { va } else { vb } as usize;
							vert_joints.push(vert_joints[src]);
							vert_weights.push(vert_weights[src]);
						}
						hole_sdf_values.push(0.0);
						let uv_a = uvs[va as usize];
						let uv_b = uvs[vb as usize];
						uvs.push([
							uv_a[0] + (uv_b[0] - uv_a[0]) * alpha,
							uv_a[1] + (uv_b[1] - uv_a[1]) * alpha,
						]);
						if tex_res == 0 {
							colors.push(sample.col.0);
							if let Some(w) = sample.biome_weight {
								if !has_biome_weight {
									has_biome_weight = true;
									biome_weights.resize(positions.len() - 1, 0.0);
								}
								biome_weights.push(w.clamp(0.0, 1.0));
							} else if has_biome_weight {
								let wa = biome_weights[va as usize];
								let wb = biome_weights[vb as usize];
								biome_weights.push(wa + (wb - wa) * alpha);
							}
						}
						edge_cut_cache.insert(key, new_id);
						Ok(new_id)
					};

					let mut quads_to_split: Vec<(u32, u32, u32, u32)> = Vec::new();
					for (k0v, k1v, k2v, k0u, k0t, k1u, k1t, k2u, k2t, kept) in clip_tri_calls {
						let k0 = (k0v, k0u, k0t);
						let k1 = (k1v, k1u, k1t);
						let k2 = (k2v, k2u, k2t);
						if kept == 1 {
							let m01 = cut_edge(env, k0, k1)?;
							let m02 = cut_edge(env, k0, k2)?;
							if k0.0 != m01 && m01 != m02 && k0.0 != m02 {
								indices.push([k0.0, m01, m02]);
								cut_segments.push((m01, m02));
							}
						} else {
							let m12 = cut_edge(env, k1, k2)?;
							let m20 = cut_edge(env, k2, k0)?;
							if m12 != m20 {
								cut_segments.push((m12, m20));
							}
							quads_to_split.push((k0.0, k1.0, m12, m20));
						}
					}
					for (v0, v1, m12, m20) in quads_to_split {
						let p0 = positions[v0 as usize];
						let p1 = positions[v1 as usize];
						let pm12 = positions[m12 as usize];
						let pm20 = positions[m20 as usize];
						if dist_sq(p0, pm12) <= dist_sq(p1, pm20) {
							if v0 != v1 && v1 != m12 && v0 != m12 {
								indices.push([v0, v1, m12]);
							}
							if v0 != m12 && m12 != m20 && v0 != m20 {
								indices.push([v0, m12, m20]);
							}
						} else {
							if v0 != v1 && v1 != m20 && v0 != m20 {
								indices.push([v0, v1, m20]);
							}
							if v1 != m12 && m12 != m20 && v1 != m20 {
								indices.push([v1, m12, m20]);
							}
						}
					}
				}

				prev_end_row = Some(end_row);
				prev_end_pos = Some(end_pos);
				prev_end_v = band.v1;

				let zone_end_tri = indices.len();
				if zone_end_tri > zone_start_tri
					&& let Some(ref zone_name) = band.zone
				{
					if let Some(existing) = zones.iter_mut().find(|z| z.name == *zone_name) {
						if let Some(last) = existing.ranges.last_mut()
							&& last[1] == zone_start_tri
						{
							last[1] = zone_end_tri;
						} else {
							existing.ranges.push([zone_start_tri, zone_end_tri]);
						}
					} else {
						zones.push(crate::surface::ZoneRange {
							name: zone_name.clone(),
							ranges: vec![[zone_start_tri, zone_end_tri]],
						});
					}
				}
			}

			// Warn if explicit `field` normals disagree with triangle winding (e.g. flipped (u, t) order).
			if has_normal && normals.len() == positions.len() && !indices.is_empty() {
				let mut valid_tris = 0usize;
				let mut inverted_tris = 0usize;
				for &[i0, i1, i2] in &indices {
					let (p0, p1, p2) = (positions[i0 as usize], positions[i1 as usize], positions[i2 as usize]);
					let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
					let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
					let face_n = [
						e1[1] * e2[2] - e1[2] * e2[1],
						e1[2] * e2[0] - e1[0] * e2[2],
						e1[0] * e2[1] - e1[1] * e2[0],
					];
					let face_len_sq = dot_vec(face_n, face_n);
					if face_len_sq < 1e-16 {
						continue;
					}
					let (n0, n1, n2) = (normals[i0 as usize], normals[i1 as usize], normals[i2 as usize]);
					let avg_n = [n0[0] + n1[0] + n2[0], n0[1] + n1[1] + n2[1], n0[2] + n1[2] + n2[2]];
					if dot_vec(avg_n, avg_n) < 1e-12 {
						continue;
					}
					valid_tris += 1;
					if dot_vec(face_n, avg_n) < 0.0 {
						inverted_tris += 1;
					}
				}
				if valid_tris > 0 && inverted_tris * 2 > valid_tris {
					eprintln!(
						"warning: bandmesh has {:.0}% ({}/{}) triangles whose winding normal opposes the explicit field normal; check (u, t) parameterization order",
						(inverted_tris as f64 * 100.0) / valid_tris as f64,
						inverted_tris,
						valid_tris,
					);
				}
			}

			// Compute per-vertex tangents orthogonalized against normal.
			let tangent_normals = if has_normal && normals.len() == positions.len() {
				normals.clone()
			} else {
				Surface::compute_smooth_normals(&positions, &indices)
			};
			let mut tangents: Vec<[f32; 4]> = Vec::with_capacity(positions.len());
			for vertex_index in 0..positions.len() {
				let (dp_du, dp_dv) = vertex_tangent_basis[vertex_index];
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

			let loop_values = build_clipped_loop_values(
				&cut_segments,
				&positions,
				&tangent_normals,
				&uvs,
			);

			let surface = if tex_res > 0 {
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

				let band_ranges: Vec<(f32, f32)> = bands.iter().map(|b| (b.v0, b.v1)).collect();
				let pick_band = |v_world: f32| -> (usize, f32) {
					for (idx, &(v0, v1)) in band_ranges.iter().enumerate() {
						let lo = v0.min(v1);
						let hi = v0.max(v1);
						if v_world >= lo && v_world <= hi {
							let dv = v1 - v0;
							let t = if dv.abs() > 1e-8 {
								((v_world - v0) / dv).clamp(0.0, 1.0)
							} else {
								0.0
							};
							return (idx, t);
						}
					}
					let mut best_idx = 0usize;
					let mut best_dist = f32::INFINITY;
					let mut best_t = 0.0f32;
					for (idx, &(v0, v1)) in band_ranges.iter().enumerate() {
						let lo = v0.min(v1);
						let hi = v0.max(v1);
						let d = if v_world < lo { lo - v_world } else { v_world - hi };
						if d < best_dist {
							best_dist = d;
							best_idx = idx;
							let dv = v1 - v0;
							best_t = if dv.abs() > 1e-8 {
								((v_world - v0) / dv).clamp(0.0, 1.0)
							} else {
								0.0
							};
						}
					}
					(best_idx, best_t)
				};

				let jit_refs: Option<Vec<&BandmeshJit>> = bands.iter().map(|b| b.jit.as_ref()).collect();
				let tex_samples: Option<Vec<EvalSample>> = jit_refs.map(|jits| {
					use rayon::prelude::*;
					(0..texel_count)
						.into_par_iter()
						.map(|idx| {
							let py = idx / tex_res;
							let px = idx % tex_res;
							let u = (px as f32 + 0.5) / tex_res as f32;
							let v_world = v_min + ((py as f32 + 0.5) / tex_res as f32) * v_span;
							let (b_idx, t) = pick_band(v_world);
							jits[b_idx].eval(u, t)
						})
						.collect()
				});

				for py in 0..tex_res {
					let v_world = v_min + ((py as f32 + 0.5) / tex_res as f32) * v_span;
					let (b_idx, t) = pick_band(v_world);
					for px in 0..tex_res {
						let u = (px as f32 + 0.5) / tex_res as f32;
						let idx = py * tex_res + px;
						let sample = match &tex_samples {
							Some(samples) => &samples[idx],
							None => match &bands[b_idx].jit {
								Some(jit) => &jit.eval(u, t),
								None => &eval_field_interp(env, &bands[b_idx].field, u, t, span)?,
							},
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
									mr_buf[k * 3 + 1] = 153;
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
							let dh_du = (bump_buf[py * tex_res + x1] - bump_buf[py * tex_res + x0])
								* (scale * 2.0 / dx_span);
							let dh_dv = (bump_buf[y1 * tex_res + px] - bump_buf[y0 * tex_res + px])
								* (scale * 2.0 / dy_span);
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
					emissive_rgb: None,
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
				surf.submeshes[0].zones = zones;
				surf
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
				surf.submeshes[0].zones = zones;
				surf
			};

			Ok(Value::Record(Rc::new(vec![
				("surface", Value::Surface(Rc::new(surface))),
				("loops", loop_values),
			])))
		},
	);

	/// Extracts ordered open-edge boundary loops from any `Surface` (such as a `bandmesh` sheet before `solidify`, a trimmed patch, or a shell). Returns `[Loop]` where each `Loop` is `(points: [(position, normal, uv)], closed)` ordered with consistent triangle-induced winding, ready for `sweep_rail` or rivet/trim placement.
	let boundary_loops_ret = Type::anonymous(TypeKind::List(Box::new(nospan(loop_type()))));
	register(
		env,
		"boundary_loops",
		vec![Parameter {
			name: nospan("surface"),
			ty: nospan(Rc::<Surface>::expected_type()),
			default: None,
		}],
		boundary_loops_ret,
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let mut all_loops: Vec<Value<'t>> = Vec::new();
			for sm in &surface.submeshes {
				let n_verts = sm.positions.len();
				if n_verts == 0 || sm.indices.is_empty() {
					continue;
				}
				let mut edge_counts: std::collections::HashMap<(u32, u32), (usize, (u32, u32))> =
					std::collections::HashMap::new();
				for tri in &sm.indices {
					for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
						let key = if a < b { (a, b) } else { (b, a) };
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
				if boundary_edges.is_empty() {
					continue;
				}
				let normals: Vec<[f32; 3]> = if sm.normals.len() == n_verts {
					sm.normals.clone()
				} else {
					let mut acc = vec![[0.0f32; 3]; n_verts];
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
						let fnrm = [
							e1[1] * e2[2] - e1[2] * e2[1],
							e1[2] * e2[0] - e1[0] * e2[2],
							e1[0] * e2[1] - e1[1] * e2[0],
						];
						for idx in [i0, i1, i2] {
							acc[idx][0] += fnrm[0];
							acc[idx][1] += fnrm[1];
							acc[idx][2] += fnrm[2];
						}
					}
					acc.into_iter()
						.map(|n| {
							let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
							if len > 1e-8 { [n[0] / len, n[1] / len, n[2] / len] } else { [0.0, 1.0, 0.0] }
						})
						.collect()
				};
				let uvs: Vec<[f32; 2]> = if sm.uvs.len() == n_verts {
					sm.uvs.clone()
				} else {
					vec![[0.0, 0.0]; n_verts]
				};
				if let Value::List(loops) = build_clipped_loop_values(&boundary_edges, &sm.positions, &normals, &uvs) {
					all_loops.extend(loops.iter().cloned());
				}
			}
			Ok(Value::List(Rc::new(all_loops)))
		},
	);

	/// Offsets each point of a `Loop` inward along the tangent-plane binormal `cross(normal, tangent)` by `distance` (negative values offset outward). Preserves `normal`, `uv`, and `closed`. For loops returned by `bandmesh` or `boundary_loops` with consistent CCW triangle-induced winding, positive `distance` moves toward the patch interior—useful for inset rivets, double-line piping, or trim grooves.
	register(
		env,
		"inset_loop",
		vec![
			Parameter {
				name: nospan("loop"),
				ty: nospan(loop_type()),
				default: None,
			},
			Parameter {
				name: nospan("distance"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
		],
		loop_type(),
		|_, args: &mut Args| {
			let lp = args.get::<Value>("loop")?;
			let distance = args.get::<f32>("distance")?;
			let span = args.call_span;
			let fields = match &lp {
				Value::Record(f) => f.as_ref(),
				other => {
					return Err(TypeError::Mismatch {
						expected: nospan(loop_type()),
						actual: Spanned::new(other.type_of(), span),
					});
				},
			};
			let closed = extract::<bool>(fields, "closed", span)?;
			let points_val = match fields.iter().find(|(k, _)| *k == "points").map(|(_, v)| v) {
				Some(Value::List(items)) => items,
				_ => {
					return Err(TypeError::Mismatch {
						expected: nospan(loop_type()),
						actual: Spanned::new(lp.type_of(), span),
					});
				},
			};
			let mut positions: Vec<[f32; 3]> = Vec::with_capacity(points_val.len());
			let mut normals: Vec<[f32; 3]> = Vec::with_capacity(points_val.len());
			let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(points_val.len());
			for item in points_val.iter() {
				let pf = match item {
					Value::Record(f) => f.as_ref(),
					other => {
						return Err(TypeError::Mismatch {
							expected: nospan(loop_point_type()),
							actual: Spanned::new(other.type_of(), span),
						});
					},
				};
				let pos: vec3 = extract(pf, "position", span)?;
				let nrm: vec3 = extract(pf, "normal", span)?;
				let uv_val = match pf.iter().find(|(k, _)| *k == "uv").map(|(_, v)| v) {
					Some(Value::Record(uvf)) => [
						extract::<f32>(uvf, "u", span)?,
						extract::<f32>(uvf, "v", span)?,
					],
					_ => [0.0, 0.0],
				};
				positions.push(pos.0);
				normals.push(nrm.0);
				uvs.push(uv_val);
			}
			let count = positions.len();
			let norm3 = |v: [f32; 3]| -> [f32; 3] {
				let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
				if l > 1e-8 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 1.0, 0.0] }
			};
			let mut out_points: Vec<Value<'t>> = Vec::with_capacity(count);
			for i in 0..count {
				let prev = if i > 0 { i - 1 } else if closed { count - 1 } else { 0 };
				let next = if i + 1 < count { i + 1 } else if closed { 0 } else { count - 1 };
				let tangent = [
					positions[next][0] - positions[prev][0],
					positions[next][1] - positions[prev][1],
					positions[next][2] - positions[prev][2],
				];
				let t = norm3(tangent);
				let n = norm3(normals[i]);
				let inward = norm3([
					n[1] * t[2] - n[2] * t[1],
					n[2] * t[0] - n[0] * t[2],
					n[0] * t[1] - n[1] * t[0],
				]);
				let p = positions[i];
				let np = [
					p[0] + inward[0] * distance,
					p[1] + inward[1] * distance,
					p[2] + inward[2] * distance,
				];
				out_points.push(Value::Record(Rc::new(vec![
					(
						"position",
						Value::Record(Rc::new(vec![
							("x", Value::Float(np[0])),
							("y", Value::Float(np[1])),
							("z", Value::Float(np[2])),
						])),
					),
					(
						"normal",
						Value::Record(Rc::new(vec![
							("x", Value::Float(normals[i][0])),
							("y", Value::Float(normals[i][1])),
							("z", Value::Float(normals[i][2])),
						])),
					),
					(
						"uv",
						Value::Record(Rc::new(vec![
							("u", Value::Float(uvs[i][0])),
							("v", Value::Float(uvs[i][1])),
						])),
					),
				])));
			}
			Ok(Value::Record(Rc::new(vec![
				("points", Value::List(Rc::new(out_points))),
				("closed", Value::Bool(closed)),
			])))
		},
	);

	/// Projects each point of a `Loop` onto the closest triangle of `target` within `max_dist`, optionally restricted to a named `part`, lifting the hit position along its normal by `offset`. Unmatched points are left unchanged. Preserves `uv` and `closed`—useful for seating trim rails, straps, or rivet loops flush onto curved armor plates.
	register(
		env,
		"project_loop",
		vec![
			Parameter {
				name: nospan("loop"),
				ty: nospan(loop_type()),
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
				default: Some(nospan(crate::ast::Expr::Float(0.1))),
			},
			Parameter {
				name: nospan("part"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String(String::new()))),
			},
		],
		loop_type(),
		|_, args: &mut Args| {
			let lp = args.get::<Value>("loop")?;
			let target = args.get::<Rc<Surface>>("target")?;
			let offset = args.get_or::<f32>("offset", 0.0)?;
			let max_dist = args.get_or::<f32>("max_dist", 0.1)?;
			let part = args.get_or::<String>("part", String::new())?;
			let part_filter = if part.is_empty() { None } else { Some(part.as_str()) };
			let span = args.call_span;
			let fields = match &lp {
				Value::Record(f) => f.as_ref(),
				other => {
					return Err(TypeError::Mismatch {
						expected: nospan(loop_type()),
						actual: Spanned::new(other.type_of(), span),
					});
				},
			};
			let closed = extract::<bool>(fields, "closed", span)?;
			let points_val = match fields.iter().find(|(k, _)| *k == "points").map(|(_, v)| v) {
				Some(Value::List(items)) => items,
				_ => {
					return Err(TypeError::Mismatch {
						expected: nospan(loop_type()),
						actual: Spanned::new(lp.type_of(), span),
					});
				},
			};
			let mut out_points: Vec<Value<'t>> = Vec::with_capacity(points_val.len());
			for item in points_val.iter() {
				let pf = match item {
					Value::Record(f) => f.as_ref(),
					other => {
						return Err(TypeError::Mismatch {
							expected: nospan(loop_point_type()),
							actual: Spanned::new(other.type_of(), span),
						});
					},
				};
				let pos: vec3 = extract(pf, "position", span)?;
				let nrm: vec3 = extract(pf, "normal", span)?;
				let uv_val = match pf.iter().find(|(k, _)| *k == "uv").map(|(_, v)| v) {
					Some(Value::Record(uvf)) => [
						extract::<f32>(uvf, "u", span)?,
						extract::<f32>(uvf, "v", span)?,
					],
					_ => [0.0, 0.0],
				};
				let (out_pos, out_nrm) = if let Some(hit) = target.closest_point(pos.0, max_dist, part_filter) {
					let n = hit.normal;
					(
						[
							hit.position[0] + n[0] * offset,
							hit.position[1] + n[1] * offset,
							hit.position[2] + n[2] * offset,
						],
						n,
					)
				} else {
					(pos.0, nrm.0)
				};
				out_points.push(Value::Record(Rc::new(vec![
					(
						"position",
						Value::Record(Rc::new(vec![
							("x", Value::Float(out_pos[0])),
							("y", Value::Float(out_pos[1])),
							("z", Value::Float(out_pos[2])),
						])),
					),
					(
						"normal",
						Value::Record(Rc::new(vec![
							("x", Value::Float(out_nrm[0])),
							("y", Value::Float(out_nrm[1])),
							("z", Value::Float(out_nrm[2])),
						])),
					),
					(
						"uv",
						Value::Record(Rc::new(vec![
							("u", Value::Float(uv_val[0])),
							("v", Value::Float(uv_val[1])),
						])),
					),
				])));
			}
			Ok(Value::Record(Rc::new(vec![
				("points", Value::List(Rc::new(out_points))),
				("closed", Value::Bool(closed)),
			])))
		},
	);
}

fn build_clipped_loop_values<'t>(
	cut_segments: &[(u32, u32)],
	positions: &[[f32; 3]],
	normals: &[[f32; 3]],
	uvs: &[[f32; 2]],
) -> Value<'t> {
	if cut_segments.is_empty() {
		return Value::List(Rc::new(Vec::new()));
	}

	let mut outgoing: std::collections::HashMap<u32, Vec<usize>> =
		std::collections::HashMap::new();
	let mut in_degree: std::collections::HashMap<u32, usize> =
		std::collections::HashMap::new();
	let mut out_degree: std::collections::HashMap<u32, usize> =
		std::collections::HashMap::new();

	for (segment_index, &(start, end)) in cut_segments.iter().enumerate() {
		if start == end {
			continue;
		}
		outgoing.entry(start).or_default().push(segment_index);
		*out_degree.entry(start).or_insert(0) += 1;
		*in_degree.entry(end).or_insert(0) += 1;
	}

	let mut used = vec![false; cut_segments.len()];
	let mut loops: Vec<(Vec<u32>, bool)> = Vec::new();

	let trace_from = |start_segment: usize,
	                  used: &mut [bool],
	                  outgoing: &std::collections::HashMap<u32, Vec<usize>>|
	 -> (Vec<u32>, bool) {
		used[start_segment] = true;
		let (start_vertex, mut current_vertex) = cut_segments[start_segment];
		let mut vertex_ids = vec![start_vertex];
		let mut closed = false;

		loop {
			if current_vertex == start_vertex {
				closed = true;
				break;
			}
			let next_segment = outgoing
				.get(&current_vertex)
				.and_then(|list| list.iter().copied().find(|&idx| !used[idx]));
			match next_segment {
				Some(idx) => {
					used[idx] = true;
					vertex_ids.push(current_vertex);
					current_vertex = cut_segments[idx].1;
				},
				None => {
					vertex_ids.push(current_vertex);
					break;
				},
			}
		}

		(vertex_ids, closed)
	};

	// First pass: start open chains at unmatched start vertices (out_degree > in_degree).
	for segment_index in 0..cut_segments.len() {
		if used[segment_index] {
			continue;
		}
		let (start, end) = cut_segments[segment_index];
		if start == end {
			used[segment_index] = true;
			continue;
		}
		let out_deg = out_degree.get(&start).copied().unwrap_or(0);
		let in_deg = in_degree.get(&start).copied().unwrap_or(0);
		if out_deg > in_deg {
			loops.push(trace_from(segment_index, &mut used, &outgoing));
		}
	}

	// Second pass: remaining segments form closed loops (or fallback chains).
	for segment_index in 0..cut_segments.len() {
		if used[segment_index] {
			continue;
		}
		let (start, end) = cut_segments[segment_index];
		if start == end {
			used[segment_index] = true;
			continue;
		}
		loops.push(trace_from(segment_index, &mut used, &outgoing));
	}

	let to_vec3 = |v: [f32; 3]| {
		Value::Record(Rc::new(vec![
			("x", Value::Float(v[0])),
			("y", Value::Float(v[1])),
			("z", Value::Float(v[2])),
		]))
	};
	let to_uv = |uv: [f32; 2]| {
		Value::Record(Rc::new(vec![
			("u", Value::Float(uv[0])),
			("v", Value::Float(uv[1])),
		]))
	};

	let list_values: Vec<Value<'t>> = loops
		.into_iter()
		.map(|(vertex_ids, closed)| {
			let points: Vec<Value<'t>> = vertex_ids
				.into_iter()
				.map(|vertex_id| {
					let index = vertex_id as usize;
					Value::Record(Rc::new(vec![
						("position", to_vec3(positions[index])),
						("normal", to_vec3(normals[index])),
						("uv", to_uv(uvs[index])),
					]))
				})
				.collect();
			Value::Record(Rc::new(vec![
				("points", Value::List(Rc::new(points))),
				("closed", Value::Bool(closed)),
			]))
		})
		.collect();

	Value::List(Rc::new(list_values))
}

use std::rc::Rc;
use crate::{
	eval::{
		Value, extract, Environment, FromValue, Result,
		args::get,
		Span, TypeError,
		builtins::{register_core_builtins, register_with_named_args as register, Args},
	},
	ast::{
		Type, TypeKind,
		span::{Spanned, nospan},
		Parameter,
	},
};
use super::{
	frame::Frame,
	spline::Spline,
	surface::{AlphaMode, Surface},
};

// fixme: glam?
#[allow(non_camel_case_types)]
pub struct vec3(pub [f32; 3]);
impl<'t> FromValue<'t> for vec3 {
	fn expected_type() -> Type<'t> {
		Type {
			kind: TypeKind::Record(vec![
				("x", nospan(Type::anonymous(TypeKind::Float))),
				("y", nospan(Type::anonymous(TypeKind::Float))),
				("z", nospan(Type::anonymous(TypeKind::Float))),
			]),
			alias: Some("vec3"),
		}
	}
	fn from_value(value: &Value<'t>, span: Span) -> Result<'t, vec3> {
		match value {
			Value::Record(vec) if ["x", "y", "z"].iter().all(|k| get(vec, k).is_some()) => {
				Ok(vec3([extract(vec, "x", span)?, extract(vec, "y", span)?, extract(vec, "z", span)?]))
			},
			other => Err(TypeError::Mismatch {
				expected: nospan(vec3::expected_type()),
				actual: Spanned {
					inner: other.type_of(),
					span,
				},
			}),
		}
	}
}

#[allow(non_camel_case_types)]
pub struct rgb3([f32; 3]);
impl<'t> FromValue<'t> for rgb3 {
	fn expected_type() -> Type<'t> {
		Type {
			kind: TypeKind::Record(vec![
				("r", nospan(Type::anonymous(TypeKind::Float))),
				("g", nospan(Type::anonymous(TypeKind::Float))),
				("b", nospan(Type::anonymous(TypeKind::Float))),
			]),
			alias: Some("rgb3"),
		}
	}
	fn from_value(value: &Value<'t>, span: Span) -> Result<'t, rgb3> {
		match value {
			Value::Record(vec) if ["r", "g", "b"].iter().all(|k| get(vec, k).is_some()) => {
				Ok(rgb3([extract(vec, "r", span)?, extract(vec, "g", span)?, extract(vec, "b", span)?]))
			},
			other => Err(TypeError::Mismatch {
				expected: Spanned {
					inner: Type {
						kind: TypeKind::Record(vec![
							("r", Spanned {
								inner: Type::anonymous(TypeKind::Float),
								span: Span::default(),
							}),
							("g", Spanned {
								inner: Type::anonymous(TypeKind::Float),
								span: Span::default(),
							}),
							("b", Spanned {
								inner: Type::anonymous(TypeKind::Float),
								span: Span::default(),
							}),
						]),
						alias: Some("rgb3"),
					},
					span: Span::<usize>::default(),
				},
				actual: Spanned {
					inner: other.type_of(),
					span,
				},
			}),
		}
	}
}

/// Spatial-hash mixing used by `rand`/`hash`/Worley noise (module level so
/// the JIT extern helpers below can share it).
mod docs;
mod gridmesh;
mod noise;
mod sdf;
#[cfg(test)]
mod tests;

pub use docs::format_builtins_markdown;
pub use noise::{ulam_float_to_int, ulam_noise, ulam_worley, worley_core};
pub use sdf::ulam_sdf_capsule_chain;

pub fn register_std_builtins<'t>(env: &mut Environment<'t>) {
	register_core_builtins(env);
	noise::register_noise(env);

	// --- Surface operations ---
	register(
		env,
		"place",
		vec![
			Parameter {
				name: nospan("model"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("on"),
				ty: nospan(Frame::expected_type()),
				default: None,
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			Ok(Value::Surface(Rc::new(
				args.get::<Rc<Surface>>("model")?.transformed(&args.get::<Frame>("on")?.to_mat4()),
			)))
		},
	);

	register(
		env,
		"spline",
		vec![Parameter {
			name: nospan("points"),
			ty: nospan(Vec::<vec3>::expected_type()),
			default: None,
		}],
		Rc::<Spline>::expected_type(),
		|_, args: &mut Args| {
			Ok(Value::Spline(Rc::new(Spline(
				args.get::<Vec<_>>("points")?.into_iter().map(|vec3(p)| p).collect(),
			))))
		},
	);

	register(
		env,
		"eval_tangent_frame",
		vec![
			Parameter {
				name: nospan("spline"),
				ty: nospan(Rc::<Spline>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("t"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
		],
		Frame::expected_type(),
		|_, args: &mut Args| {
			let f = args.get::<Rc<Spline>>("spline")?.eval_tangent_frame(args.get("t")?);
			Ok(f.to_value())
		},
	);

	register(
		env,
		"material",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("roughness"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.6))),
			},
			Parameter {
				name: nospan("metallic"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("name"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String(String::new()))),
			},
			Parameter {
				name: nospan("alpha_cutoff"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(-1.0))),
			},
			Parameter {
				name: nospan("alpha_mode"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String(String::new()))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let roughness = args.get_or::<f32>("roughness", 0.6)?;
			let metallic = args.get_or::<f32>("metallic", 0.0)?;
			let raw_name = args.get_or::<String>("name", String::new())?;
			let name = (!raw_name.is_empty()).then_some(raw_name);
			let raw_cutoff = args.get_or::<f32>("alpha_cutoff", -1.0)?;
			let alpha_cutoff = (raw_cutoff >= 0.0).then_some(raw_cutoff);
			let raw_mode = args.get_or::<String>("alpha_mode", String::new())?;
			let alpha_mode = if raw_mode.is_empty() {
				None
			} else {
				match raw_mode.to_ascii_lowercase().as_str() {
					"opaque" => Some(AlphaMode::Opaque),
					"mask" => Some(AlphaMode::Mask),
					"blend" => Some(AlphaMode::Blend),
					_ => {
						return Err(TypeError::Mismatch {
							expected: Spanned::new(
								Type {
									kind: TypeKind::String,
									alias: Some("alpha_mode (\"opaque\" | \"mask\" | \"blend\")"),
								},
								args.call_span,
							),
							actual: Spanned::new(Type::anonymous(TypeKind::String), args.call_span),
						});
					},
				}
			};
			Ok(Value::Surface(Rc::new(surface.with_material(
				roughness,
				metallic,
				name,
				alpha_cutoff,
				alpha_mode,
			))))
		},
	);

	register(
		env,
		"eval_frame",
		vec![
			Parameter {
				name: nospan("spline"),
				ty: nospan(Rc::<Spline>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("t"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
		],
		Frame::expected_type(),
		|_, args: &mut Args| {
			let spline = args.get::<Rc<Spline>>("spline")?;
			let t = args.get::<f32>("t")?;
			Ok(spline.eval_frame(t).to_value())
		},
	);

	register(
		env,
		"snap_to",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("point"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
		],
		Frame::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let vec3(point) = args.get::<vec3>("point")?;
			Ok(surface.snap_to(point).to_value())
		},
	);

	register(
		env,
		"blend_seam",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("base"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("radius"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(0.08))),
			},
			Parameter {
				name: nospan("flare"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(0.025))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let base = args.get::<Rc<Surface>>("base")?;
			let radius = args.get::<f32>("radius")?;
			let flare = args.get::<f32>("flare")?;
			Ok(Value::Surface(Rc::new(surface.blend_seam(&base, radius, flare))))
		},
	);

	register(
		env,
		"transfer_normals",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("base"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("weight"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(1.0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let base = args.get::<Rc<Surface>>("base")?;
			let weight = args.get_or::<f32>("weight", 1.0)?;
			Ok(Value::Surface(Rc::new(surface.transfer_normals(&base, weight))))
		},
	);

	register(
		env,
		"skin",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("joints"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(
					TypeKind::Record(vec![
						("name", nospan(Type::anonymous(TypeKind::String))),
						("parent", nospan(Type::anonymous(TypeKind::Integer))),
						("position", nospan(vec3::expected_type())),
						("radius", nospan(Type::anonymous(TypeKind::Float))),
					]),
				)))))),
				default: None,
			},
			Parameter {
				name: nospan("sharpness"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(4.0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let raw_joints = args.get::<Vec<Value>>("joints")?;
			let sharpness = args.get_or::<f32>("sharpness", 4.0)?;
			let mut joints = Vec::with_capacity(raw_joints.len());
			for item in &raw_joints {
				let Value::Record(fields) = item else {
					return Err(TypeError::Mismatch {
						expected: nospan(Type::anonymous(TypeKind::String)),
						actual: Spanned::new(item.type_of(), args.call_span),
					});
				};
				let name = extract::<String>(fields, "name", args.call_span)?;
				let parent = extract::<i64>(fields, "parent", args.call_span)? as i32;
				let vec3(position) = extract::<vec3>(fields, "position", args.call_span)?;
				let radius = extract::<f32>(fields, "radius", args.call_span)?;
				joints.push(crate::surface::JointDef {
					name,
					parent,
					position,
					radius,
				});
			}
			Ok(Value::Surface(Rc::new(surface.skin(&joints, sharpness))))
		},
	);

	register(
		env,
		"bounds",
		vec![Parameter {
			name: nospan("surface"),
			ty: nospan(Rc::<Surface>::expected_type()),
			default: None,
		}],
		Type::anonymous(TypeKind::Record(vec![
			("min", nospan(vec3::expected_type())),
			("max", nospan(vec3::expected_type())),
			("center", nospan(vec3::expected_type())),
			("size", nospan(vec3::expected_type())),
		])),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let (min, max) = surface.bounds();
			let center = [
				0.5 * (min[0] + max[0]),
				0.5 * (min[1] + max[1]),
				0.5 * (min[2] + max[2]),
			];
			let size = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
			let mk_v3 = |v: [f32; 3]| {
				Value::Record(Rc::new(vec![
					("x", Value::Float(v[0])),
					("y", Value::Float(v[1])),
					("z", Value::Float(v[2])),
				]))
			};
			Ok(Value::Record(Rc::new(vec![
				("min", mk_v3(min)),
				("max", mk_v3(max)),
				("center", mk_v3(center)),
				("size", mk_v3(size)),
			])))
		},
	);

	register(
		env,
		"combine",
		vec![Parameter {
			name: nospan("surfaces"),
			ty: nospan(Vec::<Rc<Surface>>::expected_type()),
			default: None,
		}],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let combined = Surface::combine(args.get::<Vec<Rc<Surface>>>("surfaces")?.iter().map(|v| v.as_ref()));
			//println!("Combined sub-meshes into {} vertices, {} triangles", combined.positions.len(), combined.indices.len());
			Ok(Value::Surface(Rc::new(combined)))
		},
	);

	gridmesh::register_gridmesh(env);
	sdf::register_sdf(env);
}

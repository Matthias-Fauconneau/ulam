use std::rc::Rc;
use crate::{
	eval::{
		Value, extract, Environment, EvaluatedArg, FromValue,
		TypeError,
		builtins::{register_with_named_args as register, Args},
	},
	ast::{
		Type, TypeKind,
		span::{Spanned, nospan},
		Parameter,
	},
};
use super::vec3;
use crate::surface::Surface;

#[allow(unused_doc_comments)] // `///` lines above `register(...)` are extracted by `docs.rs` for `ulam --builtins`.
pub(super) fn register_skinning<'t>(env: &mut Environment<'t>) {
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

	/// Assigns explicit per-vertex skin weights on `surface` for `joints` via
	/// `field(position, part, zone) -> [(joint: string, weight: float)]`.
	/// Keeps the top 4 positive weights normalized per vertex; returning an empty list
	/// falls back to automatic distance-based weighting using `sharpness`.
	register(
		env,
		"skin_weights",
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
				name: nospan("field"),
				ty: nospan(Type::anonymous(TypeKind::Any)),
				default: None,
			},
			Parameter {
				name: nospan("sharpness"),
				ty: nospan(Type::anonymous(TypeKind::Float)),
				default: Some(nospan(crate::Expr::Float(4.0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|evaluator, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let raw_joints = args.get::<Vec<Value>>("joints")?;
			let field_fn = args.get::<Value>("field")?;
			let sharpness = args.get_or::<f32>("sharpness", 4.0)?;
			let span = args.call_span;

			let mut joints = Vec::with_capacity(raw_joints.len());
			let mut joint_map = std::collections::HashMap::with_capacity(raw_joints.len());
			for (ji, item) in raw_joints.iter().enumerate() {
				let Value::Record(fields) = item else {
					return Err(TypeError::Mismatch {
						expected: nospan(Type::anonymous(TypeKind::String)),
						actual: Spanned::new(item.type_of(), span),
					});
				};
				let name = extract::<String>(fields, "name", span)?;
				let parent = extract::<i64>(fields, "parent", span)? as i32;
				let vec3(position) = extract::<vec3>(fields, "position", span)?;
				let radius = extract::<f32>(fields, "radius", span)?;
				joint_map.insert(name.clone(), ji as u16);
				joints.push(crate::surface::JointDef {
					name,
					parent,
					position,
					radius,
				});
			}

			let field_arity = match &field_fn {
				Value::Function { parameters, .. } => parameters.len(),
				Value::Builtin(b) => b.parameters.len(),
				_ => 3,
			};
			let make_vec3 = |v: [f32; 3]| {
				Value::Record(Rc::new(vec![
					("x", Value::Float(v[0])),
					("y", Value::Float(v[1])),
					("z", Value::Float(v[2])),
				]))
			};

			let out = surface.skin_with_weights(&joints, sharpness, |pos, part_name, zone_name| {
				let mut call_args = vec![EvaluatedArg {
					name: None,
					value: Spanned::new(make_vec3(pos), span),
					span,
				}];
				if field_arity >= 2 {
					call_args.push(EvaluatedArg {
						name: None,
						value: Spanned::new(Value::String(part_name.to_string()), span),
						span,
					});
				}
				if field_arity >= 3 {
					call_args.push(EvaluatedArg {
						name: None,
						value: Spanned::new(Value::String(zone_name.to_string()), span),
						span,
					});
				}
				let result = evaluator.invoke_callable(
					Spanned::new(field_fn.clone(), span),
					&call_args,
					span,
				)?;
				let Value::List(items) = result else {
					return Err(TypeError::Mismatch {
						expected: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
							Type::anonymous(TypeKind::Record(vec![
								("joint", nospan(Type::anonymous(TypeKind::String))),
								("weight", nospan(Type::anonymous(TypeKind::Float))),
							])),
						))))),
						actual: Spanned::new(result.type_of(), span),
					});
				};
				let mut entries = Vec::with_capacity(items.len());
				for item in items.iter() {
					let Value::Record(fields) = item else {
						return Err(TypeError::Mismatch {
							expected: nospan(Type::anonymous(TypeKind::Record(vec![
								("joint", nospan(Type::anonymous(TypeKind::String))),
								("weight", nospan(Type::anonymous(TypeKind::Float))),
							]))),
							actual: Spanned::new(item.type_of(), span),
						});
					};
					let joint_name = extract::<String>(fields, "joint", span)?;
					let weight = extract::<f32>(fields, "weight", span)?;
					if let Some(&idx) = joint_map.get(&joint_name) {
						entries.push((idx, weight));
					}
				}
				Ok(entries)
			})?;
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Applies joint pose overrides (intrinsic YXZ yaw/pitch/roll in degrees, matching
	/// `glbviewer --pose`) to every skin and scene-placement handle attached to `surface`.
	register(
		env,
		"pose",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("poses"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(
					TypeKind::Record(vec![
						("joint", nospan(Type::anonymous(TypeKind::String))),
						("yaw", nospan(Type::anonymous(TypeKind::Float))),
						("pitch", nospan(Type::anonymous(TypeKind::Float))),
					]),
				)))))),
				default: None,
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let raw_poses = args.get::<Vec<Value>>("poses")?;
			let mut poses = Vec::with_capacity(raw_poses.len());
			for item in &raw_poses {
				let Value::Record(fields) = item else {
					return Err(TypeError::Mismatch {
						expected: nospan(Type::anonymous(TypeKind::String)),
						actual: Spanned::new(item.type_of(), args.call_span),
					});
				};
				let joint = extract::<String>(fields, "joint", args.call_span)?;
				let yaw_deg = extract::<f32>(fields, "yaw", args.call_span)?;
				let pitch_deg = extract::<f32>(fields, "pitch", args.call_span)?;
				let roll_deg = fields
					.iter()
					.find(|(k, _)| *k == "roll")
					.map(|(_, v)| v.as_float(args.call_span))
					.transpose()?
					.unwrap_or(0.0);
				poses.push(crate::surface::JointPoseOverride {
					joint,
					yaw_deg,
					pitch_deg,
					roll_deg,
				});
			}
			Ok(Value::Surface(Rc::new(surface.with_pose(&poses))))
		},
	);

	/// Solves analytical 2-bone inverse kinematics for each `(joint, target, pole[, aim])` entry
	/// on `surface`'s skeleton, appending intrinsic YXZ joint pose overrides that compose cleanly
	/// with `pose(...)` and `place(...)`. `joint` is the end-effector (e.g. `"l_hand"` or
	/// `"l_ankle"`), `target` is the desired object-space position, `pole` guides the bend
	/// direction of the middle joint (elbow or knee), and optional `aim` aims the end-effector's
	/// first child joint (e.g. leveling `l_foot` flat on the ground).
	register(
		env,
		"ik",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("targets"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(
					TypeKind::Record(vec![
						("joint", nospan(Type::anonymous(TypeKind::String))),
						("target", nospan(vec3::expected_type())),
						("pole", nospan(vec3::expected_type())),
					]),
				)))))),
				default: None,
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let raw_targets = args.get::<Vec<Value>>("targets")?;
			let mut targets = Vec::with_capacity(raw_targets.len());
			for item in &raw_targets {
				let Value::Record(fields) = item else {
					return Err(TypeError::Mismatch {
						expected: nospan(Type::anonymous(TypeKind::String)),
						actual: Spanned::new(item.type_of(), args.call_span),
					});
				};
				let joint = extract::<String>(fields, "joint", args.call_span)?;
				let target = extract::<vec3>(fields, "target", args.call_span)?.0;
				let pole = extract::<vec3>(fields, "pole", args.call_span)?.0;
				let aim = fields
					.iter()
					.find(|(k, _)| *k == "aim")
					.map(|(_, v)| vec3::from_value(v, args.call_span).map(|w| w.0))
					.transpose()?;
				let up = fields
					.iter()
					.find(|(k, _)| *k == "up")
					.map(|(_, v)| vec3::from_value(v, args.call_span).map(|w| w.0))
					.transpose()?;
				targets.push(crate::surface::JointIkTarget {
					joint,
					target,
					pole,
					aim,
					up,
				});
			}
			Ok(Value::Surface(Rc::new(surface.with_ik(&targets))))
		},
	);


}

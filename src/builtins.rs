use crate::{
	eval::{
		Value, extract, Environment, FromValue, Result,
		args::get,
		Span, TypeError,
		builtins::register_core_builtins,
	},
	ast::{
		Type, TypeKind,
		span::{Spanned, nospan},
	},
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
mod bandmesh;
mod curves;
mod docs;
mod io;
mod material_texture;
mod noise;
mod quad_mesh;
mod regions;
#[cfg(feature = "full")]
mod sdf;
mod skinning;
mod surface_ops;
mod sweep;
mod sweep_rail;
#[cfg(test)]
mod tests;

pub use docs::{BuiltinDocDetail, format_builtins_markdown, format_builtins_markdown_with_detail};
pub use noise::{ulam_float_to_int, ulam_noise, ulam_rand, ulam_worley, worley_core};
#[cfg(feature = "full")]
pub use sdf::ulam_sdf_capsule_chain;

pub fn register_std_builtins<'t>(env: &mut Environment<'t>) {
	register_core_builtins(env);
	noise::register_noise(env);
	curves::register_curves(env);
	material_texture::register_material_texture(env);
	surface_ops::register_surface_ops(env);
	regions::register_regions(env);
	skinning::register_skinning(env);
	sweep::register_sweep(env);
	quad_mesh::register_quad_mesh(env);
	bandmesh::register_bandmesh(env);
	io::register_io(env);
	sweep_rail::register_sweep_rail(env);
	#[cfg(feature = "full")]
	sdf::register_sdf(env);
}

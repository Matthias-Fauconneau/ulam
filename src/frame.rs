use crate::{
	eval::{Value, FromValue, extract, Span, Result, TypeError, nospan},
	ast::{Type, TypeKind, span::Spanned},
};
use super::{builtins::vec3, mat4::Mat4};

#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
	pub position: [f32; 3],
	pub right: [f32; 3],   // +X local axis
	pub up: [f32; 3],      // +Y local axis
	pub forward: [f32; 3], // +Z local axis (derived: up x right)
	pub scale: [f32; 3],   // [sx, sy, sz]
}

impl<'t> FromValue<'t> for Frame {
	fn expected_type() -> Type<'t> {
		Type {
			kind: TypeKind::Record(vec![
				("position", Spanned {
					inner: vec3::expected_type(),
					span: Span::<usize>::default(),
				}),
				("right", Spanned {
					inner: vec3::expected_type(),
					span: Span::<usize>::default(),
				}),
				("up", Spanned {
					inner: vec3::expected_type(),
					span: Span::<usize>::default(),
				}),
				("forward", Spanned {
					inner: vec3::expected_type(),
					span: Span::<usize>::default(),
				}),
				("scale", Spanned {
					inner: vec3::expected_type(),
					span: Span::<usize>::default(),
				}),
			]),
			alias: Some("frame"),
		}
	}
	fn from_value(val: &Value<'t>, span: Span) -> Result<'t, Self> {
		match val {
			Value::Record(fields) => Ok(Self {
				position: extract::<vec3>(fields, "position", span)?.0,
				right: extract::<vec3>(fields, "right", span)?.0,
				up: extract::<vec3>(fields, "up", span)?.0,
				forward: extract::<vec3>(fields, "forward", span)?.0,
				scale: extract::<vec3>(fields, "scale", span)?.0,
			}),
			other => Err(TypeError::Mismatch {
				expected: nospan(Self::expected_type()),
				actual: Spanned {
					inner: other.type_of(),
					span,
				},
			}),
		}
	}
}

impl Frame {
	pub fn to_value<'t>(&self) -> Value<'t> {
		let to_vec3 = |p: [f32; 3]| {
			Value::Record(std::rc::Rc::new(vec![
				("x", Value::Float(p[0])),
				("y", Value::Float(p[1])),
				("z", Value::Float(p[2])),
			]))
		};
		Value::Record(std::rc::Rc::new(vec![
			("position", to_vec3(self.position)),
			("right", to_vec3(self.right)),
			("up", to_vec3(self.up)),
			("forward", to_vec3(self.forward)),
			("scale", to_vec3(self.scale)),
		]))
	}

	/// Derives an orthonormal reference basis given a position and tangent direction
	pub fn from_tangent(position: [f32; 3], tangent: [f32; 3], scale: [f32; 3]) -> Self {
		// Reference up vector for parallel transport / rotation minimization
		let ref_up = if tangent[0].abs() < 0.9 { [1., 0., 0.] } else { [0., 0., 1.] };

		// binormal = normalize(tangent x ref_up)
		let bx = tangent[1] * ref_up[2] - tangent[2] * ref_up[1];
		let by = tangent[2] * ref_up[0] - tangent[0] * ref_up[2];
		let bz = tangent[0] * ref_up[1] - tangent[1] * ref_up[0];
		let b_len = (bx * bx + by * by + bz * bz).sqrt().max(1e-6);
		let binormal = [bx / b_len, by / b_len, bz / b_len];

		// normal = binormal x tangent
		let normal = [
			binormal[1] * tangent[2] - binormal[2] * tangent[1],
			binormal[2] * tangent[0] - binormal[0] * tangent[2],
			binormal[0] * tangent[1] - binormal[1] * tangent[0],
		];

		Self {
			position,
			right: normal,
			up: tangent,
			forward: binormal,
			scale,
		}
	}

	/// Converts the geometric frame into an affine transform mapping (0,0,0) -> position
	pub fn to_mat4(&self) -> Mat4 {
		let (p, r, u, f, s) = (self.position, self.right, self.up, self.forward, self.scale);
		Mat4([
			r[0] * s[0],
			u[0] * s[1],
			f[0] * s[2],
			p[0],
			r[1] * s[0],
			u[1] * s[1],
			f[1] * s[2],
			p[1],
			r[2] * s[0],
			u[2] * s[1],
			f[2] * s[2],
			p[2],
			0.,
			0.,
			0.,
			1.,
		])
	}
}

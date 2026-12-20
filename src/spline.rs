use std::rc::Rc;
use crate::{
	ast::{Type, TypeKind, span::Spanned},
	eval::{Value, FromValue, Span, Result, TypeError, nospan},
};
use super::frame::Frame;

#[derive(Debug, Clone, PartialEq)]
pub struct Spline(pub Vec<[f32; 3]>);

impl<'t> FromValue<'t> for std::rc::Rc<Spline> {
	fn expected_type() -> Type<'t> {
		Type {
			kind: TypeKind::Spline,
			alias: None,
		}
	}
	fn from_value(value: &Value<'t>, span: Span) -> Result<'t, Self> {
		match value {
			Value::Spline(spline) => Ok(Rc::clone(spline)),
			other => Err(TypeError::Mismatch {
				expected: nospan(Self::expected_type()),
				actual: Spanned::new(other.type_of(), span)
			}),
		}
	}
}

impl Spline {
	/// Evaluates exact position and unit tangent at normalized parameter t in [0.0, 1.0]
	pub fn eval(&self, t: f32) -> ([f32; 3], [f32; 3]) {
		let n = self.0.len();
		if n == 0 {
			return ([0., 0., 0.], [0., 1., 0.]);
		}
		if n == 1 {
			return (self.0[0], [0., 1., 0.]);
		}
		if n == 2 {
			let p0 = self.0[0];
			let p1 = self.0[1];
			let dir = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
			let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt().max(1e-8);
			let pos = [p0[0] + t * dir[0], p0[1] + t * dir[1], p0[2] + t * dir[2]];
			return (pos, [dir[0] / len, dir[1] / len, dir[2] / len]);
		}

		let num_segments = n - 1;
		let t_clamped = t.clamp(0., 1.);
		let scaled_t = t_clamped * (num_segments as f32);
		let seg_idx = (scaled_t.floor() as usize).min(num_segments - 1);
		let u = scaled_t - (seg_idx as f32);

		// 4-point window with ghost-point extrapolation at endpoints
		let p1 = self.0[seg_idx];
		let p2 = self.0[seg_idx + 1];
		let p0 = if seg_idx == 0 {
			[2. * p1[0] - p2[0], 2. * p1[1] - p2[1], 2. * p1[2] - p2[2]]
		} else {
			self.0[seg_idx - 1]
		};
		let p3 = if seg_idx + 2 < n {
			self.0[seg_idx + 2]
		} else {
			[2. * p2[0] - p1[0], 2. * p2[1] - p1[1], 2. * p2[2] - p1[2]]
		};

		// Centripetal knot intervals: dt = ||p_{i+1} - p_i||^0.5
		let dist_sq = |a: [f32; 3], b: [f32; 3]| -> f32 {
			let dx = b[0] - a[0];
			let dy = b[1] - a[1];
			let dz = b[2] - a[2];
			dx * dx + dy * dy + dz * dz
		};

		let alpha = 0.5; // Centripetal
		let dt0 = dist_sq(p0, p1).powf(alpha * 0.5).max(1e-4);
		let dt1 = dist_sq(p1, p2).powf(alpha * 0.5).max(1e-4);
		let dt2 = dist_sq(p2, p3).powf(alpha * 0.5).max(1e-4);

		let t0 = 0.;
		let t1 = t0 + dt0;
		let t2 = t1 + dt1;
		let t3 = t2 + dt2;

		let eval_t = t1 + u * dt1;

		// Barry & Goldman pyramid evaluation for C1 centripetal curve
		let blend = |pa: [f32; 3], pb: [f32; 3], ta: f32, tb: f32, curr_t: f32| -> [f32; 3] {
			let f = (curr_t - ta) / (tb - ta);
			[
				(1. - f) * pa[0] + f * pb[0],
				(1. - f) * pa[1] + f * pb[1],
				(1. - f) * pa[2] + f * pb[2],
			]
		};

		let a1 = blend(p0, p1, t0, t1, eval_t);
		let a2 = blend(p1, p2, t1, t2, eval_t);
		let a3 = blend(p2, p3, t2, t3, eval_t);

		let b1 = blend(a1, a2, t0, t2, eval_t);
		let b2 = blend(a2, a3, t1, t3, eval_t);

		let pos = blend(b1, b2, t1, t2, eval_t);

		// Exact analytical derivative of Barry & Goldman formulation
		let da1 = [
			(p1[0] - p0[0]) / (t1 - t0),
			(p1[1] - p0[1]) / (t1 - t0),
			(p1[2] - p0[2]) / (t1 - t0),
		];
		let da2 = [
			(p2[0] - p1[0]) / (t2 - t1),
			(p2[1] - p1[1]) / (t2 - t1),
			(p2[2] - p1[2]) / (t2 - t1),
		];
		let da3 = [
			(p3[0] - p2[0]) / (t3 - t2),
			(p3[1] - p2[1]) / (t3 - t2),
			(p3[2] - p2[2]) / (t3 - t2),
		];

		let db1 = [
			(a2[0] - a1[0]) / (t2 - t0) + (1. - (eval_t - t0) / (t2 - t0)) * da1[0] + ((eval_t - t0) / (t2 - t0)) * da2[0],
			(a2[1] - a1[1]) / (t2 - t0) + (1. - (eval_t - t0) / (t2 - t0)) * da1[1] + ((eval_t - t0) / (t2 - t0)) * da2[1],
			(a2[2] - a1[2]) / (t2 - t0) + (1. - (eval_t - t0) / (t2 - t0)) * da1[2] + ((eval_t - t0) / (t2 - t0)) * da2[2],
		];

		let db2 = [
			(a3[0] - a2[0]) / (t3 - t1) + (1. - (eval_t - t1) / (t3 - t1)) * da2[0] + ((eval_t - t1) / (t3 - t1)) * da3[0],
			(a3[1] - a2[1]) / (t3 - t1) + (1. - (eval_t - t1) / (t3 - t1)) * da2[1] + ((eval_t - t1) / (t3 - t1)) * da3[1],
			(a3[2] - a2[2]) / (t3 - t1) + (1. - (eval_t - t1) / (t3 - t1)) * da2[2] + ((eval_t - t1) / (t3 - t1)) * da3[2],
		];

		let d_pos = [
			(b2[0] - b1[0]) / (t2 - t1) + (1. - (eval_t - t1) / (t2 - t1)) * db1[0] + ((eval_t - t1) / (t2 - t1)) * db2[0],
			(b2[1] - b1[1]) / (t2 - t1) + (1. - (eval_t - t1) / (t2 - t1)) * db1[1] + ((eval_t - t1) / (t2 - t1)) * db2[1],
			(b2[2] - b1[2]) / (t2 - t1) + (1. - (eval_t - t1) / (t2 - t1)) * db1[2] + ((eval_t - t1) / (t2 - t1)) * db2[2],
		];

		let tan_len = (d_pos[0] * d_pos[0] + d_pos[1] * d_pos[1] + d_pos[2] * d_pos[2]).sqrt().max(1e-8);
		let tan = [d_pos[0] / tan_len, d_pos[1] / tan_len, d_pos[2] / tan_len];

		(pos, tan)
	}

	pub fn eval_tangent_frame(&self, t: f32) -> Frame {
		let (position, tangent) = self.eval(t);
		Frame::from_tangent(position, tangent, [1., 1., 1.])
	}

	/// Evaluates a twist-free Bishop / Rotation-Minimizing Frame (RMF) at `t` in `[0.0, 1.0]`
	/// using Wang et al.'s double-reflection method.
	pub fn eval_frame(&self, t: f32) -> Frame {
		let t_target = t.clamp(0.0, 1.0);
		let steps = ((self.0.len().saturating_sub(1)) * 16).clamp(32, 128);
		let (mut p0, mut t0) = self.eval(0.0);
		let initial = Frame::from_tangent(p0, t0, [1.0, 1.0, 1.0]);
		let mut r0 = initial.right;

		let double_reflect = |p_a: [f32; 3], t_a: [f32; 3], r_a: [f32; 3], p_b: [f32; 3], t_b: [f32; 3]| -> [f32; 3] {
			let v1 = [p_b[0] - p_a[0], p_b[1] - p_a[1], p_b[2] - p_a[2]];
			let c1 = v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2];
			if c1 < 1e-10 {
				return r_a;
			}
			let dot_v1_r = v1[0] * r_a[0] + v1[1] * r_a[1] + v1[2] * r_a[2];
			let r_l = [
				r_a[0] - (2.0 / c1) * dot_v1_r * v1[0],
				r_a[1] - (2.0 / c1) * dot_v1_r * v1[1],
				r_a[2] - (2.0 / c1) * dot_v1_r * v1[2],
			];
			let dot_v1_t = v1[0] * t_a[0] + v1[1] * t_a[1] + v1[2] * t_a[2];
			let t_l = [
				t_a[0] - (2.0 / c1) * dot_v1_t * v1[0],
				t_a[1] - (2.0 / c1) * dot_v1_t * v1[1],
				t_a[2] - (2.0 / c1) * dot_v1_t * v1[2],
			];
			let v2 = [t_b[0] - t_l[0], t_b[1] - t_l[1], t_b[2] - t_l[2]];
			let c2 = v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2];
			let r_b = if c2 < 1e-10 {
				r_l
			} else {
				let dot_v2_r = v2[0] * r_l[0] + v2[1] * r_l[1] + v2[2] * r_l[2];
				[
					r_l[0] - (2.0 / c2) * dot_v2_r * v2[0],
					r_l[1] - (2.0 / c2) * dot_v2_r * v2[1],
					r_l[2] - (2.0 / c2) * dot_v2_r * v2[2],
				]
			};
			// Re-orthonormalize against t_b
			let dot = r_b[0] * t_b[0] + r_b[1] * t_b[1] + r_b[2] * t_b[2];
			let rx = r_b[0] - dot * t_b[0];
			let ry = r_b[1] - dot * t_b[1];
			let rz = r_b[2] - dot * t_b[2];
			let len = (rx * rx + ry * ry + rz * rz).sqrt().max(1e-8);
			[rx / len, ry / len, rz / len]
		};

		for i in 1..=steps {
			let ti = (i as f32) / (steps as f32);
			if ti >= t_target {
				let (pt, tt) = self.eval(t_target);
				let rt = double_reflect(p0, t0, r0, pt, tt);
				let binormal = [
					tt[1] * rt[2] - tt[2] * rt[1],
					tt[2] * rt[0] - tt[0] * rt[2],
					tt[0] * rt[1] - tt[1] * rt[0],
				];
				return Frame {
					position: pt,
					right: rt,
					up: tt,
					forward: binormal,
					scale: [1.0, 1.0, 1.0],
				};
			}
			let (p1, t1) = self.eval(ti);
			r0 = double_reflect(p0, t0, r0, p1, t1);
			p0 = p1;
			t0 = t1;
		}

		let binormal = [
			t0[1] * r0[2] - t0[2] * r0[1],
			t0[2] * r0[0] - t0[0] * r0[2],
			t0[0] * r0[1] - t0[1] * r0[0],
		];
		Frame {
			position: p0,
			right: r0,
			up: t0,
			forward: binormal,
			scale: [1.0, 1.0, 1.0],
		}
	}

	/// Samples `count` evenly parameterized twist-free RMF frames along `[0.0, 1.0]`.
	/// When `initial_normal` is provided and non-degenerate, the starting frame aligns its
	/// `forward` axis with the component of `initial_normal` perpendicular to the initial tangent,
	/// making swept hair-card ribbons lie tangential to a scalp surface without flipping.
	pub fn eval_frames_rmf(&self, count: usize, initial_normal: Option<[f32; 3]>) -> Vec<Frame> {
		let count = count.max(2);
		let cross = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] {
			[
				a[1] * b[2] - a[2] * b[1],
				a[2] * b[0] - a[0] * b[2],
				a[0] * b[1] - a[1] * b[0],
			]
		};
		let dot = |a: [f32; 3], b: [f32; 3]| -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] };
		let normalize = |v: [f32; 3]| -> [f32; 3] {
			let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
			if len > 1e-8 { [v[0] / len, v[1] / len, v[2] / len] } else { [0.0, 0.0, 0.0] }
		};

		let (mut p0, mut t0) = self.eval(0.0);
		let mut r0 = if let Some(n_hint) = initial_normal {
			let proj = [
				n_hint[0] - dot(n_hint, t0) * t0[0],
				n_hint[1] - dot(n_hint, t0) * t0[1],
				n_hint[2] - dot(n_hint, t0) * t0[2],
			];
			let f_init = normalize(proj);
			if dot(f_init, f_init) > 0.5 {
				let r_init = normalize(cross(t0, f_init));
				if dot(r_init, r_init) > 0.5 {
					r_init
				} else {
					Frame::from_tangent(p0, t0, [1.0, 1.0, 1.0]).right
				}
			} else {
				Frame::from_tangent(p0, t0, [1.0, 1.0, 1.0]).right
			}
		} else {
			Frame::from_tangent(p0, t0, [1.0, 1.0, 1.0]).right
		};

		let double_reflect = |p_a: [f32; 3], t_a: [f32; 3], r_a: [f32; 3], p_b: [f32; 3], t_b: [f32; 3]| -> [f32; 3] {
			let v1 = [p_b[0] - p_a[0], p_b[1] - p_a[1], p_b[2] - p_a[2]];
			let c1 = dot(v1, v1);
			if c1 < 1e-10 {
				return r_a;
			}
			let dot_v1_r = dot(v1, r_a);
			let r_l = [
				r_a[0] - (2.0 / c1) * dot_v1_r * v1[0],
				r_a[1] - (2.0 / c1) * dot_v1_r * v1[1],
				r_a[2] - (2.0 / c1) * dot_v1_r * v1[2],
			];
			let dot_v1_t = dot(v1, t_a);
			let t_l = [
				t_a[0] - (2.0 / c1) * dot_v1_t * v1[0],
				t_a[1] - (2.0 / c1) * dot_v1_t * v1[1],
				t_a[2] - (2.0 / c1) * dot_v1_t * v1[2],
			];
			let v2 = [t_b[0] - t_l[0], t_b[1] - t_l[1], t_b[2] - t_l[2]];
			let c2 = dot(v2, v2);
			let r_b = if c2 < 1e-10 {
				r_l
			} else {
				let dot_v2_r = dot(v2, r_l);
				[
					r_l[0] - (2.0 / c2) * dot_v2_r * v2[0],
					r_l[1] - (2.0 / c2) * dot_v2_r * v2[1],
					r_l[2] - (2.0 / c2) * dot_v2_r * v2[2],
				]
			};
			let d = dot(r_b, t_b);
			let ortho = [r_b[0] - d * t_b[0], r_b[1] - d * t_b[1], r_b[2] - d * t_b[2]];
			let n = normalize(ortho);
			if dot(n, n) > 0.5 { n } else { r_a }
		};

		let mut frames = Vec::with_capacity(count);
		let b0 = cross(r0, t0);
		frames.push(Frame {
			position: p0,
			right: r0,
			up: t0,
			forward: b0,
			scale: [1.0, 1.0, 1.0],
		});

		for i in 1..count {
			let t = (i as f32) / ((count - 1) as f32);
			let (p1, t1) = self.eval(t);
			let r1 = double_reflect(p0, t0, r0, p1, t1);
			let b1 = cross(r1, t1);
			frames.push(Frame {
				position: p1,
				right: r1,
				up: t1,
				forward: b1,
				scale: [1.0, 1.0, 1.0],
			});
			p0 = p1;
			t0 = t1;
			r0 = r1;
		}
		frames
	}
}

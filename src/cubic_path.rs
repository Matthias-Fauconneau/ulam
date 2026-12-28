use std::rc::Rc;

use vector::{cross, dot, norm, sq, vec3};

use super::frame::Frame;
use crate::{
	ast::{Type, TypeKind, span::Spanned},
	eval::{FromValue, Result, Span, TypeError, Value, nospan},
};

#[inline]
fn safe_normalize(v: vec3, fallback: vec3) -> vec3 {
	let len = norm(v);
	if len > 1e-6 && len.is_finite() {
		v / len
	} else {
		fallback
	}
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CubicSegment {
	pub p0: vec3,
	pub p1: vec3,
	pub p2: vec3,
	pub p3: vec3,
}

impl CubicSegment {
	pub fn eval(&self, u: f32) -> (vec3, vec3) {
		let u = u.clamp(0.0, 1.0);
		let inv = 1.0 - u;

		let b0 = inv * inv * inv;
		let b1 = 3.0 * inv * inv * u;
		let b2 = 3.0 * inv * u * u;
		let b3 = u * u * u;

		let pos = b0 * self.p0 + b1 * self.p1 + b2 * self.p2 + b3 * self.p3;

		let d0 = 3.0 * inv * inv;
		let d1 = 6.0 * inv * u;
		let d2 = 3.0 * u * u;
		let deriv = d0 * (self.p1 - self.p0) + d1 * (self.p2 - self.p1) + d2 * (self.p3 - self.p2);

		let fallback = safe_normalize(self.p3 - self.p0, vec3 { x: 0.0, y: 1.0, z: 0.0 });
		(pos, safe_normalize(deriv, fallback))
	}
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct CubicPath {
	pub segments: Vec<CubicSegment>,
	pub closed: bool,
}

impl<'t> FromValue<'t> for Rc<CubicPath> {
	fn expected_type() -> Type<'t> {
		Type {
			kind: TypeKind::CubicPath,
			alias: None,
		}
	}

	fn from_value(value: &Value<'t>, span: Span) -> Result<'t, Self> {
		match value {
			Value::CubicPath(path) => Ok(Rc::clone(path)),
			other => Err(TypeError::Mismatch {
				expected: nospan(Self::expected_type()),
				actual: Spanned::new(other.type_of(), span),
			}),
		}
	}
}

fn double_reflect(p_a: vec3, t_a: vec3, r_a: vec3, p_b: vec3, t_b: vec3) -> vec3 {
	let v1 = p_b - p_a;
	let c1 = sq(v1);
	if c1 < 1e-10 {
		return r_a;
	}
	let r_l = r_a - ((2.0 / c1) * dot(v1, r_a)) * v1;
	let t_l = t_a - ((2.0 / c1) * dot(v1, t_a)) * v1;

	let v2 = t_b - t_l;
	let c2 = sq(v2);
	let r_b = if c2 < 1e-10 {
		r_l
	} else {
		r_l - ((2.0 / c2) * dot(v2, r_l)) * v2
	};

	let ortho = r_b - dot(r_b, t_b) * t_b;
	safe_normalize(ortho, r_a)
}

fn frame_from_right_up(position: vec3, right: vec3, up: vec3) -> Frame {
	let up = safe_normalize(up, vec3 { x: 0.0, y: 1.0, z: 0.0 });
	let right = safe_normalize(right - dot(right, up) * up, vec3 { x: 1.0, y: 0.0, z: 0.0 });
	let forward = safe_normalize(cross(right, up), vec3 { x: 0.0, y: 0.0, z: 1.0 });
	Frame {
		position: position.into(),
		right: right.into(),
		up: up.into(),
		forward: forward.into(),
		scale: [1.0, 1.0, 1.0],
	}
}

impl CubicPath {
	/// Builds a Catmull-Rom spline converted to exact cubic Bezier segments.
	/// `alpha` selects the parameterization (`0.0` uniform, `0.5` centripetal, `1.0` chordal).
	pub fn catmull_rom(points: &[[f32; 3]], alpha: f32, closed: bool) -> Self {
		let n = points.len();
		if n < 2 {
			return Self {
				segments: Vec::new(),
				closed,
			};
		}

		let pts: Vec<vec3> = points.iter().copied().map(vec3::from).collect();
		let alpha = alpha.clamp(0.0, 1.0);
		let seg_count = if closed { n } else { n - 1 };
		let mut segments = Vec::with_capacity(seg_count);

		let at = |idx: isize| -> vec3 {
			if closed {
				pts[idx.rem_euclid(n as isize) as usize]
			} else if idx < 0 {
				2.0 * pts[0] - pts[1]
			} else if (idx as usize) >= n {
				2.0 * pts[n - 1] - pts[n - 2]
			} else {
				pts[idx as usize]
			}
		};

		for i in 0..seg_count {
			let idx = i as isize;
			let p0 = at(idx - 1);
			let p1 = at(idx);
			let p2 = at(idx + 1);
			let p3 = at(idx + 2);

			let dt01 = norm(p1 - p0).powf(alpha).max(1e-4);
			let dt12 = norm(p2 - p1).powf(alpha).max(1e-4);
			let dt23 = norm(p3 - p2).powf(alpha).max(1e-4);

			let m1 = dt12 * ((p1 - p0) / dt01 - (p2 - p0) / (dt01 + dt12) + (p2 - p1) / dt12);
			let m2 = dt12 * ((p2 - p1) / dt12 - (p3 - p1) / (dt12 + dt23) + (p3 - p2) / dt23);

			segments.push(CubicSegment {
				p0: p1,
				p1: p1 + m1 / 3.0,
				p2: p2 - m2 / 3.0,
				p3: p2,
			});
		}

		Self { segments, closed }
	}

	/// Builds a piecewise cubic Bezier path from chained control points:
	/// `[p0, h0_out, h1_in, p1, h1_out, h2_in, p2, ...]`.
	/// When `closed` is true and `points.len()` is a multiple of 3 (with at least 3 points),
	/// the final segment closes back to `points[0]`.
	pub fn bezier(points: &[[f32; 3]], closed: bool) -> Self {
		let pts: Vec<vec3> = points.iter().copied().map(vec3::from).collect();
		let n = pts.len();
		let mut segments = Vec::new();
		let mut i = 0;
		while i + 3 < n {
			segments.push(CubicSegment {
				p0: pts[i],
				p1: pts[i + 1],
				p2: pts[i + 2],
				p3: pts[i + 3],
			});
			i += 3;
		}
		if closed && n >= 3 && n % 3 == 0 {
			segments.push(CubicSegment {
				p0: pts[n - 3],
				p1: pts[n - 2],
				p2: pts[n - 1],
				p3: pts[0],
			});
		}
		Self { segments, closed }
	}

	pub fn eval(&self, t: f32) -> ([f32; 3], [f32; 3]) {
		let up_fallback = [0.0, 1.0, 0.0];
		let n = self.segments.len();
		if n == 0 {
			return ([0.0, 0.0, 0.0], up_fallback);
		}
		let t_param = if self.closed {
			t.rem_euclid(1.0)
		} else {
			t.clamp(0.0, 1.0)
		};
		let scaled = t_param * (n as f32);
		let seg_idx = (scaled.floor() as usize).min(n - 1);
		let u = scaled - (seg_idx as f32);
		let (pos, tan) = self.segments[seg_idx].eval(u);
		(pos.into(), tan.into())
	}

	pub fn eval_tangent_frame(&self, t: f32) -> Frame {
		let (position, tangent) = self.eval(t);
		Frame::from_tangent(position, tangent, [1.0, 1.0, 1.0])
	}

	fn initial_right(&self, p0: vec3, t0: vec3, initial_normal: Option<vec3>) -> vec3 {
		if let Some(n_hint) = initial_normal {
			let proj = n_hint - dot(n_hint, t0) * t0;
			let f_init = safe_normalize(proj, vec3::from(0.0));
			if sq(f_init) > 0.5 {
				let r_init = safe_normalize(cross(t0, f_init), vec3::from(0.0));
				if sq(r_init) > 0.5 {
					return r_init;
				}
			}
		}
		vec3::from(Frame::from_tangent(p0.into(), t0.into(), [1.0, 1.0, 1.0]).right)
	}

	fn sample_rmf_at_targets(&self, targets: &[f32], initial_normal: Option<[f32; 3]>) -> Vec<Frame> {
		let steps = (self.segments.len() * 16).clamp(32, 256);
		let (p0, t0) = self.eval(0.0);
		let mut p0 = vec3::from(p0);
		let mut t0 = vec3::from(t0);
		let mut r0 = self.initial_right(p0, t0, initial_normal.map(vec3::from));

		let mut out = Vec::with_capacity(targets.len());
		let mut prev_t = 0.0_f32;

		for &raw_target in targets {
			let target = if self.closed {
				raw_target.rem_euclid(1.0)
			} else {
				raw_target.clamp(0.0, 1.0)
			};

			if target == 0.0 && out.is_empty() {
				out.push(frame_from_right_up(p0, r0, t0));
				prev_t = 0.0;
				continue;
			}

			if target > prev_t {
				let start_step = ((prev_t * steps as f32).floor() as usize) + 1;
				let end_step = ((target * steps as f32).ceil() as usize).min(steps);
				for s in start_step..=end_step {
					let ti = (s as f32 / steps as f32).min(target);
					let (p1, t1) = self.eval(ti);
					let p1 = vec3::from(p1);
					let t1 = vec3::from(t1);
					r0 = double_reflect(p0, t0, r0, p1, t1);
					p0 = p1;
					t0 = t1;
				}
			}

			let (pt, tt) = self.eval(target);
			let pt = vec3::from(pt);
			let tt = vec3::from(tt);
			r0 = double_reflect(p0, t0, r0, pt, tt);
			p0 = pt;
			t0 = tt;
			out.push(frame_from_right_up(p0, r0, t0));
			prev_t = target;
		}

		out
	}

	pub fn eval_frame(&self, t: f32) -> Frame {
		let target = if self.closed {
			t.rem_euclid(1.0)
		} else {
			t.clamp(0.0, 1.0)
		};
		self.sample_rmf_at_targets(&[target], None)
			.into_iter()
			.next()
			.unwrap_or_else(|| self.eval_tangent_frame(target))
	}

	pub fn eval_frames_rmf(&self, count: usize, initial_normal: Option<[f32; 3]>) -> Vec<Frame> {
		let count = count.max(2);
		let denom = if self.closed { count as f32 } else { (count - 1) as f32 };
		let targets: Vec<f32> = (0..count).map(|i| i as f32 / denom).collect();
		self.sample_rmf_at_targets(&targets, initial_normal)
	}
}

/// Writes `frame` into `out` as 15 consecutive `f32`s in `(position, right, up,
/// forward, scale)` order, each axis as `(x, y, z)`.
fn write_frame_to_jit_buf(frame: &Frame, out: *mut f32) {
	let values = [
		frame.position[0],
		frame.position[1],
		frame.position[2],
		frame.right[0],
		frame.right[1],
		frame.right[2],
		frame.up[0],
		frame.up[1],
		frame.up[2],
		frame.forward[0],
		frame.forward[1],
		frame.forward[2],
		frame.scale[0],
		frame.scale[1],
		frame.scale[2],
	];
	unsafe {
		std::ptr::copy_nonoverlapping(values.as_ptr(), out, values.len());
	}
}

/// C ABI entry for JIT-compiled `eval_frame`.
#[unsafe(no_mangle)]
pub extern "C" fn ulam_eval_frame(path: *const CubicPath, t: f32, out: *mut f32) {
	if path.is_null() || out.is_null() {
		return;
	}
	let path = unsafe { &*path };
	write_frame_to_jit_buf(&path.eval_frame(t), out);
}

/// C ABI entry for JIT-compiled `eval_tangent_frame`.
#[unsafe(no_mangle)]
pub extern "C" fn ulam_eval_tangent_frame(path: *const CubicPath, t: f32, out: *mut f32) {
	if path.is_null() || out.is_null() {
		return;
	}
	let path = unsafe { &*path };
	write_frame_to_jit_buf(&path.eval_tangent_frame(t), out);
}

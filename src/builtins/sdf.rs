mod primitives;
mod sculpt;
mod uv_unwrap;

pub(crate) use uv_unwrap::{box_uv_unwrap, uvunwrap_uv_unwrap};

use std::rc::Rc;
use crate::{
	eval::{
		Value, extract, Environment, EvaluatedArg, FromValue, Result,
		args::get,
		Span, TypeError,
		builtins::{register_with_named_aliases as register_with_aliases, register_with_named_args as register, Args},
	},
	ast::{
		Type, TypeKind,
		span::{Spanned, nospan},
		Parameter,
	},
};
use super::{vec3, rgb3};
use crate::{cubic_path::CubicPath, surface::Surface};

/// Evaluates minimum signed distance from `p` to a piecewise-linear capsule chain
/// defined by `pts[0..len]` and per-point `radii[0..len]`.
pub(crate) fn sdf_capsule_chain_core(p: [f32; 3], pts: &[[f32; 3]], radii: &[f32]) -> f32 {
	if pts.is_empty() || radii.len() != pts.len() {
		return f32::INFINITY;
	}
	if pts.len() == 1 {
		let dx = p[0] - pts[0][0];
		let dy = p[1] - pts[0][1];
		let dz = p[2] - pts[0][2];
		return (dx * dx + dy * dy + dz * dz).sqrt() - radii[0];
	}
	let segs = pts.len() - 1;
	let mut best = f32::INFINITY;
	for i in 0..segs {
		let a = pts[i];
		let b = pts[i + 1];
		let ra = radii[i];
		let rb = radii[i + 1];
		let pax = p[0] - a[0];
		let pay = p[1] - a[1];
		let paz = p[2] - a[2];
		let bax = b[0] - a[0];
		let bay = b[1] - a[1];
		let baz = b[2] - a[2];
		let denom = (bax * bax + bay * bay + baz * baz).max(1e-7);
		let h = ((pax * bax + pay * bay + paz * baz) / denom).clamp(0.0, 1.0);
		let rx = pax - bax * h;
		let ry = pay - bay * h;
		let rz = paz - baz * h;
		let d = (rx * rx + ry * ry + rz * rz).sqrt() - (ra + (rb - ra) * h);
		if d < best {
			best = d;
		}
	}
	best
}

/// C ABI entry for JIT-compiled `sdf_tube`: evaluates minimum distance to a
/// pre-sampled capsule chain `pts[0..len]` with per-point `radii[0..len]`.
#[unsafe(no_mangle)]
pub extern "C" fn ulam_sdf_capsule_chain(
	px: f32,
	py: f32,
	pz: f32,
	pts: *const [f32; 3],
	radii: *const f32,
	len: usize,
) -> f32 {
	if pts.is_null() || radii.is_null() || len == 0 {
		return f32::INFINITY;
	}
	let pts_slice = unsafe { std::slice::from_raw_parts(pts, len) };
	let radii_slice = unsafe { std::slice::from_raw_parts(radii, len) };
	sdf_capsule_chain_core([px, py, pz], pts_slice, radii_slice)
}

/// Evaluates the exact signed distance from `p` to the axis-aligned box `[min_c, max_c]`.
/// Handles swapped corners cleanly: negative inside, `0` on the surface, Euclidean outside.
pub(crate) fn aabb_signed_distance(p: [f32; 3], min_c: [f32; 3], max_c: [f32; 3]) -> f32 {
	let lo_x = min_c[0].min(max_c[0]);
	let lo_y = min_c[1].min(max_c[1]);
	let lo_z = min_c[2].min(max_c[2]);
	let hi_x = min_c[0].max(max_c[0]);
	let hi_y = min_c[1].max(max_c[1]);
	let hi_z = min_c[2].max(max_c[2]);
	let cx = 0.5 * (lo_x + hi_x);
	let cy = 0.5 * (lo_y + hi_y);
	let cz = 0.5 * (lo_z + hi_z);
	let hx = 0.5 * (hi_x - lo_x);
	let hy = 0.5 * (hi_y - lo_y);
	let hz = 0.5 * (hi_z - lo_z);
	let qx = (p[0] - cx).abs() - hx;
	let qy = (p[1] - cy).abs() - hy;
	let qz = (p[2] - cz).abs() - hz;
	let ox = qx.max(0.0);
	let oy = qy.max(0.0);
	let oz = qz.max(0.0);
	let outside = (ox * ox + oy * oy + oz * oz).sqrt();
	let inside = qx.max(qy.max(qz)).min(0.0);
	outside + inside
}

fn orthogonal_tangent_vec4(raw_tangent: [f32; 3], normal: [f32; 3]) -> [f32; 4] {
	let n_len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
	let unit_normal = if n_len > 1e-8 {
		[normal[0] / n_len, normal[1] / n_len, normal[2] / n_len]
	} else {
		[0.0, 1.0, 0.0]
	};
	let proj = raw_tangent[0] * unit_normal[0]
		+ raw_tangent[1] * unit_normal[1]
		+ raw_tangent[2] * unit_normal[2];
	let ortho = [
		raw_tangent[0] - unit_normal[0] * proj,
		raw_tangent[1] - unit_normal[1] * proj,
		raw_tangent[2] - unit_normal[2] * proj,
	];
	let ortho_len = (ortho[0] * ortho[0] + ortho[1] * ortho[1] + ortho[2] * ortho[2]).sqrt();
	if ortho_len > 1e-8 {
		[ortho[0] / ortho_len, ortho[1] / ortho_len, ortho[2] / ortho_len, 1.0]
	} else {
		let fallback_up = if unit_normal[1].abs() < 0.9 {
			[0.0, 1.0, 0.0]
		} else {
			[1.0, 0.0, 0.0]
		};
		let fx = fallback_up[1] * unit_normal[2] - fallback_up[2] * unit_normal[1];
		let fy = fallback_up[2] * unit_normal[0] - fallback_up[0] * unit_normal[2];
		let fz = fallback_up[0] * unit_normal[1] - fallback_up[1] * unit_normal[0];
		let flen = (fx * fx + fy * fy + fz * fz).sqrt().max(1e-8);
		[fx / flen, fy / flen, fz / flen, 1.0]
	}
}

fn sdf_normal_ao(
	position: [f32; 3],
	normal: [f32; 3],
	steps: usize,
	radius: f32,
	strength: f32,
	mut eval_distance: impl FnMut([f32; 3]) -> f32,
) -> f32 {
	let n_len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
	let unit_normal = if n_len > 1e-8 {
		[normal[0] / n_len, normal[1] / n_len, normal[2] / n_len]
	} else {
		[0.0, 1.0, 0.0]
	};
	let mut occlusion = 0.0f32;
	let mut weight = 1.0f32;
	let mut weight_sum = 0.0f32;
	for step in 1..=steps {
		let distance_along_normal = radius * (step as f32 / steps as f32);
		let sample_position = [
			position[0] + unit_normal[0] * distance_along_normal,
			position[1] + unit_normal[1] * distance_along_normal,
			position[2] + unit_normal[2] * distance_along_normal,
		];
		let sdf_distance = eval_distance(sample_position);
		occlusion += (distance_along_normal - sdf_distance).max(0.0) * weight
			/ distance_along_normal.max(1e-6);
		weight_sum += weight;
		weight *= 0.65;
	}
	let normalized = if weight_sum > 0.0 {
		occlusion / weight_sum
	} else {
		0.0
	};
	(1.0 - normalized * strength).clamp(0.0, 1.0)
}

fn triangle_refine_scale(
	a: [f32; 3],
	b: [f32; 3],
	c: [f32; 3],
	refine_boxes: &[crate::sdf::SdfRefineBox],
) -> usize {
	let centroid = [
		(a[0] + b[0] + c[0]) / 3.0,
		(a[1] + b[1] + c[1]) / 3.0,
		(a[2] + b[2] + c[2]) / 3.0,
	];
	let mut best_scale = 1usize;
	for refine_box in refine_boxes {
		let inside = (0..3).all(|axis| {
			centroid[axis] >= refine_box.min[axis] && centroid[axis] <= refine_box.max[axis]
		});
		if inside && refine_box.scale > best_scale {
			best_scale = refine_box.scale;
		}
	}
	best_scale
}

/// Pure-Rust chart UV unwrap using `uvunwrap` (normal-cone segmentation + LSCM/ARAP parameterization + shape packing).
/// Duplicates vertices along chart seams via `OutputVertex::xref` while copying all attributes.
/// When `refine_boxes` contains regions with differing scales, triangles are partitioned by their
/// highest matching `refine_box.scale` and passed to `uvunwrap::generate` with per-mesh `scale` so
/// refined regions receive proportionally higher linear texel density inside the same `[0, 1]^2` atlas.
/// Runs `uvunwrap` with optional per-stage verbose timing output when `-v` / `ULAM_VERBOSE=1` is set.

#[derive(Clone, Copy)]
enum SdfResArg {
	Isotropic(usize),
	Anisotropic([usize; 3]),
}

fn parse_res_axis<'t>(val: &Value<'t>, span: Span) -> Result<'t, usize> {
	match val {
		Value::Integer(i) if *i >= 0 => Ok(*i as usize),
		Value::Float(f) if f.is_finite() && *f >= 0.0 => Ok(f.round() as usize),
		other => Err(TypeError::Mismatch {
			expected: nospan(usize::expected_type()),
			actual: Spanned::new(other.type_of(), span),
		}),
	}
}

impl<'t> FromValue<'t> for SdfResArg {
	fn expected_type() -> Type<'t> {
		Type {
			kind: TypeKind::Integer,
			alias: Some("int | (x, y, z)"),
		}
	}

	fn from_value(value: &Value<'t>, span: Span) -> Result<'t, Self> {
		match value {
			Value::Integer(i) if *i >= 0 => Ok(Self::Isotropic(*i as usize)),
			Value::Record(fields) if ["x", "y", "z"].iter().all(|k| get(fields, k).is_some()) => {
				let rx = parse_res_axis(get(fields, "x").unwrap(), span)?;
				let ry = parse_res_axis(get(fields, "y").unwrap(), span)?;
				let rz = parse_res_axis(get(fields, "z").unwrap(), span)?;
				Ok(Self::Anisotropic([rx, ry, rz]))
			}
			other => Err(TypeError::Mismatch {
				expected: nospan(Self::expected_type()),
				actual: Spanned::new(other.type_of(), span),
			}),
		}
	}
}


pub(super) fn register_sdf<'t>(env: &mut Environment<'t>) {
	primitives::register_primitives(env);
	sculpt::register_sculpt(env);
}

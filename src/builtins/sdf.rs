use std::rc::Rc;
use crate::{
	eval::{
		Value, extract, Environment, EvaluatedArg, FromValue, Result,
		args::get,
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
fn run_uvunwrap(
	inputs: &[uvunwrap::MeshInput<'_>],
	packing: uvunwrap::Packing,
) -> std::result::Result<uvunwrap::Atlas, uvunwrap::Error> {
	let options = uvunwrap::Options {
		packing,
		..uvunwrap::Options::default()
	};
	if !crate::eval::trace::verbose_enabled() {
		return uvunwrap::generate(inputs, &options);
	}
	let start = std::time::Instant::now();
	let state = std::sync::Mutex::new((None::<uvunwrap::Stage>, start));
	let atlas = uvunwrap::generate_with_progress(inputs, &options, |progress| {
		let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
		if let Some(prev_stage) = guard.0 {
			if prev_stage != progress.stage {
				eprintln!(
					"[ulam]   unwrap::{prev_stage:?} done in {:.2}s",
					guard.1.elapsed().as_secs_f64()
				);
				guard.0 = Some(progress.stage);
				guard.1 = std::time::Instant::now();
			}
		} else {
			guard.0 = Some(progress.stage);
			guard.1 = std::time::Instant::now();
		}
		true
	})?;
	let guard = state.lock().unwrap_or_else(|e| e.into_inner());
	if let Some(last_stage) = guard.0 {
		eprintln!(
			"[ulam]   unwrap::{last_stage:?} done in {:.2}s",
			guard.1.elapsed().as_secs_f64()
		);
	}
	let packing_name = match packing {
		uvunwrap::Packing::Shape => "shape",
		uvunwrap::Packing::Fast => "fast",
		_ => "other",
	};
	eprintln!(
		"[ulam]   unwrap summary: charts={} pages={} util={:.1}% packing={} total={:.2}s",
		atlas.chart_count,
		atlas.page_count,
		atlas.utilization * 100.0,
		packing_name,
		start.elapsed().as_secs_f64()
	);
	Ok(atlas)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn uvunwrap_uv_unwrap(
	positions: &mut Vec<[f32; 3]>,
	normals: &mut Vec<[f32; 3]>,
	tangents: &mut Vec<[f32; 4]>,
	colors: &mut Vec<[f32; 3]>,
	vert_joints: &mut Vec<[u16; 4]>,
	vert_weights: &mut Vec<[f32; 4]>,
	part_names: &mut Vec<String>,
	indices: &mut Vec<[u32; 3]>,
	seams: Option<&[[bool; 3]]>,
	refine_boxes: &[crate::sdf::SdfRefineBox],
	packing: uvunwrap::Packing,
) -> std::result::Result<Vec<[f32; 2]>, uvunwrap::Error> {
	let has_normals = normals.len() == positions.len();
	let has_tangents = tangents.len() == positions.len();
	let has_colors = colors.len() == positions.len();
	let has_joints = vert_joints.len() == positions.len();
	let has_weights = vert_weights.len() == positions.len();
	let has_parts = part_names.len() == positions.len();

	// Group triangles by refine scale bucket only when refine boxes are provided.
	let mut scale_buckets: std::collections::BTreeMap<usize, Vec<usize>> =
		std::collections::BTreeMap::new();
	if !refine_boxes.is_empty() && !indices.is_empty() {
		for (tri_index, tri) in indices.iter().enumerate() {
			let scale = triangle_refine_scale(
				positions[tri[0] as usize],
				positions[tri[1] as usize],
				positions[tri[2] as usize],
				refine_boxes,
			);
			scale_buckets.entry(scale).or_default().push(tri_index);
		}
	}

	if scale_buckets.len() <= 1 {
		let flat_indices: Vec<u32> = indices.iter().flat_map(|tri| *tri).collect();
		let input = uvunwrap::MeshInput {
			seams,
			..uvunwrap::MeshInput::new(positions, &flat_indices)
		};
		let atlas = run_uvunwrap(&[input], packing)?;
		let out = &atlas.meshes[0];

		let new_positions: Vec<[f32; 3]> = out.vertices.iter().map(|v| positions[v.xref as usize]).collect();
		let new_normals = if has_normals {
			out.vertices.iter().map(|v| normals[v.xref as usize]).collect()
		} else {
			Vec::new()
		};
		let new_tangents = if has_tangents {
			out.vertices.iter().map(|v| tangents[v.xref as usize]).collect()
		} else {
			Vec::new()
		};
		let new_colors = if has_colors {
			out.vertices.iter().map(|v| colors[v.xref as usize]).collect()
		} else {
			Vec::new()
		};
		let new_joints = if has_joints {
			out.vertices.iter().map(|v| vert_joints[v.xref as usize]).collect()
		} else {
			Vec::new()
		};
		let new_weights = if has_weights {
			out.vertices.iter().map(|v| vert_weights[v.xref as usize]).collect()
		} else {
			Vec::new()
		};
		let new_parts = if has_parts {
			out.vertices.iter().map(|v| part_names[v.xref as usize].clone()).collect()
		} else {
			Vec::new()
		};
		let new_uvs: Vec<[f32; 2]> = out.vertices.iter().map(|v| v.uv).collect();
		let new_indices: Vec<[u32; 3]> = out.indices.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();

		*positions = new_positions;
		*normals = new_normals;
		*tangents = new_tangents;
		*colors = new_colors;
		*vert_joints = new_joints;
		*vert_weights = new_weights;
		*part_names = new_parts;
		*indices = new_indices;
		return Ok(new_uvs);
	}

	struct BucketMesh {
		scale: f32,
		local_positions: Vec<[f32; 3]>,
		local_indices: Vec<u32>,
		local_seams: Option<Vec<[bool; 3]>>,
		local_to_global: Vec<u32>,
	}

	let mut bucket_meshes: Vec<BucketMesh> = Vec::with_capacity(scale_buckets.len());
	for (scale, tri_indices) in scale_buckets {
		let mut global_to_local: std::collections::HashMap<u32, u32> =
			std::collections::HashMap::new();
		let mut local_positions = Vec::new();
		let mut local_indices = Vec::with_capacity(tri_indices.len() * 3);
		let mut local_to_global = Vec::new();
		let mut local_seams = seams.map(|_| Vec::with_capacity(tri_indices.len()));

		for tri_index in tri_indices {
			let tri = indices[tri_index];
			for &global_vertex in &tri {
				let local_vertex = if let Some(&existing) = global_to_local.get(&global_vertex) {
					existing
				} else {
					let next_local = local_positions.len() as u32;
					global_to_local.insert(global_vertex, next_local);
					local_positions.push(positions[global_vertex as usize]);
					local_to_global.push(global_vertex);
					next_local
				};
				local_indices.push(local_vertex);
			}
			if let (Some(dst_seams), Some(src_seams)) = (local_seams.as_mut(), seams) {
				dst_seams.push(src_seams[tri_index]);
			}
		}

		bucket_meshes.push(BucketMesh {
			scale: scale.max(1) as f32,
			local_positions,
			local_indices,
			local_seams,
			local_to_global,
		});
	}

	let inputs: Vec<uvunwrap::MeshInput<'_>> = bucket_meshes
		.iter()
		.map(|bucket| uvunwrap::MeshInput {
			seams: bucket.local_seams.as_deref(),
			scale: bucket.scale,
			..uvunwrap::MeshInput::new(&bucket.local_positions, &bucket.local_indices)
		})
		.collect();

	let atlas = run_uvunwrap(&inputs, packing)?;

	let total_vertices: usize = atlas.meshes.iter().map(|m| m.vertices.len()).sum();
	let total_triangles: usize = atlas.meshes.iter().map(|m| m.indices.len() / 3).sum();
	let mut new_positions = Vec::with_capacity(total_vertices);
	let mut new_normals = Vec::with_capacity(if has_normals { total_vertices } else { 0 });
	let mut new_tangents = Vec::with_capacity(if has_tangents { total_vertices } else { 0 });
	let mut new_colors = Vec::with_capacity(if has_colors { total_vertices } else { 0 });
	let mut new_joints = Vec::with_capacity(if has_joints { total_vertices } else { 0 });
	let mut new_weights = Vec::with_capacity(if has_weights { total_vertices } else { 0 });
	let mut new_parts = Vec::with_capacity(if has_parts { total_vertices } else { 0 });
	let mut new_uvs = Vec::with_capacity(total_vertices);
	let mut new_indices = Vec::with_capacity(total_triangles);

	for (bucket, out_mesh) in bucket_meshes.iter().zip(atlas.meshes.iter()) {
		let vertex_offset = new_positions.len() as u32;
		for vertex in &out_mesh.vertices {
			let original_index = bucket.local_to_global[vertex.xref as usize] as usize;
			new_positions.push(positions[original_index]);
			if has_normals {
				new_normals.push(normals[original_index]);
			}
			if has_tangents {
				new_tangents.push(tangents[original_index]);
			}
			if has_colors {
				new_colors.push(colors[original_index]);
			}
			if has_joints {
				new_joints.push(vert_joints[original_index]);
			}
			if has_weights {
				new_weights.push(vert_weights[original_index]);
			}
			if has_parts {
				new_parts.push(part_names[original_index].clone());
			}
			new_uvs.push(vertex.uv);
		}
		for tri in out_mesh.indices.chunks_exact(3) {
			new_indices.push([
				vertex_offset + tri[0],
				vertex_offset + tri[1],
				vertex_offset + tri[2],
			]);
		}
	}

	*positions = new_positions;
	*normals = new_normals;
	*tangents = new_tangents;
	*colors = new_colors;
	*vert_joints = new_joints;
	*vert_weights = new_weights;
	*part_names = new_parts;
	*indices = new_indices;
	Ok(new_uvs)
}

/// Pure-Rust triplanar 6-face packed chart UV unwrap.
/// Assigns each triangle to a dominant signed axis chart (+X, -X, +Y, -Y, +Z, -Z),
/// duplicates vertices shared across different charts, and packs charts into a 3×2 atlas.
#[allow(clippy::too_many_arguments)]
pub(crate) fn box_uv_unwrap(
	positions: &mut Vec<[f32; 3]>,
	normals: &mut Vec<[f32; 3]>,
	tangents: &mut Vec<[f32; 4]>,
	colors: &mut Vec<[f32; 3]>,
	vert_joints: &mut Vec<[u16; 4]>,
	vert_weights: &mut Vec<[f32; 4]>,
	part_names: &mut Vec<String>,
	indices: &mut Vec<[u32; 3]>,
) -> Vec<[f32; 2]> {
	use std::collections::HashMap;
	let mut bmin = [f32::INFINITY; 3];
	let mut bmax = [f32::NEG_INFINITY; 3];
	for p in positions.iter() {
		for axis in 0..3 {
			bmin[axis] = bmin[axis].min(p[axis]);
			bmax[axis] = bmax[axis].max(p[axis]);
		}
	}
	let ext = [
		(bmax[0] - bmin[0]).max(1e-6),
		(bmax[1] - bmin[1]).max(1e-6),
		(bmax[2] - bmin[2]).max(1e-6),
	];

	let project_uv = |pos: [f32; 3], face: usize| -> [f32; 2] {
		let (local_u, local_v) = match face {
			0 => (1.0 - (pos[2] - bmin[2]) / ext[2], (pos[1] - bmin[1]) / ext[1]), // +X
			1 => ((pos[2] - bmin[2]) / ext[2], (pos[1] - bmin[1]) / ext[1]),       // -X
			2 => ((pos[0] - bmin[0]) / ext[0], 1.0 - (pos[2] - bmin[2]) / ext[2]), // +Y
			3 => ((pos[0] - bmin[0]) / ext[0], (pos[2] - bmin[2]) / ext[2]),       // -Y
			4 => ((pos[0] - bmin[0]) / ext[0], (pos[1] - bmin[1]) / ext[1]),       // +Z
			_ => (1.0 - (pos[0] - bmin[0]) / ext[0], (pos[1] - bmin[1]) / ext[1]), // -Z
		};
		let col = (face % 3) as f32;
		let row = (face / 3) as f32;
		let cell_w = 1.0 / 3.0;
		let cell_h = 0.5;
		let pad = 0.02;
		[
			col * cell_w + pad + local_u.clamp(0.0, 1.0) * (cell_w - 2.0 * pad),
			row * cell_h + pad + local_v.clamp(0.0, 1.0) * (cell_h - 2.0 * pad),
		]
	};

	let old_positions = std::mem::take(positions);
	let old_normals = std::mem::take(normals);
	let old_tangents = std::mem::take(tangents);
	let old_colors = std::mem::take(colors);
	let old_joints = std::mem::take(vert_joints);
	let old_weights = std::mem::take(vert_weights);
	let old_parts = std::mem::take(part_names);
	let old_indices = std::mem::take(indices);

	let mut remap: HashMap<(u32, usize), u32> = HashMap::new();
	let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(old_positions.len());

	for tri in old_indices {
		let a = old_positions[tri[0] as usize];
		let b = old_positions[tri[1] as usize];
		let c = old_positions[tri[2] as usize];
		let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
		let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
		let nx = ab[1] * ac[2] - ab[2] * ac[1];
		let ny = ab[2] * ac[0] - ab[0] * ac[2];
		let nz = ab[0] * ac[1] - ab[1] * ac[0];
		let ax = nx.abs();
		let ay = ny.abs();
		let az = nz.abs();
		let face = if ax >= ay && ax >= az {
			if nx >= 0.0 { 0 } else { 1 }
		} else if ay >= az {
			if ny >= 0.0 { 2 } else { 3 }
		} else if nz >= 0.0 {
			4
		} else {
			5
		};

		let mut new_tri = [0u32; 3];
		for corner in 0..3 {
			let old_index = tri[corner];
			let key = (old_index, face);
			new_tri[corner] = if let Some(&new_index) = remap.get(&key) {
				new_index
			} else {
				let new_index = positions.len() as u32;
				remap.insert(key, new_index);
				let oi = old_index as usize;
				let pos = old_positions[oi];
				positions.push(pos);
				uvs.push(project_uv(pos, face));
				if !old_normals.is_empty() {
					normals.push(old_normals[oi]);
				}
				if !old_tangents.is_empty() {
					tangents.push(old_tangents[oi]);
				}
				colors.push(old_colors[oi]);
				if !old_joints.is_empty() {
					vert_joints.push(old_joints[oi]);
					vert_weights.push(old_weights[oi]);
				}
				if !old_parts.is_empty() {
					part_names.push(old_parts[oi].clone());
				}
				new_index
			};
		}
		indices.push(new_tri);
	}
	uvs
}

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

#[allow(unused_doc_comments)] // `///` lines above `register(...)` are extracted by `docs.rs` for `ulam --builtins`.
pub(super) fn register_sdf<'t>(env: &mut Environment<'t>) {
	register(
		env,
		"sdf_mesh",
		vec![
			Parameter {
				name: nospan("min"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("max"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("res"),
				ty: nospan(SdfResArg::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(64))),
			},
			Parameter {
				name: nospan("eval_sdf"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(vec3::expected_type())],
						return_type: Box::new(nospan(f32::expected_type())),
					},
					alias: None,
				}),
				default: None,
			},
			Parameter {
				name: nospan("shade"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(vec3::expected_type()), nospan(vec3::expected_type())],
						return_type: Box::new(nospan(rgb3::expected_type())),
					},
					alias: None,
				}),
				default: None,
			},
			Parameter {
				name: nospan("res_x"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("res_y"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("res_z"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("refine"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Type::anonymous(TypeKind::Record(vec![
						("min", nospan(vec3::expected_type())),
						("max", nospan(vec3::expected_type())),
						("scale", nospan(usize::expected_type())),
					])),
				))))),
				default: Some(nospan(crate::ast::Expr::List(vec![]))),
			},
			Parameter {
				name: nospan("ao_steps"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("ao_radius"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.08))),
			},
			Parameter {
				name: nospan("ao_strength"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(1.0))),
			},
			Parameter {
				name: nospan("unwrap"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String(String::new()))),
			},
		],
		Rc::<Surface>::expected_type(),
		|env, args: &mut Args| {
			let vec3(min) = args.get::<vec3>("min")?;
			let vec3(max) = args.get::<vec3>("max")?;
			let res_arg = args.get_or("res", SdfResArg::Isotropic(64))?;
			let eval_sdf = args.get::<Value>("eval_sdf")?;
			let shade = args.get::<Value>("shade")?;
			let res_x = args.named::<usize>("res_x")?;
			let res_y = args.named::<usize>("res_y")?;
			let res_z = args.named::<usize>("res_z")?;
			let refine_vals = args.get_or("refine", Vec::<Value>::new())?;
			let ao_steps = args.get_or("ao_steps", 0usize)?;
			let ao_radius = args.get_or("ao_radius", 0.08f32)?;
			let ao_strength = args.get_or("ao_strength", 1.0f32)?;
			let unwrap_mode = args.get_or("unwrap", String::new())?;
			let span = args.call_span;

			#[derive(Clone, Copy, PartialEq, Eq)]
			enum UnwrapMode {
				None,
				Box,
				UvUnwrap,
			}
			let unwrap_mode_parsed = match unwrap_mode.as_str() {
				"" => UnwrapMode::None,
				"box" => UnwrapMode::Box,
				"uvunwrap" => UnwrapMode::UvUnwrap,
				_ => {
					return Err(TypeError::Mismatch {
						expected: Spanned::new(
							Type {
								kind: TypeKind::String,
								alias: Some("unwrap mode (\"\" | \"box\" | \"uvunwrap\")"),
							},
							span,
						),
						actual: Spanned::new(Type::anonymous(TypeKind::String), span),
					});
				},
			};

			let mut refine_boxes = Vec::with_capacity(refine_vals.len());
			let refine_record_ty = Type::anonymous(TypeKind::Record(vec![
				("min", nospan(vec3::expected_type())),
				("max", nospan(vec3::expected_type())),
				("scale", nospan(usize::expected_type())),
			]));
			for rv in &refine_vals {
				match rv {
					Value::Record(fields) => {
						let available: Vec<&'t str> = fields.iter().map(|(k, _)| *k).collect();
						let min_v = fields.iter().find(|(k, _)| *k == "min").map(|(_, v)| v).ok_or_else(|| {
							TypeError::MissingField {
								field_name: "min",
								available: available.clone(),
								similar: None,
								base_span: span,
								field_span: span,
							}
						})?;
						let max_v = fields.iter().find(|(k, _)| *k == "max").map(|(_, v)| v).ok_or_else(|| {
							TypeError::MissingField {
								field_name: "max",
								available: available.clone(),
								similar: None,
								base_span: span,
								field_span: span,
							}
						})?;
						let scale_v = fields.iter().find(|(k, _)| *k == "scale").map(|(_, v)| v);
						let vec3(r_min) = vec3::from_value(min_v, span)?;
						let vec3(r_max) = vec3::from_value(max_v, span)?;
						let scale = match scale_v {
							Some(sv) => usize::from_value(sv, span)?,
							None => 2,
						};
						refine_boxes.push(crate::sdf::SdfRefineBox {
							min: r_min,
							max: r_max,
							scale,
						});
					}
					other => {
						return Err(TypeError::Mismatch {
							expected: nospan(refine_record_ty.clone()),
							actual: Spanned::new(other.type_of(), span),
						});
					}
				}
			}

			let mut res_counts = match res_arg {
				SdfResArg::Isotropic(r) => crate::sdf::isotropic_grid_resolution(min, max, r),
				SdfResArg::Anisotropic(counts) => counts,
			};
			if let Some(rx) = res_x {
				res_counts[0] = rx;
			}
			if let Some(ry) = res_y {
				res_counts[1] = ry;
			}
			if let Some(rz) = res_z {
				res_counts[2] = rz;
			}

			let region_grid = crate::eval::interval::compile_sdf_regions(&eval_sdf, min, max, res_counts);
			let compiled_sdf = if region_grid.is_none() && !crate::eval::jit::disabled() {
				Some(crate::eval::jit::compile_closure_checked(&eval_sdf).map_err(|reason| {
					TypeError::JitCompileError {
						context: "sdf_mesh(eval_sdf)",
						reason,
						span,
					}
				})?)
			} else {
				None
			};
			let jit_sdf = match region_grid.as_ref() {
				Some(reg) => crate::sdf::SdfJit::with_regions(reg),
				None => compiled_sdf.as_ref().and_then(crate::sdf::SdfJit::new),
			};
			let mut eval_error: Option<TypeError<'t>> = None;

			let mesh = crate::sdf::extract_dual_contouring_refined(
				min,
				max,
				res_counts,
				&refine_boxes,
				jit_sdf.as_ref(),
				|p| {
				if eval_error.is_some() {
					return 1.0;
				}
				let pos_val = Value::Record(Rc::new(vec![
					("x", Value::Float(p[0])),
					("y", Value::Float(p[1])),
					("z", Value::Float(p[2])),
				]));
				match env.invoke_callable(
					Spanned::new(eval_sdf.clone(), span),
					&[EvaluatedArg {
						name: None,
						value: Spanned::new(pos_val, span),
						span,
					}],
					span,
				) {
					Ok(val) => match f32::from_value(&val, span) {
						Ok(d) => d,
						Err(err) => {
							eval_error = Some(err);
							1.0
						}
					},
					Err(err) => {
						eval_error = Some(err);
						1.0
					}
				}
			});
			if let Some(err) = eval_error {
				return Err(err);
			}

			let mut positions = mesh.positions;
			let mut normals: Vec<[f32; 3]> = Vec::new();
			let mut has_custom_normals = false;
			let mut tangents: Vec<[f32; 4]> = Vec::new();
			let mut has_custom_tangents = false;
			let mut vert_joints: Vec<[u16; 4]> = Vec::new();
			let mut vert_weights: Vec<[f32; 4]> = Vec::new();
			let mut has_skin = false;
			let mut colors = Vec::with_capacity(positions.len());
			let mut roughnesses: Vec<f32> = Vec::with_capacity(positions.len());
			let mut metallics: Vec<f32> = Vec::with_capacity(positions.len());
			let mut has_pbr_attrs = false;
			let mut part_names: Vec<String> = Vec::new();
			let mut has_parts = false;

			for (i, (&pos, &norm)) in positions.clone().iter().zip(mesh.normals.iter()).enumerate() {
				let pos_val = Value::Record(Rc::new(vec![
					("x", Value::Float(pos[0])),
					("y", Value::Float(pos[1])),
					("z", Value::Float(pos[2])),
				]));
				let norm_val = Value::Record(Rc::new(vec![
					("x", Value::Float(norm[0])),
					("y", Value::Float(norm[1])),
					("z", Value::Float(norm[2])),
				]));
				let shaded = env.invoke_callable(
					Spanned::new(shade.clone(), span),
					&[
						EvaluatedArg {
							name: None,
							value: Spanned::new(pos_val, span),
							span,
						},
						EvaluatedArg {
							name: None,
							value: Spanned::new(norm_val, span),
							span,
						},
					],
					span,
				)?;
				let mut v_rough = 0.6f32;
				let mut v_metal = 0.0f32;
				let mut v_part: Option<String> = None;
				let col = match shaded {
					Value::Record(ref fields) => {
						if let Some((_, pos_override)) = fields.iter().find(|(k, _)| *k == "position") {
							let vec3(new_p) = vec3::from_value(pos_override, span)?;
							positions[i] = new_p;
						}
						if let Some((_, norm_override)) = fields.iter().find(|(k, _)| *k == "normal") {
							let vec3(new_n) = vec3::from_value(norm_override, span)?;
							if !has_custom_normals {
								has_custom_normals = true;
								normals.extend_from_slice(&mesh.normals[..i]);
							}
							let len = (new_n[0] * new_n[0] + new_n[1] * new_n[1] + new_n[2] * new_n[2]).sqrt();
							normals.push(if len > 1e-8 {
								[new_n[0] / len, new_n[1] / len, new_n[2] / len]
							} else {
								norm
							});
						} else if has_custom_normals {
							normals.push(norm);
						}
						let effective_normal = if has_custom_normals {
							normals[i]
						} else {
							norm
						};
						if let Some((_, tangent_override)) = fields.iter().find(|(k, _)| *k == "tangent") {
							let vec3(raw_tangent) = vec3::from_value(tangent_override, span)?;
							if !has_custom_tangents {
								has_custom_tangents = true;
								for prev_index in 0..i {
									let prev_normal = if has_custom_normals {
										normals[prev_index]
									} else {
										mesh.normals[prev_index]
									};
									tangents.push(orthogonal_tangent_vec4([1.0, 0.0, 0.0], prev_normal));
								}
							}
							tangents.push(orthogonal_tangent_vec4(raw_tangent, effective_normal));
						} else if has_custom_tangents {
							tangents.push(orthogonal_tangent_vec4([1.0, 0.0, 0.0], effective_normal));
						}
						if let (Some((_, jv)), Some((_, wv))) = (
							fields.iter().find(|(k, _)| *k == "joints"),
							fields.iter().find(|(k, _)| *k == "weights"),
						) {
							let (Value::Record(jf), Value::Record(wf)) = (jv, wv) else {
								return Err(TypeError::Mismatch {
									expected: nospan(Type::anonymous(TypeKind::Integer)),
									actual: Spanned::new(jv.type_of(), span),
								});
							};
							if !has_skin {
								has_skin = true;
								vert_joints.resize(i, [0, 0, 0, 0]);
								vert_weights.resize(i, [1.0, 0.0, 0.0, 0.0]);
							}
							vert_joints.push([
								extract::<i64>(jf, "j0", span)?.max(0) as u16,
								extract::<i64>(jf, "j1", span)?.max(0) as u16,
								extract::<i64>(jf, "j2", span)?.max(0) as u16,
								extract::<i64>(jf, "j3", span)?.max(0) as u16,
							]);
							vert_weights.push([
								extract::<f32>(wf, "w0", span)?,
								extract::<f32>(wf, "w1", span)?,
								extract::<f32>(wf, "w2", span)?,
								extract::<f32>(wf, "w3", span)?,
							]);
						} else if let Some((_, jv)) = fields.iter().find(|(k, _)| *k == "joint") {
							let j = i64::from_value(jv, span)?.max(0) as u16;
							if !has_skin {
								has_skin = true;
								vert_joints.resize(i, [0, 0, 0, 0]);
								vert_weights.resize(i, [1.0, 0.0, 0.0, 0.0]);
							}
							vert_joints.push([j, 0, 0, 0]);
							vert_weights.push([1.0, 0.0, 0.0, 0.0]);
						} else if has_skin {
							vert_joints.push([0, 0, 0, 0]);
							vert_weights.push([1.0, 0.0, 0.0, 0.0]);
						}
						if let Some((_, r_val)) = fields.iter().find(|(k, _)| *k == "roughness") {
							v_rough = f32::from_value(r_val, span)?.clamp(0.0, 1.0);
							has_pbr_attrs = true;
						}
						if let Some((_, m_val)) = fields.iter().find(|(k, _)| *k == "metallic") {
							v_metal = f32::from_value(m_val, span)?.clamp(0.0, 1.0);
							has_pbr_attrs = true;
						}
						if let Some((_, part_val)) = fields.iter().find(|(k, _)| *k == "part") {
							let p_name = String::from_value(part_val, span)?;
							if !p_name.is_empty() {
								if !has_parts {
									has_parts = true;
									part_names.resize(i, String::new());
								}
								v_part = Some(p_name);
							}
						}
						if let Some((_, col_val)) = fields.iter().find(|(k, _)| *k == "color") {
							let rgb3(c) = rgb3::from_value(col_val, span)?;
							c
						} else {
							let rgb3(c) = rgb3::from_value(&shaded, span)?;
							c
						}
					}
					_ => return Err(TypeError::Mismatch {
						expected: nospan(rgb3::expected_type()),
						actual: Spanned::new(shaded.type_of(), span),
					}),
				};
				colors.push(col);
				roughnesses.push(v_rough);
				metallics.push(v_metal);
				if has_parts {
					part_names.push(v_part.unwrap_or_default());
				}
			}

			if ao_steps > 0 && ao_radius > 0.0 && ao_strength > 0.0 && !positions.is_empty() {
				if let Some(ref reg) = region_grid {
					use rayon::prelude::*;
					let ao_factors: Vec<f32> = (0..positions.len())
						.into_par_iter()
						.map(|vi| {
							let n = if has_custom_normals { normals[vi] } else { mesh.normals[vi] };
							sdf_normal_ao(positions[vi], n, ao_steps, ao_radius, ao_strength, |p| reg.eval_at(p))
						})
						.collect();
					for (color, ao) in colors.iter_mut().zip(ao_factors.into_iter()) {
						color[0] *= ao;
						color[1] *= ao;
						color[2] *= ao;
					}
				} else if let Some(ref compiled) = compiled_sdf
					&& compiled.input_slots() == 3
					&& compiled.float_output_slots() == Some(1)
					&& let (Some(sx), Some(sy), Some(sz)) = (
						compiled.record_float_field_slot(0, "x"),
						compiled.record_float_field_slot(0, "y"),
						compiled.record_float_field_slot(0, "z"),
					)
				{
					use rayon::prelude::*;
					let ao_factors: Vec<f32> = (0..positions.len())
						.into_par_iter()
						.map(|vi| {
							let n = if has_custom_normals { normals[vi] } else { mesh.normals[vi] };
							sdf_normal_ao(positions[vi], n, ao_steps, ao_radius, ao_strength, |p| {
								let mut buf = [0u64; 4];
								buf[sx] = p[0].to_bits() as u64;
								buf[sy] = p[1].to_bits() as u64;
								buf[sz] = p[2].to_bits() as u64;
								compiled.call_raw(&mut buf);
								f32::from_bits(buf[0] as u32)
							})
						})
						.collect();
					for (color, ao) in colors.iter_mut().zip(ao_factors.into_iter()) {
						color[0] *= ao;
						color[1] *= ao;
						color[2] *= ao;
					}
				} else {
					let mut ao_eval_error: Option<TypeError<'t>> = None;
					for vi in 0..positions.len() {
						let n = if has_custom_normals { normals[vi] } else { mesh.normals[vi] };
						let ao = sdf_normal_ao(positions[vi], n, ao_steps, ao_radius, ao_strength, |p| {
							if ao_eval_error.is_some() {
								return ao_radius;
							}
							let pos_val = Value::Record(Rc::new(vec![
								("x", Value::Float(p[0])),
								("y", Value::Float(p[1])),
								("z", Value::Float(p[2])),
							]));
							match env.invoke_callable(
								Spanned::new(eval_sdf.clone(), span),
								&[EvaluatedArg {
									name: None,
									value: Spanned::new(pos_val, span),
									span,
								}],
								span,
							) {
								Ok(val) => match f32::from_value(&val, span) {
									Ok(d) => d,
									Err(err) => {
										ao_eval_error = Some(err);
										ao_radius
									},
								},
								Err(err) => {
									ao_eval_error = Some(err);
									ao_radius
								},
							}
						});
						if let Some(err) = ao_eval_error {
							return Err(err);
						}
						colors[vi][0] *= ao;
						colors[vi][1] *= ao;
						colors[vi][2] *= ao;
					}
				}
			}

			let mut indices = mesh.indices;
			let (uvs, texture) = match unwrap_mode_parsed {
				UnwrapMode::Box => {
					let box_uvs = box_uv_unwrap(
						&mut positions,
						&mut normals,
						&mut tangents,
						&mut colors,
						&mut vert_joints,
						&mut vert_weights,
						&mut part_names,
						&mut indices,
					);
					(box_uvs, None)
				},
				UnwrapMode::UvUnwrap => {
					let chart_uvs = uvunwrap_uv_unwrap(
						&mut positions,
						&mut normals,
						&mut tangents,
						&mut colors,
						&mut vert_joints,
						&mut vert_weights,
						&mut part_names,
						&mut indices,
						None,
						&refine_boxes,
						uvunwrap::Packing::Shape,
					)
					.map_err(|_| TypeError::Mismatch {
						expected: Spanned::new(
							Type {
								kind: TypeKind::Surface,
								alias: Some("valid mesh for uvunwrap"),
							},
							span,
						),
						actual: Spanned::new(Type::anonymous(TypeKind::Surface), span),
					})?;
					(chart_uvs, None)
				},
				UnwrapMode::None if has_pbr_attrs => {
					const LUT_SIZE: usize = 32;
					let mut mr_rgb = Vec::with_capacity(LUT_SIZE * LUT_SIZE * 3);
					for iy in 0..LUT_SIZE {
						let m_byte = ((iy as f32 / (LUT_SIZE - 1) as f32) * 255.0).round() as u8;
						for ix in 0..LUT_SIZE {
							let r_byte = ((ix as f32 / (LUT_SIZE - 1) as f32) * 255.0).round() as u8;
							mr_rgb.push(0);
							mr_rgb.push(r_byte);
							mr_rgb.push(m_byte);
						}
					}
					let uvs = roughnesses
						.iter()
						.zip(metallics.iter())
						.map(|(&r, &m)| [
							(0.5 + r * (LUT_SIZE - 1) as f32) / LUT_SIZE as f32,
							(0.5 + m * (LUT_SIZE - 1) as f32) / LUT_SIZE as f32,
						])
						.collect();
					let tex = Rc::new(crate::surface::TextureData {
						width: LUT_SIZE as u32,
						height: LUT_SIZE as u32,
						rgb: None,
						alpha: None,
						normal_rgb: None,
						metallic_roughness_rgb: Some(mr_rgb),
						biome_mask: None,
						occlusion: None,
						emissive_rgb: None,
					});
					(uvs, Some(tex))
				},
				UnwrapMode::None => (Vec::new(), None),
			};

			let sdf_info = Some(crate::surface::SdfGridInfo {
				res: mesh.grid_res,
				min_voxel: mesh.min_voxel,
				max_voxel: mesh.max_voxel,
			});

			let submeshes = if has_parts {
				use std::collections::HashMap;
				let mut group_order: Vec<String> = Vec::new();
				let mut group_map: HashMap<String, usize> = HashMap::new();
				let mut group_tris: Vec<Vec<[u32; 3]>> = Vec::new();

				for tri in &indices {
					let p_name = &part_names[tri[0] as usize];
					let g_idx = if let Some(&idx) = group_map.get(p_name) {
						idx
					} else {
						let idx = group_order.len();
						group_order.push(p_name.clone());
						group_map.insert(p_name.clone(), idx);
						group_tris.push(Vec::new());
						idx
					};
					group_tris[g_idx].push(*tri);
				}

				let mut out = Vec::with_capacity(group_order.len());
				for (g_idx, name) in group_order.into_iter().enumerate() {
					let mut vert_remap: HashMap<u32, u32> = HashMap::new();
					let mut sub_pos = Vec::new();
					let mut sub_norm = Vec::new();
					let mut sub_tang = Vec::new();
					let mut sub_col = Vec::new();
					let mut sub_uv = Vec::new();
					let mut sub_joints = Vec::new();
					let mut sub_weights = Vec::new();
					let mut sub_indices = Vec::with_capacity(group_tris[g_idx].len());

					for tri in &group_tris[g_idx] {
						let mut remapped = [0u32; 3];
						for k in 0..3 {
							let old_v = tri[k];
							remapped[k] = if let Some(&nv) = vert_remap.get(&old_v) {
								nv
							} else {
								let nv = sub_pos.len() as u32;
								vert_remap.insert(old_v, nv);
								let oi = old_v as usize;
								sub_pos.push(positions[oi]);
								if !normals.is_empty() {
									sub_norm.push(normals[oi]);
								}
								if !tangents.is_empty() {
									sub_tang.push(tangents[oi]);
								}
								sub_col.push(colors[oi]);
								if !uvs.is_empty() {
									sub_uv.push(uvs[oi]);
								}
								if !vert_joints.is_empty() {
									sub_joints.push(vert_joints[oi]);
									sub_weights.push(vert_weights[oi]);
								}
								nv
							};
						}
						sub_indices.push(remapped);
					}

					let mut mat = crate::surface::PbrMaterial::default();
					if !name.is_empty() {
						mat.name = Some(name);
					}
					out.push(crate::surface::SubMesh {
						positions: sub_pos,
						normals: sub_norm,
						tangents: sub_tang,
						colors: sub_col,
						uvs: sub_uv,
						biome_weights: Vec::new(),
						joints: sub_joints,
						weights: sub_weights,
						skin_index: None,
						indices: sub_indices,
						material: mat,
						texture: texture.clone(),
						sdf_info,
						instance_transforms: Vec::new(),
						instance_colors: Vec::new(),
						instance_normals: Vec::new(),
						instance_joints: Vec::new(),
						instance_weights: Vec::new(),
						zones: Vec::new(),
					});
				}
				out
			} else {
				vec![crate::surface::SubMesh {
					positions,
					normals,
					tangents,
					colors,
					uvs,
					biome_weights: Vec::new(),
					joints: vert_joints,
					weights: vert_weights,
					skin_index: None,
					indices,
					material: crate::surface::PbrMaterial::default(),
					texture,
					sdf_info,
					instance_transforms: Vec::new(),
					instance_colors: Vec::new(),
					instance_normals: Vec::new(),
					instance_joints: Vec::new(),
					instance_weights: Vec::new(),
					zones: Vec::new(),
				}]
			};

			Ok(Value::Surface(Rc::new(Surface {
				submeshes,
				joints: Vec::new(),
				skins: Vec::new(),
				placements: Vec::new(),
			})))
		},
	);

	/// Evaluates the signed distance from `p` to a tubular `curve` sampled into `segments`
	/// tapered capsule segments, with radius `radius(t)` evaluated along `t` in `[0, 1]`.
	register(
		env,
		"sdf_tube",
		vec![
			Parameter {
				name: nospan("p"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("curve"),
				ty: nospan(Rc::<CubicPath>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("radius"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(f32::expected_type())],
						return_type: Box::new(nospan(f32::expected_type())),
					},
					alias: None,
				}),
				default: None,
			},
			Parameter {
				name: nospan("segments"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(8))),
			},
		],
		f32::expected_type(),
		|env, args: &mut Args| {
			let vec3(p) = args.get::<vec3>("p")?;
			let curve = args.get::<Rc<CubicPath>>("curve")?;
			let radius_fn = args.get::<Value>("radius")?;
			let segments = args.get_or("segments", 8usize)?.clamp(1, 128);
			let span = args.call_span;
			let mut pts = Vec::with_capacity(segments + 1);
			let mut radii = Vec::with_capacity(segments + 1);
			for i in 0..=segments {
				let t = i as f32 / segments as f32;
				pts.push(curve.eval(t).0);
				let r_val = env.invoke_callable(
					Spanned::new(radius_fn.clone(), span),
					&[EvaluatedArg {
						name: None,
						value: Spanned::new(Value::Float(t), span),
						span,
					}],
					span,
				)?;
				radii.push(f32::from_value(&r_val, span)?);
			}
			Ok(Value::Float(sdf_capsule_chain_core(p, &pts, &radii)))
		},
	);

	/// Evaluates `eval(p)` only when the sphere distance `length(p - center) - radius`
	/// is at most `margin`; otherwise returns that conservative lower-bound distance directly.
	/// Useful for skipping heavy SDF subtrees (limbs, paws, facial details) far from `p`.
	register(
		env,
		"sdf_bounded",
		vec![
			Parameter {
				name: nospan("p"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("center"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("radius"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("eval"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(vec3::expected_type())],
						return_type: Box::new(nospan(f32::expected_type())),
					},
					alias: None,
				}),
				default: None,
			},
			Parameter {
				name: nospan("margin"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.08))),
			},
		],
		f32::expected_type(),
		|env, args: &mut Args| {
			let vec3(p) = args.get::<vec3>("p")?;
			let vec3(center) = args.get::<vec3>("center")?;
			let radius = args.get::<f32>("radius")?;
			let eval_fn = args.get::<Value>("eval")?;
			let margin = args.get_or("margin", 0.08f32)?;
			let dx = p[0] - center[0];
			let dy = p[1] - center[1];
			let dz = p[2] - center[2];
			let d_bound = (dx * dx + dy * dy + dz * dz).sqrt() - radius;
			if d_bound > margin {
				return Ok(Value::Float(d_bound));
			}
			let span = args.call_span;
			let p_val = Value::Record(Rc::new(vec![
				("x", Value::Float(p[0])),
				("y", Value::Float(p[1])),
				("z", Value::Float(p[2])),
			]));
			let out = env.invoke_callable(
				Spanned::new(eval_fn, span),
				&[EvaluatedArg {
					name: None,
					value: Spanned::new(p_val, span),
					span,
				}],
				span,
			)?;
			Ok(Value::Float(f32::from_value(&out, span)?))
		},
	);

	/// Evaluates `eval(p)` only when the signed distance from `p` to the axis-aligned box
	/// `[min_corner, max_corner]` is at most `margin`; otherwise returns that conservative
	/// lower-bound distance directly.
	register(
		env,
		"sdf_bounded_box",
		vec![
			Parameter {
				name: nospan("p"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("min_corner"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("max_corner"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("eval"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(vec3::expected_type())],
						return_type: Box::new(nospan(f32::expected_type())),
					},
					alias: None,
				}),
				default: None,
			},
			Parameter {
				name: nospan("margin"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.08))),
			},
		],
		f32::expected_type(),
		|env, args: &mut Args| {
			let vec3(p) = args.get::<vec3>("p")?;
			let vec3(min_c) = args.get::<vec3>("min_corner")?;
			let vec3(max_c) = args.get::<vec3>("max_corner")?;
			let eval_fn = args.get::<Value>("eval")?;
			let margin = args.get_or("margin", 0.08f32)?;
			let d_bound = aabb_signed_distance(p, min_c, max_c);
			if d_bound > margin {
				return Ok(Value::Float(d_bound));
			}
			let span = args.call_span;
			let p_val = Value::Record(Rc::new(vec![
				("x", Value::Float(p[0])),
				("y", Value::Float(p[1])),
				("z", Value::Float(p[2])),
			]));
			let out = env.invoke_callable(
				Spanned::new(eval_fn, span),
				&[EvaluatedArg {
					name: None,
					value: Spanned::new(p_val, span),
					span,
				}],
				span,
			)?;
			Ok(Value::Float(f32::from_value(&out, span)?))
		},
	);

	/// Evaluates `eval_sdf` on a `res × res` 2D cross-section plane (`"yz"` at `x = offset`,
	/// `"xz"` at `y = offset`, or `"xy"` at `z = offset`), saves a color-coded PNG with iso-distance
	/// contours and a crisp zero-isosurface highlight, and returns the written file path.
	register(
		env,
		"sdf_slice",
		vec![
			Parameter {
				name: nospan("eval_sdf"),
				ty: nospan(Type {
					kind: TypeKind::Function {
						parameter_types: vec![nospan(vec3::expected_type())],
						return_type: Box::new(nospan(f32::expected_type())),
					},
					alias: None,
				}),
				default: None,
			},
			Parameter {
				name: nospan("plane"),
				ty: nospan(String::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("offset"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("min"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("max"),
				ty: nospan(vec3::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("res"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(256))),
			},
			Parameter {
				name: nospan("path"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String("slice.png".to_string()))),
			},
		],
		String::expected_type(),
		|env, args: &mut Args| {
			let eval_sdf = args.get::<Value>("eval_sdf")?;
			let plane = args.get::<String>("plane")?;
			let offset = args.get::<f32>("offset")?;
			let vec3(min) = args.get::<vec3>("min")?;
			let vec3(max) = args.get::<vec3>("max")?;
			let resolution = args.get_or("res", 256usize)?.max(1);
			let path = args.get_or("path", "slice.png".to_string())?;
			let span = args.call_span;

			#[derive(Clone, Copy)]
			enum SlicePlane {
				Yz,
				Xz,
				Xy,
			}
			let slice_plane = match plane.as_str() {
				"yz" => SlicePlane::Yz,
				"xz" => SlicePlane::Xz,
				"xy" => SlicePlane::Xy,
				_ => {
					return Err(TypeError::Mismatch {
						expected: Spanned::new(
							Type {
								kind: TypeKind::String,
								alias: Some("slice plane (\"yz\" | \"xz\" | \"xy\")"),
							},
							span,
						),
						actual: Spanned::new(Type::anonymous(TypeKind::String), span),
					});
				},
			};

			let (horizontal_min, horizontal_max, vertical_min, vertical_max) = match slice_plane {
				SlicePlane::Yz => (min[2], max[2], min[1], max[1]),
				SlicePlane::Xz => (min[0], max[0], min[2], max[2]),
				SlicePlane::Xy => (min[0], max[0], min[1], max[1]),
			};
			let point_for_pixel = |px: usize, py: usize| -> [f32; 3] {
				let denom = (resolution - 1).max(1) as f32;
				let u = px as f32 / denom;
				let v = 1.0 - py as f32 / denom;
				let h = horizontal_min + (horizontal_max - horizontal_min) * u;
				let vert = vertical_min + (vertical_max - vertical_min) * v;
				match slice_plane {
					SlicePlane::Yz => [offset, vert, h],
					SlicePlane::Xz => [h, offset, vert],
					SlicePlane::Xy => [h, vert, offset],
				}
			};

			let compiled_sdf = crate::eval::jit::compile_closure(&eval_sdf);
			let distances: Vec<f32> = if let Some(ref compiled) = compiled_sdf
				&& compiled.input_slots() == 3
				&& compiled.float_output_slots() == Some(1)
				&& let (Some(sx), Some(sy), Some(sz)) = (
					compiled.record_float_field_slot(0, "x"),
					compiled.record_float_field_slot(0, "y"),
					compiled.record_float_field_slot(0, "z"),
				)
			{
				use rayon::prelude::*;
				(0..resolution * resolution)
					.into_par_iter()
					.map(|index| {
						let px = index % resolution;
						let py = index / resolution;
						let p = point_for_pixel(px, py);
						let mut buf = [0u64; 4];
						buf[sx] = p[0].to_bits() as u64;
						buf[sy] = p[1].to_bits() as u64;
						buf[sz] = p[2].to_bits() as u64;
						compiled.call_raw(&mut buf);
						f32::from_bits(buf[0] as u32)
					})
					.collect()
			} else {
				let mut values = Vec::with_capacity(resolution * resolution);
				for py in 0..resolution {
					for px in 0..resolution {
						let p = point_for_pixel(px, py);
						let pos_val = Value::Record(Rc::new(vec![
							("x", Value::Float(p[0])),
							("y", Value::Float(p[1])),
							("z", Value::Float(p[2])),
						]));
						let val = env.invoke_callable(
							Spanned::new(eval_sdf.clone(), span),
							&[EvaluatedArg {
								name: None,
								value: Spanned::new(pos_val, span),
								span,
							}],
							span,
						)?;
						values.push(f32::from_value(&val, span)?);
					}
				}
				values
			};

			let extent = (horizontal_max - horizontal_min)
				.abs()
				.max((vertical_max - vertical_min).abs())
				.max(1e-5);
			let rgb = render_sdf_slice_rgb(&distances, resolution, extent);

			let output_path = std::path::Path::new(&path);
			if let Some(parent) = output_path.parent()
				&& !parent.as_os_str().is_empty()
			{
				let _ = std::fs::create_dir_all(parent);
			}
			let file = std::fs::File::create(output_path).map_err(|_| TypeError::Mismatch {
				expected: Spanned::new(
					Type {
						kind: TypeKind::String,
						alias: Some("writable PNG output path"),
					},
					span,
				),
				actual: Spanned::new(Type::anonymous(TypeKind::String), span),
			})?;
			let encoder = image::codecs::png::PngEncoder::new(file);
			image::ImageEncoder::write_image(
				encoder,
				&rgb,
				resolution as u32,
				resolution as u32,
				image::ExtendedColorType::Rgb8,
			)
			.map_err(|_| TypeError::Mismatch {
				expected: Spanned::new(
					Type {
						kind: TypeKind::String,
						alias: Some("valid PNG image encoding"),
					},
					span,
				),
				actual: Spanned::new(Type::anonymous(TypeKind::String), span),
			})?;

			Ok(Value::String(path))
		},
	);

	/// Smoothly unions `surfaces` via BVH-backed signed distance fields (`smin` with radius `blend`)
	/// and extracts a single watertight manifold mesh using dual contouring.
	/// Supports isotropic `res` (scaled automatically by bounding-box aspect ratio), optional
	/// explicit `res_x`/`res_y`/`res_z` overrides, local `refine` boxes, `padding`, uniform `color`,
	/// and submesh `name`.
	register(
		env,
		"smooth_union",
		vec![
			Parameter {
				name: nospan("surfaces"),
				ty: nospan(Vec::<Rc<Surface>>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("blend"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.03))),
			},
			Parameter {
				name: nospan("res"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(96))),
			},
			Parameter {
				name: nospan("res_x"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("res_y"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("res_z"),
				ty: nospan(usize::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("padding"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("refine"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(Type::anonymous(
					TypeKind::Record(vec![
						("min", nospan(vec3::expected_type())),
						("max", nospan(vec3::expected_type())),
						("scale", nospan(usize::expected_type())),
					]),
				)))))),
				default: Some(nospan(crate::ast::Expr::List(Vec::new()))),
			},
			Parameter {
				name: nospan("color"),
				ty: nospan(rgb3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("r", nospan(crate::ast::Expr::Float(-1.0))),
					("g", nospan(crate::ast::Expr::Float(-1.0))),
					("b", nospan(crate::ast::Expr::Float(-1.0))),
				]))),
			},
			Parameter {
				name: nospan("name"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String(String::new()))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_env, args: &mut Args| {
			let surfaces = args.get::<Vec<Rc<Surface>>>("surfaces")?;
			let blend = args.get_or("blend", 0.03f32)?.max(0.0);
			let res = args.get_or("res", 96usize)?.max(4);
			let res_x = args.get_or("res_x", 0usize)?;
			let res_y = args.get_or("res_y", 0usize)?;
			let res_z = args.get_or("res_z", 0usize)?;
			let padding_arg = args.get_or("padding", 0.0f32)?;
			let refine_vals = args.get_or("refine", Vec::<Value>::new())?;
			let rgb3(color_arg) = args.get_or("color", rgb3([-1.0, -1.0, -1.0]))?;
			let name = args.get_or("name", String::new())?;
			let span = args.call_span;

			let mut refine_boxes = Vec::with_capacity(refine_vals.len());
			for rv in &refine_vals {
				if let Value::Record(fields) = rv {
					let min_v = fields.iter().find(|(k, _)| *k == "min").map(|(_, v)| v);
					let max_v = fields.iter().find(|(k, _)| *k == "max").map(|(_, v)| v);
					let scale_v = fields.iter().find(|(k, _)| *k == "scale").map(|(_, v)| v);
					if let (Some(mnv), Some(mxv)) = (min_v, max_v) {
						let vec3(r_min) = vec3::from_value(mnv, span)?;
						let vec3(r_max) = vec3::from_value(mxv, span)?;
						let scale = match scale_v {
							Some(sv) => usize::from_value(sv, span)?,
							None => 2,
						};
						refine_boxes.push(crate::sdf::SdfRefineBox {
							min: r_min,
							max: r_max,
							scale,
						});
					}
				}
			}

			let mut mesh_sdfs = Vec::with_capacity(surfaces.len());
			for surf in &surfaces {
				if let Some(sdf) = crate::surface::MeshSdf::from_surface(surf) {
					mesh_sdfs.push(sdf);
				}
			}
			if mesh_sdfs.is_empty() {
				return Ok(Value::Surface(Rc::new(Surface {
					submeshes: Vec::new(),
					joints: Vec::new(),
					skins: Vec::new(),
					placements: Vec::new(),
				})));
			}

			let mut bmin = [f32::INFINITY; 3];
			let mut bmax = [f32::NEG_INFINITY; 3];
			for sdf in &mesh_sdfs {
				for axis in 0..3 {
					bmin[axis] = bmin[axis].min(sdf.bounds_min[axis]);
					bmax[axis] = bmax[axis].max(sdf.bounds_max[axis]);
				}
			}
			let pad = if padding_arg > 0.0 {
				padding_arg
			} else {
				(blend * 1.5).max(0.02)
			};
			for axis in 0..3 {
				bmin[axis] -= pad;
				bmax[axis] += pad;
			}

			let mut grid_res = crate::sdf::isotropic_grid_resolution(bmin, bmax, res);
			if res_x > 0 {
				grid_res[0] = res_x.max(4);
			}
			if res_y > 0 {
				grid_res[1] = res_y.max(4);
			}
			if res_z > 0 {
				grid_res[2] = res_z.max(4);
			}

			let smin_poly = |a: f32, b: f32, k: f32| -> f32 {
				if k <= 0.0 {
					a.min(b)
				} else {
					let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
					b + (a - b) * h - k * h * (1.0 - h)
				}
			};

			let mesh = crate::sdf::extract_dual_contouring_refined(
				bmin,
				bmax,
				grid_res,
				&refine_boxes,
				None,
				|p| {
					let mut d = mesh_sdfs[0].signed_distance(p);
					for sdf in &mesh_sdfs[1..] {
						let box_d = aabb_signed_distance(p, sdf.bounds_min, sdf.bounds_max);
						if box_d > d + blend {
							continue;
						}
						let di = sdf.signed_distance(p);
						d = smin_poly(d, di, blend);
					}
					d
				},
			);

			let uniform_color = if color_arg[0] >= 0.0 {
				Some(color_arg)
			} else {
				None
			};
			let colors: Vec<[f32; 3]> = if let Some(col) = uniform_color {
				vec![col; mesh.positions.len()]
			} else {
				let inv_w = 1.0 / blend.max(0.005);
				mesh.positions
					.iter()
					.map(|&p| {
						let mut sum = [0.0f32; 3];
						let mut w_total = 0.0f32;
						for sdf in &mesh_sdfs {
							let d = sdf.unsigned_distance(p);
							let w = (-d * inv_w).exp();
							sum[0] += sdf.representative_color[0] * w;
							sum[1] += sdf.representative_color[1] * w;
							sum[2] += sdf.representative_color[2] * w;
							w_total += w;
						}
						if w_total > 1e-8 {
							[sum[0] / w_total, sum[1] / w_total, sum[2] / w_total]
						} else {
							mesh_sdfs[0].representative_color
						}
					})
					.collect()
			};

			let mut surf = Surface::from_mesh_with_biome(
				mesh.positions,
				colors,
				Vec::new(),
				mesh.indices,
			);
			if let Some(sm) = surf.submeshes.first_mut() {
				sm.normals = mesh.normals;
				sm.material.name = if name.is_empty() { None } else { Some(name) };
				sm.sdf_info = Some(crate::surface::SdfGridInfo {
					res: mesh.grid_res,
					min_voxel: mesh.min_voxel,
					max_voxel: mesh.max_voxel,
				});
			}
			Ok(Value::Surface(Rc::new(surf)))
		},
	);

	/// Projects a list of 3D `CubicPath` strokes onto `surface` via BVH closest-point snapping
	/// Projects 3D curve strokes onto `surface` via `parry3d` BVH queries, runs
	/// adaptive local conforming subdivision near narrow strokes, and sculpts
	/// creases (`depth < 0`) or ridges (`depth > 0`) along each projected polyline.
	/// Each stroke record accepts `(curve, width, depth[, samples, max_dist, mirror_x, end_taper, max_subdiv, target_edge])`.
	register(
		env,
		"sculpt_curves",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("curves"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Type::anonymous(TypeKind::Record(vec![
						("curve", nospan(Rc::<CubicPath>::expected_type())),
						("width", nospan(f32::expected_type())),
						("depth", nospan(f32::expected_type())),
					])),
				))))),
				default: None,
			},
			Parameter {
				name: nospan("recompute_normals"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(true))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_env, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let curve_vals = args.get::<Vec<Value>>("curves")?;
			let recompute_normals = args.get_or("recompute_normals", true)?;
			let span = args.call_span;

			let mut specs = Vec::with_capacity(curve_vals.len());
			for cv in &curve_vals {
				let Value::Record(fields) = cv else { continue; };
				let get_field = |k: &str| fields.iter().find(|(fk, _)| *fk == k).map(|(_, v)| v);
				let Some(curve_v) = get_field("curve") else { continue; };
				let curve = Rc::<CubicPath>::from_value(curve_v, span)?;
				let width = match get_field("width") {
					Some(v) => f32::from_value(v, span)?.max(0.0005),
					None => 0.015,
				};
				let depth = match get_field("depth") {
					Some(v) => f32::from_value(v, span)?,
					None => -0.005,
				};
				let samples = match get_field("samples") {
					Some(v) => usize::from_value(v, span)?.clamp(2, 128),
					None => 20,
				};
				let max_dist = match get_field("max_dist") {
					Some(v) => f32::from_value(v, span)?.max(0.001),
					None => 0.25,
				};
				let mirror_x = match get_field("mirror_x") {
					Some(v) => bool::from_value(v, span)?,
					None => false,
				};
				let end_taper = match get_field("end_taper") {
					Some(v) => f32::from_value(v, span)?.clamp(0.0, 0.5),
					None => 0.15,
				};
				let max_subdiv = match get_field("max_subdiv") {
					Some(v) => usize::from_value(v, span)?.min(4),
					None => 2,
				};
				let target_edge = match get_field("target_edge") {
					Some(v) => Some(f32::from_value(v, span)?.max(0.0005)),
					None => None,
				};
				specs.push(crate::sculpt::CurveStrokeSpec {
					curve,
					width,
					depth,
					samples,
					max_dist,
					mirror_x,
					end_taper,
					max_subdiv,
					target_edge,
				});
			}

			let out = crate::sculpt::sculpt_curves_on_surface(&surface, &specs, recompute_normals);
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Projects vertices of `surface` within `max_dist` onto `target` along
	/// `target`'s outward normal by `offset`, using `parry3d` BVH closest-point queries.
	/// Set `preserve_thickness: true` to translate closed 3D volumes relative to their
	/// closest signed distance without collapsing them into a flat sheet.
	/// Set `relax: N` (`relax_strength: 0.5`) to run `N` tangential Laplacian relaxation +
	/// re-projection passes that equalize quad/triangle spacing along the target tangent plane
	/// without shrinking volume.
	register(
		env,
		"project_onto",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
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
				default: Some(nospan(crate::ast::Expr::Float(0.05))),
			},
			Parameter {
				name: nospan("preserve_thickness"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("recompute_normals"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("relax"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("relax_strength"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.5))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_env, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let target = args.get::<Rc<Surface>>("target")?;
			let offset = args.get_or("offset", 0.0f32)?;
			let max_dist = args.get_or("max_dist", 0.05f32)?.max(0.0);
			let preserve_thickness = args.get_or("preserve_thickness", false)?;
			let recompute_normals = args.get_or("recompute_normals", false)?;
			let relax = args.get_or::<i64>("relax", 0)?.clamp(0, 32) as usize;
			let relax_strength = args.get_or("relax_strength", 0.5f32)?;
			let out = crate::sculpt::project_surface_onto(
				&surface,
				&target,
				offset,
				max_dist,
				preserve_thickness,
				recompute_normals,
				relax,
				relax_strength,
			);
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Applies `iterations` passes of volume-preserving Taubin smoothing (`strength` in `0..0.8`)
	/// to each submesh of `surface`, pinning open boundary vertices and recomputing smooth normals.
	register(
		env,
		"smooth_mesh",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("iterations"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(2))),
			},
			Parameter {
				name: nospan("strength"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.5))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let iterations = args.get_or::<i64>("iterations", 2)?.clamp(0, 64) as usize;
			let strength = args.get_or("strength", 0.5f32)?;
			let out = crate::sculpt::smooth_surface(&surface, iterations, strength);
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Adaptively subdivides edges of `surface` inside each axis-aligned region
	/// `(min, max, target_edge[, max_subdiv])` using conforming midpoint splits
	/// so local `displace()` sculpting stays crisp without increasing global density.
	register(
		env,
		"subdivide_regions",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("regions"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Type::anonymous(TypeKind::Record(vec![
						("min", nospan(vec3::expected_type())),
						("max", nospan(vec3::expected_type())),
						("target_edge", nospan(f32::expected_type())),
					])),
				))))),
				default: None,
			},
		],
		Rc::<Surface>::expected_type(),
		|_env, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let region_vals = args.get::<Vec<Value>>("regions")?;
			let span = args.call_span;

			let mut regions = Vec::with_capacity(region_vals.len());
			for rv in &region_vals {
				let Value::Record(fields) = rv else { continue; };
				let get_field = |k: &str| fields.iter().find(|(fk, _)| *fk == k).map(|(_, v)| v);
				let (Some(min_v), Some(max_v)) = (get_field("min"), get_field("max")) else { continue; };
				let min_p = vec3::from_value(min_v, span)?.0;
				let max_p = vec3::from_value(max_v, span)?.0;
				let target_edge = match get_field("target_edge") {
					Some(v) => f32::from_value(v, span)?.max(0.0005),
					None => 0.005,
				};
				let max_subdiv = match get_field("max_subdiv") {
					Some(v) => usize::from_value(v, span)?.min(4),
					None => 2,
				};
				if let Some(r) = crate::subdivide::SubdivRegion::new(min_p, max_p, target_edge, max_subdiv) {
					regions.push(r);
				}
			}

			let mut out = (*surface).clone();
			if !regions.is_empty() {
				for sm in &mut out.submeshes {
					crate::subdivide::subdivide_submesh_in_regions(sm, &regions);
				}
			}
			Ok(Value::Surface(Rc::new(out)))
		},
	);

	/// Ensures each closed submesh in `surface` has outward-facing triangle winding
	/// by flipping indices and negating vertex normals/tangent handedness when its
	/// signed volume is negative.
	register(
		env,
		"orient_outward",
		vec![Parameter {
			name: nospan("surface"),
			ty: nospan(Rc::<Surface>::expected_type()),
			default: None,
		}],
		Rc::<Surface>::expected_type(),
		|_env, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let out = crate::sculpt::orient_surface_outward(&surface);
			Ok(Value::Surface(Rc::new(out)))
		},
	);
}

fn render_sdf_slice_rgb(distances: &[f32], resolution: usize, extent: f32) -> Vec<u8> {
	let cell_size = extent / resolution.max(1) as f32;
	let iso_width = cell_size * 1.1;
	let contour_step = (extent / 16.0).max(cell_size * 4.0);
	let contour_width = cell_size * 0.65;
	let depth_scale = extent * 0.35;
	let mut rgb = Vec::with_capacity(resolution * resolution * 3);

	for py in 0..resolution {
		for px in 0..resolution {
			let d = distances[py * resolution + px];
			if !d.is_finite() {
				rgb.extend_from_slice(&[255, 0, 255]);
				continue;
			}

			let mut crosses_zero = false;
			if px > 0 && d * distances[py * resolution + (px - 1)] < 0.0 {
				crosses_zero = true;
			} else if px + 1 < resolution && d * distances[py * resolution + (px + 1)] < 0.0 {
				crosses_zero = true;
			} else if py > 0 && d * distances[(py - 1) * resolution + px] < 0.0 {
				crosses_zero = true;
			} else if py + 1 < resolution && d * distances[(py + 1) * resolution + px] < 0.0 {
				crosses_zero = true;
			}

			if crosses_zero || d.abs() <= iso_width {
				let blend = (d.abs() / iso_width.max(1e-6)).clamp(0.0, 1.0);
				let r = 255.0f32;
				let g = 255.0 - 15.0 * blend;
				let b = 245.0 - 135.0 * blend;
				rgb.push(r.round() as u8);
				rgb.push(g.round() as u8);
				rgb.push(b.round() as u8);
				continue;
			}

			let ring_phase = d.abs() % contour_step;
			let ring_dist = ring_phase.min(contour_step - ring_phase);
			let on_contour = ring_dist <= contour_width;
			let falloff = (d.abs() / depth_scale.max(1e-6)).clamp(0.0, 1.0);

			let (base_r, base_g, base_b) = if d < 0.0 {
				// Interior: dark blue-gray deepening inward
				let shade = 1.0 - 0.55 * falloff;
				let contour_delta = if on_contour { 18.0 } else { 0.0 };
				(
					50.0 * shade + contour_delta,
					70.0 * shade + contour_delta,
					100.0 * shade + contour_delta,
				)
			} else {
				// Exterior: warm light gray with subtle iso-distance contour rings
				let shade = 1.0 - 0.16 * falloff;
				let contour_delta = if on_contour { -24.0 } else { 0.0 };
				(
					228.0 * shade + contour_delta,
					221.0 * shade + contour_delta,
					210.0 * shade + contour_delta,
				)
			};

			rgb.push(base_r.clamp(0.0, 255.0).round() as u8);
			rgb.push(base_g.clamp(0.0, 255.0).round() as u8);
			rgb.push(base_b.clamp(0.0, 255.0).round() as u8);
		}
	}

	rgb
}

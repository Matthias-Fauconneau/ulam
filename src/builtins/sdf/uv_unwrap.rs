use super::*;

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

use std::rc::Rc;
use crate::{
	eval::{
		Value, extract, Environment, FromValue,
		TypeError,
		builtins::{register_with_named_args as register, Args},
	},
	ast::{
		Type, TypeKind,
		span::{Spanned, nospan},
		Parameter,
	},
};
use super::{vec3, rgb3};
use crate::surface::Surface;

#[allow(unused_doc_comments)] // `///` lines above `register(...)` are extracted by `docs.rs` for `ulam --builtins`.
pub(super) fn register_quad_mesh<'t>(env: &mut Environment<'t>) {
	/// Builds a welded indexed triangle `Surface` from `vertices` and quad faces `(a, b, c, d)`
	/// with an optional declarative `loops` list of ellipsoidal feature regions
	/// Builds a quad-dominant polygonal mesh from `vertices` and `quads` `(a, b, c, d)`,
	/// with optional declarative concentric O-loop insets `loops`
	/// `(center, radii, rings, scale)`, optional topological cutouts `open_loops`
	/// `(center, radii, rings, scale, depth, crease)` that inset concentric rings, recess
	/// them along `-patch_normal`, crease the outer rim, and remove the innermost patch to
	/// form pure-quad openings, optional `open_loops_subdivide` rounds of Catmull-Clark
	/// subdivision applied *before* `open_loops` (for finer cutout placement without
	/// increasing the base cage resolution), optional Catmull-Clark subdivision (`subdivide`),
	/// optional OpenSubdiv semi-sharp edge creases (`creases`: `(a, b, sharpness)` where each
	/// subdivision level decrements `sharpness` by `1.0`), and area-weighted smooth vertex normals.
	register(
		env,
		"quad_mesh",
		vec![
			Parameter {
				name: nospan("vertices"),
				ty: nospan(Vec::<vec3>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("quads"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Type::anonymous(TypeKind::Record(vec![
						("a", nospan(i64::expected_type())),
						("b", nospan(i64::expected_type())),
						("c", nospan(i64::expected_type())),
						("d", nospan(i64::expected_type())),
					])),
				))))),
				default: None,
			},
			Parameter {
				name: nospan("loops"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Type::anonymous(TypeKind::Record(vec![
						("center", nospan(vec3::expected_type())),
						("radii", nospan(vec3::expected_type())),
						("rings", nospan(i64::expected_type())),
						("scale", nospan(f32::expected_type())),
					])),
				))))),
				default: Some(nospan(crate::ast::Expr::List(Vec::new()))),
			},
			Parameter {
				name: nospan("subdivide"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
			Parameter {
				name: nospan("color"),
				ty: nospan(rgb3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("r", nospan(crate::ast::Expr::Float(0.7))),
					("g", nospan(crate::ast::Expr::Float(0.7))),
					("b", nospan(crate::ast::Expr::Float(0.7))),
				]))),
			},
			Parameter {
				name: nospan("name"),
				ty: nospan(String::expected_type()),
				default: Some(nospan(crate::ast::Expr::String(String::new()))),
			},
			Parameter {
				name: nospan("creases"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Type::anonymous(TypeKind::Record(vec![
						("a", nospan(i64::expected_type())),
						("b", nospan(i64::expected_type())),
						("sharpness", nospan(f32::expected_type())),
					])),
				))))),
				default: Some(nospan(crate::ast::Expr::List(Vec::new()))),
			},
			Parameter {
				name: nospan("open_loops"),
				ty: nospan(Type::anonymous(TypeKind::List(Box::new(nospan(
					Type::anonymous(TypeKind::Record(vec![
						("center", nospan(vec3::expected_type())),
						("radii", nospan(vec3::expected_type())),
						("rings", nospan(i64::expected_type())),
						("scale", nospan(f32::expected_type())),
						("depth", nospan(f32::expected_type())),
						("crease", nospan(f32::expected_type())),
					])),
				))))),
				default: Some(nospan(crate::ast::Expr::List(Vec::new()))),
			},
			Parameter {
				name: nospan("open_loops_subdivide"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(0))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let vertices_raw = args.get::<Vec<vec3>>("vertices")?;
			let quads_val = args.get::<Vec<Value>>("quads")?;
			let loops_val = args.get_or::<Vec<Value>>("loops", Vec::new())?;
			let subdivide_steps = args.get_or::<i64>("subdivide", 0)?.clamp(0, 5) as usize;
			let color_val = args.get_or::<rgb3>("color", rgb3([0.7, 0.7, 0.7]))?;
			let name = args.get_or::<String>("name", String::new())?;
			let creases_val = args.get_or::<Vec<Value>>("creases", Vec::new())?;
			let open_loops_val = args.get_or::<Vec<Value>>("open_loops", Vec::new())?;
			let open_loops_subdivide = args
				.get_or::<i64>("open_loops_subdivide", 0)?
				.clamp(0, subdivide_steps as i64) as usize;
			let call_span = args.call_span;

			let mut positions: Vec<[f32; 3]> = vertices_raw.iter().map(|v| v.0).collect();
			let initial_vertex_count = positions.len();
			let mut quads: Vec<[usize; 4]> = Vec::with_capacity(quads_val.len());
			for item in &quads_val {
				let fields = match item {
					Value::Record(map) => map,
					other => {
						return Err(TypeError::Mismatch {
							expected: nospan(Type::anonymous(TypeKind::Record(vec![
								("a", nospan(i64::expected_type())),
								("b", nospan(i64::expected_type())),
								("c", nospan(i64::expected_type())),
								("d", nospan(i64::expected_type())),
							]))),
							actual: Spanned::new(other.type_of(), call_span),
						});
					},
				};
				let a = extract::<i64>(fields, "a", call_span)?;
				let b = extract::<i64>(fields, "b", call_span)?;
				let c = extract::<i64>(fields, "c", call_span)?;
				let d = extract::<i64>(fields, "d", call_span)?;
				for index in [a, b, c, d] {
					if index < 0 || index as usize >= initial_vertex_count {
						return Err(TypeError::Mismatch {
							expected: nospan(i64::expected_type()),
							actual: nospan(i64::expected_type()),
						});
					}
				}
				quads.push([a as usize, b as usize, c as usize, d as usize]);
			}

			// Declarative concentric quad O-loop insets: one pass per region in `loops`.
			// Inserts closed quad rings with exact valence-3/5 extraordinary corners — zero chaining.
			for loop_item in &loops_val {
				let fields = match loop_item {
					Value::Record(map) => map,
					other => {
						return Err(TypeError::Mismatch {
							expected: nospan(Type::anonymous(TypeKind::Record(vec![
								("center", nospan(vec3::expected_type())),
								("radii", nospan(vec3::expected_type())),
								("rings", nospan(i64::expected_type())),
								("scale", nospan(f32::expected_type())),
							]))),
							actual: Spanned::new(other.type_of(), call_span),
						});
					},
				};
				let center = extract::<vec3>(fields, "center", call_span)?.0;
				let radii = extract::<vec3>(fields, "radii", call_span)?.0;
				let rings = extract::<i64>(fields, "rings", call_span)?.clamp(0, 6) as usize;
				let scale = extract::<f32>(fields, "scale", call_span)?.clamp(0.15, 0.95);
				if rings == 0 {
					continue;
				}
				let rx = radii[0].max(1e-5);
				let ry = radii[1].max(1e-5);
				let rz = radii[2].max(1e-5);

				// Select non-degenerate quads whose centroid falls inside the ellipsoidal region.
				let selected: Vec<usize> = quads
					.iter()
					.enumerate()
					.filter_map(|(fi, q)| {
						if q[0] == q[3] || q[2] == q[3] {
							return None;
						}
						let mut cx = 0.0f32;
						let mut cy = 0.0f32;
						let mut cz = 0.0f32;
						for &vi in q {
							cx += positions[vi][0];
							cy += positions[vi][1];
							cz += positions[vi][2];
						}
						let dx = (cx * 0.25 - center[0]) / rx;
						let dy = (cy * 0.25 - center[1]) / ry;
						let dz = (cz * 0.25 - center[2]) / rz;
						if dx * dx + dy * dy + dz * dz <= 1.0 {
							Some(fi)
						} else {
							None
						}
					})
					.collect();
				if selected.is_empty() {
					continue;
				}

				for _ in 0..rings {
					let mut directed: std::collections::HashSet<(usize, usize)> =
						std::collections::HashSet::with_capacity(selected.len() * 4);
					for &fi in &selected {
						let q = quads[fi];
						for corner in 0..4 {
							let u = q[corner];
							let v = q[(corner + 1) % 4];
							if u != v {
								directed.insert((u, v));
							}
						}
					}
					let boundary_edges: Vec<(usize, usize)> = directed
						.iter()
						.copied()
						.filter(|&(u, v)| !directed.contains(&(v, u)))
						.collect();
					if boundary_edges.is_empty() {
						break;
					}

					// Compute centroid of the boundary loop so inner rings scale cleanly inward.
					let mut boundary_verts: std::collections::HashSet<usize> =
						std::collections::HashSet::with_capacity(boundary_edges.len());
					for &(u, v) in &boundary_edges {
						boundary_verts.insert(u);
						boundary_verts.insert(v);
					}
					let mut b_center = [0.0f32; 3];
					for &vi in &boundary_verts {
						b_center[0] += positions[vi][0];
						b_center[1] += positions[vi][1];
						b_center[2] += positions[vi][2];
					}
					let inv_b = 1.0 / boundary_verts.len() as f32;
					b_center[0] *= inv_b;
					b_center[1] *= inv_b;
					b_center[2] *= inv_b;

					let mut sorted_bv: Vec<usize> = boundary_verts.into_iter().collect();
					sorted_bv.sort_unstable();
					let mut remap: std::collections::HashMap<usize, usize> =
						std::collections::HashMap::with_capacity(sorted_bv.len());
					for vi in sorted_bv {
						let p = positions[vi];
						let new_p = [
							b_center[0] + (p[0] - b_center[0]) * scale,
							b_center[1] + (p[1] - b_center[1]) * scale,
							b_center[2] + (p[2] - b_center[2]) * scale,
						];
						let new_idx = positions.len();
						positions.push(new_p);
						remap.insert(vi, new_idx);
					}

					// Shrink selected interior patch to use the new inner vertices.
					for &fi in &selected {
						for slot in &mut quads[fi] {
							if let Some(&mapped) = remap.get(slot) {
								*slot = mapped;
							}
						}
					}

					// Stitch closed outward-facing quad O-ring from outer boundary to inner boundary.
					for (u, v) in boundary_edges {
						quads.push([u, v, remap[&v], remap[&u]]);
					}
				}
			}

			let mut edge_sharpness: std::collections::HashMap<(usize, usize), f32> =
				std::collections::HashMap::with_capacity(creases_val.len());
			for item in &creases_val {
				if let Value::Record(map) = item {
					let a = extract::<i64>(map, "a", call_span)?;
					let b = extract::<i64>(map, "b", call_span)?;
					let sharpness = extract::<f32>(map, "sharpness", call_span)?.max(0.0);
					if a >= 0 && b >= 0 && a != b && sharpness > 0.0 {
						let (u, v) = (a as usize, b as usize);
						let key = if u < v { (u, v) } else { (v, u) };
						edge_sharpness.insert(key, sharpness);
					}
				}
			}

			let subdivide_once = |positions: &mut Vec<[f32; 3]>,
			                      quads: &mut Vec<[usize; 4]>,
			                      edge_sharpness: &mut std::collections::HashMap<(usize, usize), f32>| {
				let nv = positions.len();
				let nf = quads.len();
				let mut face_points = Vec::with_capacity(nf);
				let mut edge_map: std::collections::HashMap<(usize, usize), Vec<usize>> =
					std::collections::HashMap::with_capacity(nf * 2);
				let mut vertex_faces: Vec<Vec<usize>> = vec![Vec::new(); nv];
				for (fi, q) in quads.iter().enumerate() {
					let mut fp = [0.0f32; 3];
					for &vi in q {
						fp[0] += positions[vi][0];
						fp[1] += positions[vi][1];
						fp[2] += positions[vi][2];
						vertex_faces[vi].push(fi);
					}
					face_points.push([fp[0] * 0.25, fp[1] * 0.25, fp[2] * 0.25]);
					for corner in 0..4 {
						let u = q[corner];
						let v = q[(corner + 1) % 4];
						if u == v {
							continue;
						}
						let key = if u < v { (u, v) } else { (v, u) };
						edge_map.entry(key).or_default().push(fi);
					}
				}

				let mut edge_index: std::collections::HashMap<(usize, usize), usize> =
					std::collections::HashMap::with_capacity(edge_map.len());
				let mut edge_points = Vec::with_capacity(edge_map.len());
				let mut vertex_edges: Vec<Vec<(usize, bool, f32)>> = vec![Vec::new(); nv];
				for (&(u, v), adj_faces) in &edge_map {
					let ei = edge_points.len();
					edge_index.insert((u, v), ei);
					let is_boundary = adj_faces.len() == 1;
					let sharp = edge_sharpness.get(&(u, v)).copied().unwrap_or(0.0);
					let sharp_ep = [
						(positions[u][0] + positions[v][0]) * 0.5,
						(positions[u][1] + positions[v][1]) * 0.5,
						(positions[u][2] + positions[v][2]) * 0.5,
					];
					let ep = if adj_faces.len() == 2 {
						let f0 = face_points[adj_faces[0]];
						let f1 = face_points[adj_faces[1]];
						let smooth_ep = [
							(positions[u][0] + positions[v][0] + f0[0] + f1[0]) * 0.25,
							(positions[u][1] + positions[v][1] + f0[1] + f1[1]) * 0.25,
							(positions[u][2] + positions[v][2] + f0[2] + f1[2]) * 0.25,
						];
						if sharp > 0.0 {
							let w = sharp.min(1.0);
							[
								smooth_ep[0] + (sharp_ep[0] - smooth_ep[0]) * w,
								smooth_ep[1] + (sharp_ep[1] - smooth_ep[1]) * w,
								smooth_ep[2] + (sharp_ep[2] - smooth_ep[2]) * w,
							]
						} else {
							smooth_ep
						}
					} else {
						sharp_ep
					};
					edge_points.push(ep);
					vertex_edges[u].push((v, is_boundary, sharp));
					vertex_edges[v].push((u, is_boundary, sharp));
				}

				let mut new_positions = vec![[0.0f32; 3]; nv + nf + edge_points.len()];
				for vi in 0..nv {
					let boundary_neighbors: Vec<usize> = vertex_edges[vi]
						.iter()
						.filter_map(|&(other, is_b, _)| if is_b { Some(other) } else { None })
						.collect();
					if boundary_neighbors.len() >= 2 {
						let p = positions[vi];
						let n0 = positions[boundary_neighbors[0]];
						let n1 = positions[boundary_neighbors[1]];
						new_positions[vi] = [
							(6.0 * p[0] + n0[0] + n1[0]) * 0.125,
							(6.0 * p[1] + n0[1] + n1[1]) * 0.125,
							(6.0 * p[2] + n0[2] + n1[2]) * 0.125,
						];
					} else if !vertex_faces[vi].is_empty() && !vertex_edges[vi].is_empty() {
						let n_f = vertex_faces[vi].len() as f32;
						let n_e = vertex_edges[vi].len() as f32;
						let mut f_avg = [0.0f32; 3];
						for &fi in &vertex_faces[vi] {
							f_avg[0] += face_points[fi][0];
							f_avg[1] += face_points[fi][1];
							f_avg[2] += face_points[fi][2];
						}
						let mut r_avg = [0.0f32; 3];
						for &(other, _, _) in &vertex_edges[vi] {
							r_avg[0] += (positions[vi][0] + positions[other][0]) * 0.5;
							r_avg[1] += (positions[vi][1] + positions[other][1]) * 0.5;
							r_avg[2] += (positions[vi][2] + positions[other][2]) * 0.5;
						}
						let p = positions[vi];
						let smooth_pos = [
							(f_avg[0] / n_f + 2.0 * (r_avg[0] / n_e) + (n_e - 3.0) * p[0]) / n_e,
							(f_avg[1] / n_f + 2.0 * (r_avg[1] / n_e) + (n_e - 3.0) * p[1]) / n_e,
							(f_avg[2] / n_f + 2.0 * (r_avg[2] / n_e) + (n_e - 3.0) * p[2]) / n_e,
						];
						let sharp_neighbors: Vec<(usize, f32)> = vertex_edges[vi]
							.iter()
							.filter_map(|&(other, _, s)| if s > 0.0 { Some((other, s)) } else { None })
							.collect();
						if sharp_neighbors.len() == 2 {
							let (n0_i, s0) = sharp_neighbors[0];
							let (n1_i, s1) = sharp_neighbors[1];
							let n0 = positions[n0_i];
							let n1 = positions[n1_i];
							let crease_pos = [
								(6.0 * p[0] + n0[0] + n1[0]) * 0.125,
								(6.0 * p[1] + n0[1] + n1[1]) * 0.125,
								(6.0 * p[2] + n0[2] + n1[2]) * 0.125,
							];
							let w = (0.5 * (s0 + s1)).min(1.0);
							new_positions[vi] = [
								smooth_pos[0] + (crease_pos[0] - smooth_pos[0]) * w,
								smooth_pos[1] + (crease_pos[1] - smooth_pos[1]) * w,
								smooth_pos[2] + (crease_pos[2] - smooth_pos[2]) * w,
							];
						} else if sharp_neighbors.len() >= 3 {
							let avg_s = sharp_neighbors.iter().map(|&(_, s)| s).sum::<f32>()
								/ sharp_neighbors.len() as f32;
							let w = avg_s.min(1.0);
							new_positions[vi] = [
								smooth_pos[0] + (p[0] - smooth_pos[0]) * w,
								smooth_pos[1] + (p[1] - smooth_pos[1]) * w,
								smooth_pos[2] + (p[2] - smooth_pos[2]) * w,
							];
						} else {
							new_positions[vi] = smooth_pos;
						}
					} else {
						new_positions[vi] = positions[vi];
					}
				}
				let face_base = nv;
				let edge_base = nv + nf;
				for (fi, fp) in face_points.iter().enumerate() {
					new_positions[face_base + fi] = *fp;
				}
				for (ei, ep) in edge_points.iter().enumerate() {
					new_positions[edge_base + ei] = *ep;
				}

				// Propagate decremented OpenSubdiv semi-sharp crease weights onto child edges.
				let mut next_edge_sharpness: std::collections::HashMap<(usize, usize), f32> =
					std::collections::HashMap::with_capacity(edge_sharpness.len() * 2);
				for (&(u, v), &s) in edge_sharpness.iter() {
					let child_s = (s - 1.0).max(0.0);
					if child_s > 0.0 {
						if let Some(&e_idx) = edge_index.get(&(u, v)) {
							let ei = edge_base + e_idx;
							let k0 = if u < ei { (u, ei) } else { (ei, u) };
							let k1 = if v < ei { (v, ei) } else { (ei, v) };
							next_edge_sharpness.insert(k0, child_s);
							next_edge_sharpness.insert(k1, child_s);
						}
					}
				}
				*edge_sharpness = next_edge_sharpness;

				let mut new_quads = Vec::with_capacity(nf * 4);
				let lookup = |u: usize, v: usize| -> usize {
					let key = if u < v { (u, v) } else { (v, u) };
					edge_base + edge_index[&key]
				};
				for (fi, q) in quads.iter().enumerate() {
					let fp = face_base + fi;
					let [a, b, c, d] = *q;
					if a == d {
						// Preserve pole triangles cleanly without zero-area duplicates.
						let eab = lookup(a, b);
						let ebc = lookup(b, c);
						let eca = lookup(c, a);
						new_quads.push([a, eab, fp, eca]);
						new_quads.push([eab, b, ebc, fp]);
						new_quads.push([fp, ebc, c, eca]);
					} else if c == d {
						let eab = lookup(a, b);
						let ebc = lookup(b, c);
						let eca = lookup(c, a);
						new_quads.push([a, eab, fp, eca]);
						new_quads.push([eab, b, ebc, fp]);
						new_quads.push([fp, ebc, c, eca]);
					} else {
						let eab = lookup(a, b);
						let ebc = lookup(b, c);
						let ecd = lookup(c, d);
						let eda = lookup(d, a);
						new_quads.push([a, eab, fp, eda]);
						new_quads.push([eab, b, ebc, fp]);
						new_quads.push([fp, ebc, c, ecd]);
						new_quads.push([eda, fp, ecd, d]);
					}
				}
				*positions = new_positions;
				*quads = new_quads;
			};

			// Optionally subdivide before cutting `open_loops` so cutouts snap to a finer grid.
			for _ in 0..open_loops_subdivide {
				subdivide_once(&mut positions, &mut quads, &mut edge_sharpness);
			}

			// Pure-quad topological openings (`open_loops`): inset concentric O-rings, push them
			// inward along `-patch_normal`, crease the outer rim edges, and drop the innermost patch
			// so openings subdivide cleanly with zero `cut_by_field` slivers.
			let mut removed_faces: std::collections::HashSet<usize> = std::collections::HashSet::new();
			for loop_item in &open_loops_val {
				let Value::Record(fields) = loop_item else {
					continue;
				};
				let center = extract::<vec3>(fields, "center", call_span)?.0;
				let radii = extract::<vec3>(fields, "radii", call_span)?.0;
				let rings = extract::<i64>(fields, "rings", call_span)?.clamp(1, 6) as usize;
				let scale = extract::<f32>(fields, "scale", call_span)?.clamp(0.15, 0.95);
				let depth = extract::<f32>(fields, "depth", call_span)?;
				let crease = extract::<f32>(fields, "crease", call_span)?.max(0.0);
				let rx = radii[0].max(1e-5);
				let ry = radii[1].max(1e-5);
				let rz = radii[2].max(1e-5);

				let selected: Vec<usize> = quads
					.iter()
					.enumerate()
					.filter_map(|(fi, q)| {
						if removed_faces.contains(&fi) || q[0] == q[3] || q[2] == q[3] {
							return None;
						}
						let mut cx = 0.0f32;
						let mut cy = 0.0f32;
						let mut cz = 0.0f32;
						for &vi in q {
							cx += positions[vi][0];
							cy += positions[vi][1];
							cz += positions[vi][2];
						}
						let dx = (cx * 0.25 - center[0]) / rx;
						let dy = (cy * 0.25 - center[1]) / ry;
						let dz = (cz * 0.25 - center[2]) / rz;
						if dx * dx + dy * dy + dz * dz <= 1.0 {
							Some(fi)
						} else {
							None
						}
					})
					.collect();
				if selected.is_empty() {
					continue;
				}

				// Compute area-weighted patch normal so `depth` pushes cleanly inward.
				let mut patch_n = [0.0f32; 3];
				for &fi in &selected {
					let [a, b, c, d] = quads[fi];
					let pa = positions[a];
					let pb = positions[b];
					let pc = positions[c];
					let pd = positions[d];
					let e1 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
					let e2 = [pd[0] - pb[0], pd[1] - pb[1], pd[2] - pb[2]];
					patch_n[0] += e1[1] * e2[2] - e1[2] * e2[1];
					patch_n[1] += e1[2] * e2[0] - e1[0] * e2[2];
					patch_n[2] += e1[0] * e2[1] - e1[1] * e2[0];
				}
				let pn_len = (patch_n[0] * patch_n[0] + patch_n[1] * patch_n[1] + patch_n[2] * patch_n[2]).sqrt();
				let normal = if pn_len > 1e-6 {
					[patch_n[0] / pn_len, patch_n[1] / pn_len, patch_n[2] / pn_len]
				} else {
					[0.0, 0.0, 1.0]
				};
				let step_push = -depth / rings as f32;

				for ring_idx in 0..rings {
					let mut directed: std::collections::HashSet<(usize, usize)> =
						std::collections::HashSet::with_capacity(selected.len() * 4);
					for &fi in &selected {
						let q = quads[fi];
						for corner in 0..4 {
							let u = q[corner];
							let v = q[(corner + 1) % 4];
							if u != v {
								directed.insert((u, v));
							}
						}
					}
					let boundary_edges: Vec<(usize, usize)> = directed
						.iter()
						.copied()
						.filter(|&(u, v)| !directed.contains(&(v, u)))
						.collect();
					if boundary_edges.is_empty() {
						break;
					}
					if ring_idx == 0 && crease > 0.0 {
						for &(u, v) in &boundary_edges {
							let key = if u < v { (u, v) } else { (v, u) };
							edge_sharpness.insert(key, crease);
						}
					}

					let mut boundary_verts: std::collections::HashSet<usize> =
						std::collections::HashSet::with_capacity(boundary_edges.len());
					for &(u, v) in &boundary_edges {
						boundary_verts.insert(u);
						boundary_verts.insert(v);
					}
					// Relax the outer staircase ring tangentially into a smooth oval contour
					// so all inset rings and subsequent Catmull-Clark levels stay crease-free.
					if ring_idx == 0 {
						let mut ring_adj: std::collections::HashMap<usize, Vec<usize>> =
							std::collections::HashMap::with_capacity(boundary_verts.len());
						for &(u, v) in &boundary_edges {
							ring_adj.entry(u).or_default().push(v);
							ring_adj.entry(v).or_default().push(u);
						}
						let mut loop_ids: Vec<usize> = boundary_verts.iter().copied().collect();
						loop_ids.sort_unstable();
						for _ in 0..4 {
							let mut updates: Vec<(usize, [f32; 3])> =
								Vec::with_capacity(loop_ids.len());
							for &vi in &loop_ids {
								if let Some(nbs) = ring_adj.get(&vi) {
									if nbs.len() == 2 {
										let p = positions[vi];
										let pa = positions[nbs[0]];
										let pb = positions[nbs[1]];
										let mid = [
											0.5 * (pa[0] + pb[0]),
											0.5 * (pa[1] + pb[1]),
											0.5 * (pa[2] + pb[2]),
										];
										let d = [mid[0] - p[0], mid[1] - p[1], mid[2] - p[2]];
										// Project displacement onto the patch tangent plane to preserve curvature.
										let dn = d[0] * normal[0] + d[1] * normal[1] + d[2] * normal[2];
										let t = [
											d[0] - dn * normal[0],
											d[1] - dn * normal[1],
											d[2] - dn * normal[2],
										];
										updates.push((
											vi,
											[
												p[0] + 0.55 * t[0],
												p[1] + 0.55 * t[1],
												p[2] + 0.55 * t[2],
											],
										));
									}
								}
							}
							for (vi, np) in updates {
								positions[vi] = np;
							}
						}
					}
					let mut b_center = [0.0f32; 3];
					for &vi in &boundary_verts {
						b_center[0] += positions[vi][0];
						b_center[1] += positions[vi][1];
						b_center[2] += positions[vi][2];
					}
					let inv_b = 1.0 / boundary_verts.len() as f32;
					b_center[0] *= inv_b;
					b_center[1] *= inv_b;
					b_center[2] *= inv_b;

					let mut sorted_bv: Vec<usize> = boundary_verts.into_iter().collect();
					sorted_bv.sort_unstable();
					let mut remap: std::collections::HashMap<usize, usize> =
						std::collections::HashMap::with_capacity(sorted_bv.len());
					for vi in sorted_bv {
						let p = positions[vi];
						let new_p = [
							b_center[0] + (p[0] - b_center[0]) * scale + normal[0] * step_push,
							b_center[1] + (p[1] - b_center[1]) * scale + normal[1] * step_push,
							b_center[2] + (p[2] - b_center[2]) * scale + normal[2] * step_push,
						];
						let new_idx = positions.len();
						positions.push(new_p);
						remap.insert(vi, new_idx);
					}

					for &fi in &selected {
						for slot in &mut quads[fi] {
							if let Some(&mapped) = remap.get(slot) {
								*slot = mapped;
							}
						}
					}
					for (u, v) in boundary_edges {
						quads.push([u, v, remap[&v], remap[&u]]);
					}
				}

				for &fi in &selected {
					removed_faces.insert(fi);
				}
			}
			if !removed_faces.is_empty() {
				quads = quads
					.into_iter()
					.enumerate()
					.filter_map(|(fi, q)| if removed_faces.contains(&fi) { None } else { Some(q) })
					.collect();
			}

			// Remaining exact O(N) Catmull-Clark subdivision rounds (handles interior, boundary,
			// extraordinary vertices, and OpenSubdiv semi-sharp edge creases).
			for _ in open_loops_subdivide..subdivide_steps {
				subdivide_once(&mut positions, &mut quads, &mut edge_sharpness);
			}

			let vertex_count = positions.len();
			let mut indices = Vec::with_capacity(quads.len() * 2);
			for &[a, b, c, d] in &quads {
				if a != b && b != c && c != a {
					indices.push([a as u32, b as u32, c as u32]);
				}
				if a != c && c != d && d != a {
					indices.push([a as u32, c as u32, d as u32]);
				}
			}
			let zones = Vec::new();

			let normals = vec![[0.0, 1.0, 0.0]; vertex_count];
			let colors = vec![color_val.0; vertex_count];
			let uvs = vec![[0.0, 0.0]; vertex_count];
			let mut material = crate::surface::PbrMaterial::default();
			if !name.is_empty() {
				material.name = Some(name);
			}
			let mut surface = Surface {
				submeshes: vec![crate::surface::SubMesh {
					positions,
					normals,
					tangents: Vec::new(),
					colors,
					uvs,
					biome_weights: Vec::new(),
					joints: Vec::new(),
					weights: Vec::new(),
					skin_index: None,
					indices,
					material,
					texture: None,
					sdf_info: None,
					instance_transforms: Vec::new(),
					instance_colors: Vec::new(),
					instance_normals: Vec::new(),
					instance_joints: Vec::new(),
					instance_weights: Vec::new(),
					zones,
				}],
				joints: Vec::new(),
				skins: Vec::new(),
				placements: Vec::new(),
			};
			surface.recompute_smooth_normals();
			Ok(Value::Surface(Rc::new(surface)))
		},
	);

	/// Extrudes closed open-boundary loops of `surface` whose centroids lie inside `[min, max]`
	/// inward along `-dir` (where `dir` is normalized `direction` if non-zero, else the loop's
	/// average vertex normal) by `depth`, optionally shrinking toward each loop centroid by `inset`
	/// over `steps` rings, and optionally capping the innermost ring (`cap: true`).
	register(
		env,
		"extrude_loop",
		vec![
			Parameter {
				name: nospan("surface"),
				ty: nospan(Rc::<Surface>::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("depth"),
				ty: nospan(f32::expected_type()),
				default: None,
			},
			Parameter {
				name: nospan("inset"),
				ty: nospan(f32::expected_type()),
				default: Some(nospan(crate::ast::Expr::Float(0.0))),
			},
			Parameter {
				name: nospan("steps"),
				ty: nospan(i64::expected_type()),
				default: Some(nospan(crate::ast::Expr::Integer(1))),
			},
			Parameter {
				name: nospan("direction"),
				ty: nospan(vec3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("x", nospan(crate::ast::Expr::Float(0.0))),
					("y", nospan(crate::ast::Expr::Float(0.0))),
					("z", nospan(crate::ast::Expr::Float(0.0))),
				]))),
			},
			Parameter {
				name: nospan("cap"),
				ty: nospan(bool::expected_type()),
				default: Some(nospan(crate::ast::Expr::Bool(false))),
			},
			Parameter {
				name: nospan("min"),
				ty: nospan(vec3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("x", nospan(crate::ast::Expr::Float(-1000.0))),
					("y", nospan(crate::ast::Expr::Float(-1000.0))),
					("z", nospan(crate::ast::Expr::Float(-1000.0))),
				]))),
			},
			Parameter {
				name: nospan("max"),
				ty: nospan(vec3::expected_type()),
				default: Some(nospan(crate::ast::Expr::Record(vec![
					("x", nospan(crate::ast::Expr::Float(1000.0))),
					("y", nospan(crate::ast::Expr::Float(1000.0))),
					("z", nospan(crate::ast::Expr::Float(1000.0))),
				]))),
			},
		],
		Rc::<Surface>::expected_type(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let depth = args.get::<f32>("depth")?;
			let inset = args.get_or("inset", 0.0f32)?;
			let steps = args.get_or::<i64>("steps", 1)?.clamp(1, 32) as usize;
			let direction = args.get_or("direction", vec3([0.0, 0.0, 0.0]))?;
			let cap = args.get_or("cap", false)?;
			let min_bound = args.get_or("min", vec3([-1000.0, -1000.0, -1000.0]))?;
			let max_bound = args.get_or("max", vec3([1000.0, 1000.0, 1000.0]))?;
			Ok(Value::Surface(Rc::new(surface.extrude_loop(
				depth,
				inset,
				steps,
				direction.0,
				cap,
				min_bound.0,
				max_bound.0,
			))))
		},
	);


}

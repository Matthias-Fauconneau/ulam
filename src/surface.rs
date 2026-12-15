use std::rc::Rc;
use crate::{
	ast::{Type, TypeKind, span::Spanned},
	eval::{Value, FromValue, Span, Result, TypeError, nospan},
};
use super::mat4::Mat4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphaMode {
	Opaque,
	Mask,
	Blend,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PbrMaterial {
	pub name: Option<String>,
	pub roughness: f32,
	pub metallic: f32,
	pub alpha_cutoff: Option<f32>,
	pub alpha_mode: Option<AlphaMode>,
}

impl Default for PbrMaterial {
	fn default() -> Self {
		Self {
			name: None,
			roughness: 0.6,
			metallic: 0.0,
			alpha_cutoff: None,
			alpha_mode: None,
		}
	}
}

#[derive(Debug, Clone, PartialEq)]
pub struct TextureData {
	pub width: u32,
	pub height: u32,
	/// Row-major sRGB bytes (width * height * 3)
	pub rgb: Vec<u8>,
	/// Optional row-major linear alpha channel (width * height * 1)
	pub alpha: Option<Vec<u8>>,
	/// Optional row-major tangent-space normal map RGB8 bytes (width * height * 3)
	pub normal_rgb: Option<Vec<u8>>,
	/// Optional row-major glTF metallicRoughness RGB8 bytes (R=0, G=roughness, B=metallic)
	pub metallic_roughness_rgb: Option<Vec<u8>>,
	/// Optional row-major linear biome weight mask (width * height * 1)
	pub biome_mask: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdfGridInfo {
	pub res: [usize; 3],
	pub min_voxel: [f32; 3],
	pub max_voxel: [f32; 3],
}

#[derive(Debug, Clone, PartialEq)]
pub struct JointDef {
	pub name: String,
	pub parent: i32,
	pub position: [f32; 3],
	pub radius: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SubMesh {
	pub positions: Vec<[f32; 3]>,
	pub normals: Vec<[f32; 3]>,
	pub colors: Vec<[f32; 3]>,
	pub uvs: Vec<[f32; 2]>,
	pub biome_weights: Vec<f32>,
	pub joints: Vec<[u16; 4]>,
	pub weights: Vec<[f32; 4]>,
	pub indices: Vec<[u32; 3]>,
	pub material: PbrMaterial,
	pub texture: Option<Rc<TextureData>>,
	pub sdf_info: Option<SdfGridInfo>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Surface {
	pub submeshes: Vec<SubMesh>,
	pub joints: Vec<JointDef>,
}

impl<'t> FromValue<'t> for Rc<Surface> {
	fn expected_type() -> Type<'t> {
		Type {
			kind: TypeKind::Surface,
			alias: None,
		}
	}
	fn from_value(val: &Value<'t>, span: Span) -> Result<'t, Self> {
		match val {
			Value::Surface(surface) => Ok(Rc::clone(surface)),
			other => Err(TypeError::Mismatch {
				expected: nospan(Self::expected_type()),
				actual: Spanned::new(other.type_of(), span),
			}),
		}
	}
}

impl Surface {
	#[cfg(test)]
	pub fn from_mesh(positions: Vec<[f32; 3]>, colors: Vec<[f32; 3]>, indices: Vec<[u32; 3]>) -> Self {
		Self::from_mesh_with_biome(positions, colors, Vec::new(), indices)
	}

	pub fn from_mesh_with_biome(
		positions: Vec<[f32; 3]>,
		colors: Vec<[f32; 3]>,
		biome_weights: Vec<f32>,
		indices: Vec<[u32; 3]>,
	) -> Self {
		Self {
			submeshes: vec![SubMesh {
				positions,
				normals: Vec::new(),
				colors,
				uvs: Vec::new(),
				biome_weights,
				joints: Vec::new(),
				weights: Vec::new(),
				indices,
				material: PbrMaterial::default(),
				texture: None,
				sdf_info: None,
			}],
			joints: Vec::new(),
		}
	}

	pub fn from_textured_mesh(
		positions: Vec<[f32; 3]>,
		uvs: Vec<[f32; 2]>,
		indices: Vec<[u32; 3]>,
		texture: Rc<TextureData>,
	) -> Self {
		Self {
			submeshes: vec![SubMesh {
				positions,
				normals: Vec::new(),
				colors: Vec::new(),
				uvs,
				biome_weights: Vec::new(),
				joints: Vec::new(),
				weights: Vec::new(),
				indices,
				material: PbrMaterial::default(),
				texture: Some(texture),
				sdf_info: None,
			}],
			joints: Vec::new(),
		}
	}

	pub fn with_material(
		&self,
		roughness: f32,
		metallic: f32,
		name: Option<String>,
		alpha_cutoff: Option<f32>,
		alpha_mode: Option<AlphaMode>,
	) -> Self {
		let r = roughness.clamp(0.0, 1.0);
		let m = metallic.clamp(0.0, 1.0);
		let ac = alpha_cutoff.map(|c| c.clamp(0.0, 1.0));
		Self {
			submeshes: self
				.submeshes
				.iter()
				.map(|sm| SubMesh {
					positions: sm.positions.clone(),
					normals: sm.normals.clone(),
					colors: sm.colors.clone(),
					uvs: sm.uvs.clone(),
					biome_weights: sm.biome_weights.clone(),
					joints: sm.joints.clone(),
					weights: sm.weights.clone(),
					indices: sm.indices.clone(),
					material: PbrMaterial {
						name: name.clone(),
						roughness: r,
						metallic: m,
						alpha_cutoff: ac,
						alpha_mode,
					},
					texture: sm.texture.clone(),
					sdf_info: sm.sdf_info,
				})
				.collect(),
			joints: self.joints.clone(),
		}
	}

	pub fn vertex_count(&self) -> usize { self.submeshes.iter().map(|sm| sm.positions.len()).sum() }

	pub fn triangle_count(&self) -> usize { self.submeshes.iter().map(|sm| sm.indices.len()).sum() }

	/// Computes axis-aligned bounding box `(min, max)` across all vertices of the surface.
	/// Returns `([0,0,0], [0,0,0])` if the surface has no vertices.
	pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
		let mut min = [f32::INFINITY; 3];
		let mut max = [f32::NEG_INFINITY; 3];
		let mut any = false;
		for sm in &self.submeshes {
			for p in &sm.positions {
				any = true;
				min[0] = min[0].min(p[0]);
				min[1] = min[1].min(p[1]);
				min[2] = min[2].min(p[2]);
				max[0] = max[0].max(p[0]);
				max[1] = max[1].max(p[1]);
				max[2] = max[2].max(p[2]);
			}
		}
		if any {
			(min, max)
		} else {
			([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
		}
	}

	/// Finds the closest point on any triangle of the surface to `target` and returns
	/// a `Frame` positioned there with `tangent` aligned to the triangle's outward normal.
	pub fn snap_to(&self, target: [f32; 3]) -> crate::frame::Frame {
		let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
		let add = |a: [f32; 3], b: [f32; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
		let mul = |a: [f32; 3], s: f32| [a[0] * s, a[1] * s, a[2] * s];
		let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
		let cross = |a: [f32; 3], b: [f32; 3]| {
			[
				a[1] * b[2] - a[2] * b[1],
				a[2] * b[0] - a[0] * b[2],
				a[0] * b[1] - a[1] * b[0],
			]
		};

		let closest_on_tri = |p: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]| -> [f32; 3] {
			let ab = sub(b, a);
			let ac = sub(c, a);
			let ap = sub(p, a);
			let d1 = dot(ab, ap);
			let d2 = dot(ac, ap);
			if d1 <= 0.0 && d2 <= 0.0 {
				return a;
			}
			let bp = sub(p, b);
			let d3 = dot(ab, bp);
			let d4 = dot(ac, bp);
			if d3 >= 0.0 && d4 <= d3 {
				return b;
			}
			let vc = d1 * d4 - d3 * d2;
			if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
				let v = d1 / (d1 - d3);
				return add(a, mul(ab, v));
			}
			let cp = sub(p, c);
			let d5 = dot(ab, cp);
			let d6 = dot(ac, cp);
			if d6 >= 0.0 && d5 <= d6 {
				return c;
			}
			let vb = d5 * d2 - d1 * d6;
			if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
				let w = d2 / (d2 - d6);
				return add(a, mul(ac, w));
			}
			let va = d3 * d6 - d5 * d4;
			if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
				let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
				return add(b, mul(sub(c, b), w));
			}
			let denom = 1.0 / (va + vb + vc);
			let v = vb * denom;
			let w = vc * denom;
			add(a, add(mul(ab, v), mul(ac, w)))
		};

		let mut best_dist_sq = f32::INFINITY;
		let mut best_pt = target;
		let mut best_normal = [0.0, 1.0, 0.0];

		for sm in &self.submeshes {
			for tri in &sm.indices {
				let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
				if i0 >= sm.positions.len() || i1 >= sm.positions.len() || i2 >= sm.positions.len() {
					continue;
				}
				let (a, b, c) = (sm.positions[i0], sm.positions[i1], sm.positions[i2]);
				let q = closest_on_tri(target, a, b, c);
				let d = sub(q, target);
				let dist_sq = dot(d, d);
				if dist_sq < best_dist_sq {
					best_dist_sq = dist_sq;
					best_pt = q;
					let n = cross(sub(b, a), sub(c, a));
					let len = dot(n, n).sqrt();
					if len > 1e-8 {
						best_normal = mul(n, 1.0 / len);
					}
				}
			}
		}

		crate::frame::Frame::from_tangent(best_pt, best_normal, [1.0, 1.0, 1.0])
	}

	pub fn transformed(&self, mat: &Mat4) -> Self {
		Self {
			submeshes: self
				.submeshes
				.iter()
				.map(|sm| SubMesh {
					positions: sm.positions.iter().map(|&p| mat.transform_point(p)).collect(),
					normals: sm.normals.iter().map(|&n| mat.transform_normal(n)).collect(),
					indices: sm.indices.clone(),
					colors: sm.colors.clone(),
					uvs: sm.uvs.clone(),
					biome_weights: sm.biome_weights.clone(),
					joints: sm.joints.clone(),
					weights: sm.weights.clone(),
					material: sm.material.clone(),
					texture: sm.texture.clone(),
					sdf_info: sm.sdf_info,
				})
				.collect(),
			joints: self
				.joints
				.iter()
				.map(|j| JointDef {
					name: j.name.clone(),
					parent: j.parent,
					position: mat.transform_point(j.position),
					radius: j.radius,
				})
				.collect(),
		}
	}

	pub fn combine<'t>(surfaces: impl IntoIterator<Item = &'t Surface>) -> Self {
		let mut grouped: Vec<SubMesh> = Vec::new();
		let mut joints: Vec<JointDef> = Vec::new();

		for s in surfaces.into_iter() {
			if joints.is_empty() && !s.joints.is_empty() {
				joints = s.joints.clone();
			}
			for sm in &s.submeshes {
				if sm.positions.is_empty() && sm.indices.is_empty() {
					continue;
				}
				let key = (
					sm.material.name.as_deref(),
					sm.material.roughness.to_bits(),
					sm.material.metallic.to_bits(),
				);
				let same_tex = |a: &Option<Rc<TextureData>>, b: &Option<Rc<TextureData>>| match (a, b) {
					(None, None) => true,
					(Some(ra), Some(rb)) => Rc::ptr_eq(ra, rb),
					_ => false,
				};
				if let Some(target) = grouped.iter_mut().find(|g| {
					(g.material.name.as_deref(), g.material.roughness.to_bits(), g.material.metallic.to_bits()) == key
						&& same_tex(&g.texture, &sm.texture)
				}) {
					let base_offset = target.positions.len() as u32;
					if !target.biome_weights.is_empty() || !sm.biome_weights.is_empty() {
						if target.biome_weights.is_empty() {
							target.biome_weights.resize(target.positions.len(), 0.0);
						}
						if sm.biome_weights.is_empty() {
							target.biome_weights.resize(target.positions.len() + sm.positions.len(), 0.0);
						} else {
							target.biome_weights.extend_from_slice(&sm.biome_weights);
						}
					}
					if !target.normals.is_empty() || !sm.normals.is_empty() {
						if target.normals.is_empty() {
							target.normals = Self::compute_smooth_normals(&target.positions, &target.indices);
						}
						if sm.normals.is_empty() {
							target.normals.extend(Self::compute_smooth_normals(&sm.positions, &sm.indices));
						} else {
							target.normals.extend_from_slice(&sm.normals);
						}
					}
					if !target.joints.is_empty() || !sm.joints.is_empty() {
						if target.joints.is_empty() {
							target.joints.resize(target.positions.len(), [0, 0, 0, 0]);
							target.weights.resize(target.positions.len(), [1.0, 0.0, 0.0, 0.0]);
						}
						if sm.joints.is_empty() {
							target.joints.resize(target.positions.len() + sm.positions.len(), [0, 0, 0, 0]);
							target.weights.resize(target.positions.len() + sm.positions.len(), [1.0, 0.0, 0.0, 0.0]);
						} else {
							target.joints.extend_from_slice(&sm.joints);
							target.weights.extend_from_slice(&sm.weights);
						}
					}
					target.positions.extend_from_slice(&sm.positions);
					target.colors.extend_from_slice(&sm.colors);
					target.uvs.extend_from_slice(&sm.uvs);
					for tri in &sm.indices {
						target.indices.push([tri[0] + base_offset, tri[1] + base_offset, tri[2] + base_offset]);
					}
				} else {
					grouped.push(sm.clone());
				}
			}
		}

		Self { submeshes: grouped, joints }
	}

	/// Blends vertices of `self` within `radius` of `base` by flaring a smooth fillet
	/// along `base`'s tangent plane and blending vertex colors toward `base`.
	pub fn blend_seam(&self, base: &Surface, radius: f32, flare: f32) -> Self {
		if radius <= 0.0 {
			return self.clone();
		}
		let (bmin, bmax) = base.bounds();
		if bmin[0] > bmax[0] {
			return self.clone();
		}

		let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
		let add = |a: [f32; 3], b: [f32; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
		let mul = |a: [f32; 3], s: f32| [a[0] * s, a[1] * s, a[2] * s];
		let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
		let cross = |a: [f32; 3], b: [f32; 3]| {
			[
				a[1] * b[2] - a[2] * b[1],
				a[2] * b[0] - a[0] * b[2],
				a[0] * b[1] - a[1] * b[0],
			]
		};

		let r_sq = radius * radius;
		let new_submeshes = self
			.submeshes
			.iter()
			.map(|sm| {
				let mut out = sm.clone();
				let mut v_normals = vec![[0.0f32; 3]; sm.positions.len()];
				for tri in &sm.indices {
					let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
					if i0 >= sm.positions.len() || i1 >= sm.positions.len() || i2 >= sm.positions.len() {
						continue;
					}
					let fn_dir = cross(
						sub(sm.positions[i1], sm.positions[i0]),
						sub(sm.positions[i2], sm.positions[i0]),
					);
					for idx in [i0, i1, i2] {
						v_normals[idx] = add(v_normals[idx], fn_dir);
					}
				}
				for n in &mut v_normals {
					let len = dot(*n, *n).sqrt();
					if len > 1e-8 {
						*n = mul(*n, 1.0 / len);
					}
				}

				for (vi, p) in sm.positions.iter().copied().enumerate() {
					if p[0] < bmin[0] - radius
						|| p[0] > bmax[0] + radius
						|| p[1] < bmin[1] - radius
						|| p[1] > bmax[1] + radius
						|| p[2] < bmin[2] - radius
						|| p[2] > bmax[2] + radius
					{
						continue;
					}

					let mut best_dist_sq = r_sq;
					let mut best_pt = p;
					let mut best_normal = [0.0, 1.0, 0.0];
					let mut best_col: Option<[f32; 3]> = None;

					for bsm in &base.submeshes {
						let has_cols = bsm.colors.len() == bsm.positions.len();
						for tri in &bsm.indices {
							let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
							if i0 >= bsm.positions.len() || i1 >= bsm.positions.len() || i2 >= bsm.positions.len() {
								continue;
							}
							let (a, b, c) = (bsm.positions[i0], bsm.positions[i1], bsm.positions[i2]);
							// Quick triangle AABB reject
							let tmin_x = a[0].min(b[0]).min(c[0]) - radius;
							let tmax_x = a[0].max(b[0]).max(c[0]) + radius;
							if p[0] < tmin_x || p[0] > tmax_x {
								continue;
							}
							let tmin_y = a[1].min(b[1]).min(c[1]) - radius;
							let tmax_y = a[1].max(b[1]).max(c[1]) + radius;
							if p[1] < tmin_y || p[1] > tmax_y {
								continue;
							}
							let tmin_z = a[2].min(b[2]).min(c[2]) - radius;
							let tmax_z = a[2].max(b[2]).max(c[2]) + radius;
							if p[2] < tmin_z || p[2] > tmax_z {
								continue;
							}

							// Closest point on triangle (barycentric via snap_to logic)
							let ab = sub(b, a);
							let ac = sub(c, a);
							let ap = sub(p, a);
							let d1 = dot(ab, ap);
							let d2 = dot(ac, ap);
							let (q, b0, b1, b2) = if d1 <= 0.0 && d2 <= 0.0 {
								(a, 1.0, 0.0, 0.0)
							} else {
								let bp = sub(p, b);
								let d3 = dot(ab, bp);
								let d4 = dot(ac, bp);
								if d3 >= 0.0 && d4 <= d3 {
									(b, 0.0, 1.0, 0.0)
								} else {
									let vc = d1 * d4 - d3 * d2;
									if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
										let v = d1 / (d1 - d3);
										(add(a, mul(ab, v)), 1.0 - v, v, 0.0)
									} else {
										let cp = sub(p, c);
										let d5 = dot(ab, cp);
										let d6 = dot(ac, cp);
										if d6 >= 0.0 && d5 <= d6 {
											(c, 0.0, 0.0, 1.0)
										} else {
											let vb = d5 * d2 - d1 * d6;
											if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
												let w = d2 / (d2 - d6);
												(add(a, mul(ac, w)), 1.0 - w, 0.0, w)
											} else {
												let va = d3 * d6 - d5 * d4;
												if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
													let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
													(add(b, mul(sub(c, b), w)), 0.0, 1.0 - w, w)
												} else {
													let denom = 1.0 / (va + vb + vc);
													let v = vb * denom;
													let w = vc * denom;
													(add(a, add(mul(ab, v), mul(ac, w))), 1.0 - v - w, v, w)
												}
											}
										}
									}
								}
							};

							let delta = sub(q, p);
							let dist_sq = dot(delta, delta);
							if dist_sq < best_dist_sq {
								best_dist_sq = dist_sq;
								best_pt = q;
								let n = cross(ab, ac);
								let len = dot(n, n).sqrt();
								if len > 1e-8 {
									best_normal = mul(n, 1.0 / len);
								}
								if has_cols {
									let ca = bsm.colors[i0];
									let cb = bsm.colors[i1];
									let cc = bsm.colors[i2];
									best_col = Some([
										ca[0] * b0 + cb[0] * b1 + cc[0] * b2,
										ca[1] * b0 + cb[1] * b1 + cc[1] * b2,
										ca[2] * b0 + cb[2] * b1 + cc[2] * b2,
									]);
								}
							}
						}
					}

					if best_dist_sq < r_sq {
						let d = best_dist_sq.sqrt();
						let t = (d / radius).clamp(0.0, 1.0);
						let w = 1.0 - (t * t * (3.0 - 2.0 * t));

						if vi < out.colors.len()
							&& let Some(bc) = best_col
						{
							let cw = w * 0.85;
							let oc = out.colors[vi];
							out.colors[vi] = [
								oc[0] + (bc[0] - oc[0]) * cw,
								oc[1] + (bc[1] - oc[1]) * cw,
								oc[2] + (bc[2] - oc[2]) * cw,
							];
						}

						if flare != 0.0 && dot(sub(p, best_pt), best_normal) > -radius * 0.25 {
							let vn = v_normals[vi];
							let tang = sub(vn, mul(best_normal, dot(vn, best_normal)));
							let tlen = dot(tang, tang).sqrt();
							if tlen > 1e-6 {
								let tang_dir = mul(tang, 1.0 / tlen);
								out.positions[vi] = add(p, mul(tang_dir, w * w * flare));
							}
						}
					}
				}
				out
			})
			.collect();

		Self { submeshes: new_submeshes, joints: self.joints.clone() }
	}

	/// Computes area-weighted smooth vertex normals for a triangle mesh.
	pub fn compute_smooth_normals(positions: &[[f32; 3]], indices: &[[u32; 3]]) -> Vec<[f32; 3]> {
		let mut normals = vec![[0.0f32; 3]; positions.len()];
		for tri in indices {
			let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
			if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
				continue;
			}
			let a = positions[i0];
			let b = positions[i1];
			let c = positions[i2];
			let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
			let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
			let fn_dir = [
				ab[1] * ac[2] - ab[2] * ac[1],
				ab[2] * ac[0] - ab[0] * ac[2],
				ab[0] * ac[1] - ab[1] * ac[0],
			];
			for idx in [i0, i1, i2] {
				normals[idx][0] += fn_dir[0];
				normals[idx][1] += fn_dir[1];
				normals[idx][2] += fn_dir[2];
			}
		}
		for n in &mut normals {
			let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
			if len > 1e-8 {
				n[0] /= len;
				n[1] /= len;
				n[2] /= len;
			} else {
				*n = [0.0, 1.0, 0.0];
			}
		}
		normals
	}

	/// Blends each vertex normal of `self` toward the closest interpolated smooth normal on `base`.
	pub fn transfer_normals(&self, base: &Surface, weight: f32) -> Self {
		let w = weight.clamp(0.0, 1.0);
		if w <= 0.0 || base.submeshes.is_empty() {
			return self.clone();
		}

		let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
		let add = |a: [f32; 3], b: [f32; 3]| [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
		let mul = |a: [f32; 3], s: f32| [a[0] * s, a[1] * s, a[2] * s];
		let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
		let norm = |v: [f32; 3]| {
			let len = dot(v, v).sqrt();
			if len > 1e-8 { mul(v, 1.0 / len) } else { [0.0, 1.0, 0.0] }
		};

		let base_normals: Vec<Vec<[f32; 3]>> = base
			.submeshes
			.iter()
			.map(|bsm| {
				if bsm.normals.len() == bsm.positions.len() {
					bsm.normals.clone()
				} else {
					Self::compute_smooth_normals(&bsm.positions, &bsm.indices)
				}
			})
			.collect();

		let new_submeshes = self
			.submeshes
			.iter()
			.map(|sm| {
				let mut out = sm.clone();
				let mut out_normals = if sm.normals.len() == sm.positions.len() {
					sm.normals.clone()
				} else {
					Self::compute_smooth_normals(&sm.positions, &sm.indices)
				};

				for (vi, p) in sm.positions.iter().copied().enumerate() {
					let mut best_dist_sq = f32::INFINITY;
					let mut best_normal = out_normals[vi];

					for (bsm_idx, bsm) in base.submeshes.iter().enumerate() {
						let bnorms = &base_normals[bsm_idx];
						for tri in &bsm.indices {
							let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
							if i0 >= bsm.positions.len() || i1 >= bsm.positions.len() || i2 >= bsm.positions.len() {
								continue;
							}
							let (a, b, c) = (bsm.positions[i0], bsm.positions[i1], bsm.positions[i2]);
							// Quick AABB lower bound reject
							let dx = if p[0] < a[0].min(b[0]).min(c[0]) {
								a[0].min(b[0]).min(c[0]) - p[0]
							} else if p[0] > a[0].max(b[0]).max(c[0]) {
								p[0] - a[0].max(b[0]).max(c[0])
							} else {
								0.0
							};
							if dx * dx >= best_dist_sq {
								continue;
							}
							let dy = if p[1] < a[1].min(b[1]).min(c[1]) {
								a[1].min(b[1]).min(c[1]) - p[1]
							} else if p[1] > a[1].max(b[1]).max(c[1]) {
								p[1] - a[1].max(b[1]).max(c[1])
							} else {
								0.0
							};
							if dx * dx + dy * dy >= best_dist_sq {
								continue;
							}

							let ab = sub(b, a);
							let ac = sub(c, a);
							let ap = sub(p, a);
							let d1 = dot(ab, ap);
							let d2 = dot(ac, ap);
							let (q, b0, b1, b2) = if d1 <= 0.0 && d2 <= 0.0 {
								(a, 1.0, 0.0, 0.0)
							} else {
								let bp = sub(p, b);
								let d3 = dot(ab, bp);
								let d4 = dot(ac, bp);
								if d3 >= 0.0 && d4 <= d3 {
									(b, 0.0, 1.0, 0.0)
								} else {
									let vc = d1 * d4 - d3 * d2;
									if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
										let v = d1 / (d1 - d3);
										(add(a, mul(ab, v)), 1.0 - v, v, 0.0)
									} else {
										let cp = sub(p, c);
										let d5 = dot(ab, cp);
										let d6 = dot(ac, cp);
										if d6 >= 0.0 && d5 <= d6 {
											(c, 0.0, 0.0, 1.0)
										} else {
											let vb = d5 * d2 - d1 * d6;
											if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
												let u = d2 / (d2 - d6);
												(add(a, mul(ac, u)), 1.0 - u, 0.0, u)
											} else {
												let va = d3 * d6 - d5 * d4;
												if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
													let u = (d4 - d3) / ((d4 - d3) + (d5 - d6));
													(add(b, mul(sub(c, b), u)), 0.0, 1.0 - u, u)
												} else {
													let denom = 1.0 / (va + vb + vc);
													let v = vb * denom;
													let u = vc * denom;
													(add(a, add(mul(ab, v), mul(ac, u))), 1.0 - v - u, v, u)
												}
											}
										}
									}
								}
							};

							let delta = sub(q, p);
							let dist_sq = dot(delta, delta);
							if dist_sq < best_dist_sq {
								best_dist_sq = dist_sq;
								let na = bnorms[i0];
								let nb = bnorms[i1];
								let nc = bnorms[i2];
								best_normal = norm(add(mul(na, b0), add(mul(nb, b1), mul(nc, b2))));
							}
						}
					}

					let cur = out_normals[vi];
					out_normals[vi] = norm(add(mul(cur, 1.0 - w), mul(best_normal, w)));
				}

				out.normals = out_normals;
				out
			})
			.collect();

		Self { submeshes: new_submeshes, joints: self.joints.clone() }
	}

	/// Binds `joints` to `self`, preserving any explicit per-vertex joint weights and
	/// auto-skinning any unskinned submeshes via distance to each bone segment.
	pub fn skin(&self, joints: &[JointDef], sharpness: f32) -> Self {
		if joints.is_empty() {
			return self.clone();
		}
		let max_j = joints.len().saturating_sub(1) as u16;
		let sharp = sharpness.max(0.01);

		let dist_sq_seg = |p: [f32; 3], a: [f32; 3], b: [f32; 3]| -> f32 {
			let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
			let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
			let len_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
			let t = if len_sq > 1e-10 {
				((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / len_sq).clamp(0.0, 1.0)
			} else {
				0.0
			};
			let dx = ap[0] - ab[0] * t;
			let dy = ap[1] - ab[1] * t;
			let dz = ap[2] - ab[2] * t;
			dx * dx + dy * dy + dz * dz
		};

		let new_submeshes = self
			.submeshes
			.iter()
			.map(|sm| {
				let mut out = sm.clone();
				if sm.joints.len() == sm.positions.len() && sm.weights.len() == sm.positions.len() {
					for (js, ws) in out.joints.iter_mut().zip(out.weights.iter_mut()) {
						for k in 0..4 {
							js[k] = js[k].min(max_j);
							if !ws[k].is_finite() || ws[k] < 0.0 {
								ws[k] = 0.0;
							}
						}
						let sum = ws[0] + ws[1] + ws[2] + ws[3];
						if sum > 1e-8 {
							for w in ws.iter_mut() {
								*w /= sum;
							}
						} else {
							*ws = [1.0, 0.0, 0.0, 0.0];
						}
					}
					return out;
				}

				let mut out_joints = Vec::with_capacity(sm.positions.len());
				let mut out_weights = Vec::with_capacity(sm.positions.len());
				for &p in &sm.positions {
					let mut best = [(0u16, 0.0f32); 4];
					for (ji, j) in joints.iter().enumerate() {
						let a = if j.parent >= 0 && (j.parent as usize) < joints.len() {
							joints[j.parent as usize].position
						} else {
							j.position
						};
						let d2 = dist_sq_seg(p, a, j.position);
						let r = j.radius.max(0.04);
						let w = (-sharp * d2 / (r * r)).exp();
						if w > best[3].1 {
							best[3] = (ji as u16, w);
							// Insertion sort descending
							for k in (0..3).rev() {
								if best[k + 1].1 > best[k].1 {
									best.swap(k, k + 1);
								}
							}
						}
					}
					let sum = best[0].1 + best[1].1 + best[2].1 + best[3].1;
					if sum > 1e-8 {
						out_joints.push([best[0].0, best[1].0, best[2].0, best[3].0]);
						out_weights.push([best[0].1 / sum, best[1].1 / sum, best[2].1 / sum, best[3].1 / sum]);
					} else {
						out_joints.push([0, 0, 0, 0]);
						out_weights.push([1.0, 0.0, 0.0, 0.0]);
					}
				}
				out.joints = out_joints;
				out.weights = out_weights;
				out
			})
			.collect();

		Self {
			submeshes: new_submeshes,
			joints: joints.to_vec(),
		}
	}
}

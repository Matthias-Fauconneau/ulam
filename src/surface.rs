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

#[derive(Debug, Clone, PartialEq)]
pub struct SubMesh {
	pub positions: Vec<[f32; 3]>,
	pub colors: Vec<[f32; 3]>,
	pub uvs: Vec<[f32; 2]>,
	pub biome_weights: Vec<f32>,
	pub indices: Vec<[u32; 3]>,
	pub material: PbrMaterial,
	pub texture: Option<Rc<TextureData>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Surface {
	pub submeshes: Vec<SubMesh>,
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
				colors,
				uvs: Vec::new(),
				biome_weights,
				indices,
				material: PbrMaterial::default(),
				texture: None,
			}],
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
				colors: Vec::new(),
				uvs,
				biome_weights: Vec::new(),
				indices,
				material: PbrMaterial::default(),
				texture: Some(texture),
			}],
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
					colors: sm.colors.clone(),
					uvs: sm.uvs.clone(),
					biome_weights: sm.biome_weights.clone(),
					indices: sm.indices.clone(),
					material: PbrMaterial {
						name: name.clone(),
						roughness: r,
						metallic: m,
						alpha_cutoff: ac,
						alpha_mode,
					},
					texture: sm.texture.clone(),
				})
				.collect(),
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
					indices: sm.indices.clone(),
					colors: sm.colors.clone(),
					uvs: sm.uvs.clone(),
					biome_weights: sm.biome_weights.clone(),
					material: sm.material.clone(),
					texture: sm.texture.clone(),
				})
				.collect(),
		}
	}

	pub fn combine<'t>(surfaces: impl IntoIterator<Item = &'t Surface>) -> Self {
		let mut grouped: Vec<SubMesh> = Vec::new();

		for s in surfaces.into_iter() {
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

		Self { submeshes: grouped }
	}
}

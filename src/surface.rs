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

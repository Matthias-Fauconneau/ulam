mod export;
mod geometry;
mod metadata;
mod png;
#[cfg(test)]
mod tests;

pub use export::{export_surface_glb, export_surface_glb_with_metadata};
#[cfg(test)]
pub use export::export_glb;
pub use metadata::{GlbMetadata, GlbParamMetadata, GlbParamValue, format_command_line, quote_shell_arg};
pub(crate) use png::{encode_png_l8, encode_png_rgb_bytes, encode_png_rgba_bytes};
use geometry::{
	compute_joint_pose_rotation, compute_smooth_normals, compute_tangents,
	decompose_mat4_trs, mat4_to_gltf_column_major,
};
use metadata::{escape_json_str, json_f32, root_extras_json, submesh_meta_json};
use png::embed_png_texture;

use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use image::{ColorType, ImageEncoder, codecs::png::PngEncoder};
use crate::surface::{AlphaMode, JointDef, PbrMaterial, SubMesh, Surface};
#[cfg(test)]
use crate::surface::TextureData;

#[cfg(test)]
pub struct MeshData {
    pub positions: Vec<[f32; 3]>,
    pub colors: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}


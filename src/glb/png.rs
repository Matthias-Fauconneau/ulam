use super::*;

pub(crate) fn encode_png_rgb_bytes(rgb: &[u8], width: u32, height: u32) -> io::Result<Vec<u8>> {
    let mut png_bytes = Vec::new();
    PngEncoder::new(&mut png_bytes)
        .write_image(rgb, width, height, ColorType::Rgb8.into())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(png_bytes)
}

pub(crate) fn encode_png_rgba_bytes(rgb: &[u8], alpha: &[u8], width: u32, height: u32) -> io::Result<Vec<u8>> {
    let mut rgba = Vec::with_capacity(rgb.len() / 3 * 4);
    for (c, &a) in rgb.chunks_exact(3).zip(alpha.iter()) {
        rgba.push(c[0]);
        rgba.push(c[1]);
        rgba.push(c[2]);
        rgba.push(a);
    }
    let mut png_bytes = Vec::new();
    PngEncoder::new(&mut png_bytes)
        .write_image(&rgba, width, height, ColorType::Rgba8.into())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(png_bytes)
}

pub(crate) fn encode_png_l8(mask: &[u8], width: u32, height: u32) -> io::Result<Vec<u8>> {
    let mut png_bytes = Vec::new();
    PngEncoder::new(&mut png_bytes)
        .write_image(mask, width, height, ColorType::L8.into())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(png_bytes)
}

pub(super) fn embed_png_texture(
    png_bytes: &[u8],
    bin_data: &mut Vec<u8>,
    buffer_views_json: &mut Vec<String>,
    images_json: &mut Vec<String>,
    textures_json: &mut Vec<String>,
) -> usize {
    while bin_data.len() % 4 != 0 {
        bin_data.push(0x00);
    }
    let bv = buffer_views_json.len();
    let offset = bin_data.len();
    bin_data.extend_from_slice(png_bytes);
    let len = bin_data.len() - offset;
    while bin_data.len() % 4 != 0 {
        bin_data.push(0x00);
    }
    buffer_views_json.push(format!(
        r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#,
        offset, len
    ));
    let img_idx = images_json.len();
    images_json.push(format!(r#"{{"bufferView":{},"mimeType":"image/png"}}"#, bv));
    let tex_idx = textures_json.len();
    textures_json.push(format!(r#"{{"sampler":0,"source":{}}}"#, img_idx));
    tex_idx
}


#!/usr/bin/env -S cargo -Zscript
---
package= { edition= "2024" }

[dependencies]
ab_glyph= '*'
clap= { version= '*', features= ["derive"] }
hex= '*'
image= { version= '*', default-features= false, features= ["png", "jpeg"] }
serde= { version = '*', features= ["derive"] }
serde_json = '*'
sha2 = '*'
shlex = '*'
tempfile = '*'

[profile.dev]
opt-level = 3
---

use ab_glyph::{Font, FontArc, PxScale, ScaleFont, point};
use clap::Parser;
use image::{
    DynamicImage, ImageDecoder, ImageReader, Rgb, RgbImage, RgbaImage,
    imageops::{self, FilterType},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Command,
};

const DEFAULT_FONT_PATH: &str = "/usr/share/fonts/dejavu/DejaVuSans.ttf";
const LABEL_BANNER_HEIGHT: u32 = 20;
const LABEL_FONT_SIZE: f32 = 13.0;

#[derive(Parser, Debug)]
#[command(
    about = "Render multi-angle lit + normals + clay inspection sheets and optional reference comparisons for .glb models."
)]
struct Cli {
    /// Path to .glb or .gltf model
    model: PathBuf,
    /// Output PNG path
    #[arg(short, long)]
    output: PathBuf,
    /// Semicolon-separated views for contact sheet
    #[arg(long, default_value = "front;25,10;right")]
    views: String,
    /// Comma-separated glbviewer modes for contact sheet
    #[arg(long, default_value = "lit,normals,clay")]
    modes: String,
    /// Per-tile size passed to glbviewer
    #[arg(long, default_value = "512x384")]
    size: String,
    /// Optional vertical FOV in degrees passed to glbviewer
    #[arg(long)]
    fov: Option<String>,
    /// Optional zoom factor passed to glbviewer
    #[arg(long)]
    zoom: Option<String>,
    /// Optional X,Y,Z focus point passed to glbviewer
    #[arg(long)]
    target: Option<String>,
    /// Optional part name(s) passed to glbviewer --part
    #[arg(long)]
    part: Option<String>,
    /// Optional part name(s) to frame without highlighting via --frame-part
    #[arg(long)]
    frame_part: Option<String>,
    /// Optional part name(s) to hide via glbviewer --hide-part
    #[arg(long)]
    hide_part: Option<String>,
    /// Rigging pose JOINT=YAW,PITCH[,ROLL] (repeatable)
    #[arg(long)]
    pose: Vec<String>,
    /// Optional .pose file from align-glb (--view, --fov, --pose)
    #[arg(long)]
    pose_file: Option<PathBuf>,
    /// Use orthographic projection
    #[arg(long)]
    ortho: bool,
    /// Optional lighting preset forwarded to glbviewer (studio, outdoor, neutral)
    #[arg(long)]
    light_preset: Option<String>,
    /// Optional directional key-light intensity forwarded to glbviewer
    #[arg(long)]
    key_intensity: Option<String>,
    /// Optional constant ambient fill intensity forwarded to glbviewer
    #[arg(long)]
    ambient_intensity: Option<String>,
    /// Optional pre-tonemap exposure multiplier forwarded to glbviewer
    #[arg(long)]
    exposure: Option<String>,
    /// Enable wireframe overlay
    #[arg(long)]
    wireframe: bool,
    /// Reference image for side-by-side comparison
    #[arg(long = "ref")]
    reference: Option<PathBuf>,
    /// Per-view reference image VIEW=PATH for contact sheet ref column (repeatable)
    #[arg(long = "view-ref")]
    view_ref: Vec<String>,
    /// Per-view precomputed reference normal image VIEW=PATH for ref-normals column (repeatable)
    #[arg(long = "view-ref-normals")]
    view_ref_normals: Vec<String>,
    /// Per-view precomputed reference depth image VIEW=PATH for ref-depth column (repeatable)
    #[arg(long = "view-ref-depth")]
    view_ref_depth: Vec<String>,
    /// Per-view crop box VIEW=x0,y0,x1,y1 (0..1 normalized or pixels) for ref/ref-normals/ref-depth (repeatable)
    #[arg(long = "view-ref-crop")]
    view_ref_crop: Vec<String>,
    /// Comma-separated contact sheet columns in display order (e.g. ref,ref-normals,lit,view-normals)
    #[arg(long)]
    columns: Option<String>,
    /// Camera view matching --ref (default: from --pose-file or 25,10)
    #[arg(long)]
    ref_view: Option<String>,
    /// Optional crop box 'x0,y0,x1,y1' (0..1 normalized or pixels) for --ref
    #[arg(long)]
    ref_crop: Option<String>,
    /// Optional crop box 'x0,y0,x1,y1' (0..1 normalized or pixels) for comparison renders
    #[arg(long)]
    render_crop: Option<String>,
    /// Auto-crop both --ref and comparison renders tightly to their non-white foreground bounding box
    #[arg(long)]
    fit_bbox: bool,
    /// Run scripts/crop.rs --union on both --ref and lit render for symmetric landmark framing
    #[arg(long)]
    crop_prompt: Option<String>,
    /// Repeatable label filter passed as --keep to scripts/crop.rs (with --crop-prompt)
    #[arg(long)]
    crop_keep: Vec<String>,
    /// Padding fraction passed as --pad to scripts/crop.rs
    #[arg(long, default_value_t = 0.35)]
    crop_pad: f64,
    /// Confidence threshold passed as --threshold to scripts/crop.rs
    #[arg(long, default_value_t = 0.15)]
    crop_threshold: f64,
    /// Pass --cpu to scripts/crop.rs to run inference on CPU instead of CUDA
    #[arg(long)]
    crop_cpu: bool,
    /// Skip running crop.rs on the render; reuse the last cached render bbox for this model/view/prompt
    #[arg(long)]
    skip_render_bbox: bool,
    /// Gaussian blur radius before reference Sobel edges
    #[arg(long, default_value_t = 2.0)]
    ref_edge_blur: f32,
    /// Optional precomputed reference normal image (.png or .exr) to include in comparison
    #[arg(long)]
    ref_normals: Option<PathBuf>,
    /// Optional precomputed reference depth image (.png or .exr) to include in comparison
    #[arg(long)]
    ref_depth: Option<PathBuf>,
    /// Run scripts/marigold-depth.py and scripts/marigold-normals.py on the (cropped) --ref
    #[arg(long)]
    vision_map: bool,
    /// Unused legacy flag (kept for CLI compatibility; detection is handled by --crop-prompt)
    #[arg(long)]
    vision_detect: Option<String>,
    /// Output only the side-by-side reference vs lit panel (skips clay, normals, depth, edges, palette)
    #[arg(long)]
    ref_lit_only: bool,
    /// Skip rendering the multi-view contact sheet (useful when only generating --ref comparison)
    #[arg(long)]
    no_sheet: bool,
    /// Previous render image for before/after pixel diff and near-zero-change warning
    #[arg(long)]
    prev: Option<PathBuf>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Detection {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    score: f32,
    label: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct CropCacheEntry {
    union_box: Option<String>,
    detections: Vec<(f32, f32, f32, f32, f32, String)>,
}

#[derive(Debug, Serialize, Deserialize)]
struct RenderBboxCacheEntry {
    render_crop: Option<String>,
    #[serde(default)]
    detections: Vec<(f32, f32, f32, f32, f32, String)>,
}

fn repo_root() -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| manifest_dir.to_path_buf())
}

fn find_glbviewer() -> String {
    let local_bin = repo_root()
        .join("glbviewer")
        .join("target")
        .join("release")
        .join("glbviewer");
    if let Ok(meta) = fs::metadata(&local_bin)
        && meta.is_file()
        && (meta.permissions().mode() & 0o111) != 0
    {
        return local_bin.to_string_lossy().into_owned();
    }
    "glbviewer".to_string()
}

fn load_system_font() -> Result<FontArc, String> {
    let default_path = Path::new(DEFAULT_FONT_PATH);
    if let Ok(bytes) = fs::read(default_path) {
        return FontArc::try_from_vec(bytes)
            .map_err(|error| format!("Failed to parse font {DEFAULT_FONT_PATH}: {error}"));
    }

    let output = Command::new("fc-match")
        .args(["-f", "%{file}", "sans-serif"])
        .output()
        .map_err(|error| {
            format!(
                "Default font {DEFAULT_FONT_PATH} is missing and fc-match could not run: {error}"
            )
        })?;
    if !output.status.success() {
        return Err(format!(
            "Default font {DEFAULT_FONT_PATH} is missing and fc-match failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let matched = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if matched.is_empty() {
        return Err(format!(
            "Default font {DEFAULT_FONT_PATH} is missing and fc-match returned no path"
        ));
    }
    let bytes = fs::read(&matched)
        .map_err(|error| format!("Failed to read fallback font '{matched}': {error}"))?;
    FontArc::try_from_vec(bytes)
        .map_err(|error| format!("Failed to parse fallback font '{matched}': {error}"))
}

fn parse_box(spec: &str, width: u32, height: u32) -> Result<(u32, u32, u32, u32), String> {
    let parts: Vec<f64> = spec
        .split(',')
        .map(|part| {
            part.trim()
                .parse::<f64>()
                .map_err(|_| format!("Invalid number '{part}' in crop box: {spec}"))
        })
        .collect::<Result<_, _>>()?;
    if parts.len() != 4 {
        return Err(format!(
            "Expected 4 comma-separated values for crop box, got: {spec}"
        ));
    }
    let (raw_x0, raw_y0, raw_x1, raw_y1) = if parts.iter().all(|&value| (0.0..=1.0).contains(&value))
    {
        (
            parts[0] * width as f64,
            parts[1] * height as f64,
            parts[2] * width as f64,
            parts[3] * height as f64,
        )
    } else {
        (parts[0], parts[1], parts[2], parts[3])
    };
    let max_x = width.max(1);
    let max_y = height.max(1);
    let x0 = (raw_x0.max(0.0) as u32).min(max_x.saturating_sub(1));
    let y0 = (raw_y0.max(0.0) as u32).min(max_y.saturating_sub(1));
    let x1 = (raw_x1.max(0.0) as u32).clamp(x0 + 1, max_x);
    let y1 = (raw_y1.max(0.0) as u32).clamp(y0 + 1, max_y);
    Ok((x0, y0, x1, y1))
}

fn crop_rgb(image: &RgbImage, box_px: (u32, u32, u32, u32)) -> RgbImage {
    let (x0, y0, x1, y1) = box_px;
    let width = x1.saturating_sub(x0).max(1);
    let height = y1.saturating_sub(y0).max(1);
    imageops::crop_imm(image, x0, y0, width, height).to_image()
}

fn scaled_render_size(size: &str, render_crop: Option<&str>) -> String {
    let Some(crop_spec) = render_crop else {
        return size.to_string();
    };
    let parts: Result<Vec<f64>, _> = crop_spec
        .split(',')
        .map(|part| part.trim().parse::<f64>())
        .collect();
    let Ok(parts) = parts else {
        return size.to_string();
    };
    if parts.len() != 4 || !parts.iter().all(|&value| (0.0..=1.0).contains(&value)) {
        return size.to_string();
    }
    let fraction = (parts[2] - parts[0]).min(parts[3] - parts[1]).max(0.1);
    let scale = (1.0 / fraction).min(4.0);
    let lower = size.to_ascii_lowercase();
    if let Some((width_str, height_str)) = lower.split_once('x')
        && let (Ok(width), Ok(height)) = (width_str.parse::<f64>(), height_str.parse::<f64>())
    {
        let scaled_w = ((width * scale).round() as u32).min(2048);
        let scaled_h = ((height * scale).round() as u32).min(2048);
        return format!("{scaled_w}x{scaled_h}");
    }
    if let Ok(value) = size.parse::<f64>() {
        return ((value * scale).round() as u32).min(2048).to_string();
    }
    size.to_string()
}

fn open_image_with_exif(path: &Path) -> Result<DynamicImage, String> {
    let reader = ImageReader::open(path)
        .map_err(|error| format!("Failed to open {}: {error}", path.display()))?
        .with_guessed_format()
        .map_err(|error| format!("Failed to detect format for {}: {error}", path.display()))?;
    let mut decoder = reader
        .into_decoder()
        .map_err(|error| format!("Failed to decode {}: {error}", path.display()))?;
    let orientation = decoder.orientation().ok();
    let mut image = DynamicImage::from_decoder(decoder)
        .map_err(|error| format!("Failed to read pixels from {}: {error}", path.display()))?;
    if let Some(orientation) = orientation {
        image.apply_orientation(orientation);
    }
    Ok(image)
}

fn composite_on_neutral(image: &DynamicImage, background: [u8; 3]) -> RgbImage {
    if image.color().has_alpha() {
        let rgba: RgbaImage = image.to_rgba8();
        let (width, height) = rgba.dimensions();
        let mut output = RgbImage::new(width, height);
        for (x, y, pixel) in rgba.enumerate_pixels() {
            let alpha = pixel[3] as f32 / 255.0;
            let inv = 1.0 - alpha;
            let red = (pixel[0] as f32 * alpha + background[0] as f32 * inv)
                .round()
                .clamp(0.0, 255.0) as u8;
            let green = (pixel[1] as f32 * alpha + background[1] as f32 * inv)
                .round()
                .clamp(0.0, 255.0) as u8;
            let blue = (pixel[2] as f32 * alpha + background[2] as f32 * inv)
                .round()
                .clamp(0.0, 255.0) as u8;
            output.put_pixel(x, y, Rgb([red, green, blue]));
        }
        output
    } else {
        image.to_rgb8()
    }
}

fn load_image_any(path: &Path) -> Result<RgbImage, String> {
    let is_exr = path
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("exr"));
    if is_exr {
        let image = image::open(path)
            .map_err(|error| format!("Failed to decode EXR {}: {error}", path.display()))?;
        let rgb32 = image.into_rgb32f();
        let (width, height) = rgb32.dimensions();
        let mut output = RgbImage::new(width, height);
        for (x, y, pixel) in rgb32.enumerate_pixels() {
            output.put_pixel(
                x,
                y,
                Rgb([
                    (pixel[0].clamp(0.0, 1.0) * 255.0) as u8,
                    (pixel[1].clamp(0.0, 1.0) * 255.0) as u8,
                    (pixel[2].clamp(0.0, 1.0) * 255.0) as u8,
                ]),
            );
        }
        return Ok(output);
    }
    let image = open_image_with_exif(path)?;
    Ok(composite_on_neutral(&image, [255, 255, 255]))
}

fn to_gray_f32(image: &RgbImage) -> Vec<f32> {
    image
        .pixels()
        .map(|pixel| {
            (0.299 * pixel[0] as f32 + 0.587 * pixel[1] as f32 + 0.114 * pixel[2] as f32) / 255.0
        })
        .collect()
}

fn gaussian_blur_gray(input: &[f32], width: usize, height: usize, radius: f32) -> Vec<f32> {
    if radius <= 0.0 || width == 0 || height == 0 {
        return input.to_vec();
    }
    let half_size = (radius * 3.0).ceil() as isize;
    let two_sigma_sq = 2.0 * radius * radius;
    let mut kernel = Vec::with_capacity((half_size * 2 + 1) as usize);
    let mut sum = 0.0_f32;
    for offset in -half_size..=half_size {
        let weight = (-((offset * offset) as f32) / two_sigma_sq).exp();
        kernel.push(weight);
        sum += weight;
    }
    for weight in &mut kernel {
        *weight /= sum;
    }

    let mut horizontal = vec![0.0_f32; width * height];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut acc = 0.0_f32;
            for (k_idx, &weight) in kernel.iter().enumerate() {
                let offset = k_idx as isize - half_size;
                let sample_x = (x as isize + offset).clamp(0, width as isize - 1) as usize;
                acc += input[row + sample_x] * weight;
            }
            horizontal[row + x] = acc;
        }
    }

    let mut output = vec![0.0_f32; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut acc = 0.0_f32;
            for (k_idx, &weight) in kernel.iter().enumerate() {
                let offset = k_idx as isize - half_size;
                let sample_y = (y as isize + offset).clamp(0, height as isize - 1) as usize;
                acc += horizontal[sample_y * width + x] * weight;
            }
            output[y * width + x] = acc;
        }
    }
    output
}

fn sobel_edges(image: &RgbImage, blur_radius: f32) -> RgbImage {
    let width = image.width() as usize;
    let height = image.height() as usize;
    let mut gray = to_gray_f32(image);
    if blur_radius > 0.0 {
        gray = gaussian_blur_gray(&gray, width, height, blur_radius);
    }
    let gain = if blur_radius > 0.0 { 2.6 } else { 1.8 };
    let sample = |x: isize, y: isize| -> f32 {
        let cx = x.clamp(0, width.saturating_sub(1) as isize) as usize;
        let cy = y.clamp(0, height.saturating_sub(1) as isize) as usize;
        gray[cy * width + cx]
    };

    let mut output = RgbImage::new(image.width(), image.height());
    for y in 0..height {
        for x in 0..width {
            let xi = x as isize;
            let yi = y as isize;
            let gx = -sample(xi - 1, yi - 1) + sample(xi + 1, yi - 1) - 2.0 * sample(xi - 1, yi)
                + 2.0 * sample(xi + 1, yi)
                - sample(xi - 1, yi + 1)
                + sample(xi + 1, yi + 1);
            let gy = -sample(xi - 1, yi - 1) - 2.0 * sample(xi, yi - 1) - sample(xi + 1, yi - 1)
                + sample(xi - 1, yi + 1)
                + 2.0 * sample(xi, yi + 1)
                + sample(xi + 1, yi + 1);
            let magnitude = (gx * gx + gy * gy).sqrt();
            let clamped = (magnitude * gain).clamp(0.0, 1.0);
            let value = ((1.0 - clamped) * 255.0) as u8;
            output.put_pixel(x as u32, y as u32, Rgb([value, value, value]));
        }
    }
    output
}

fn foreground_bbox(image: &RgbImage, pad_frac: f32) -> Option<(u32, u32, u32, u32)> {
    let (width, height) = image.dimensions();
    let mut min_x = width;
    let mut min_y = height;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut found = false;
    for y in 0..height {
        for x in 0..width {
            let px = image.get_pixel(x, y);
            if px[0] < 245 || px[1] < 245 || px[2] < 245 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
                found = true;
            }
        }
    }
    if !found {
        return None;
    }
    let bw = (max_x - min_x) as f32;
    let bh = (max_y - min_y) as f32;
    let px_pad = (bw.max(bh) * pad_frac).round() as u32;
    Some((
        min_x.saturating_sub(px_pad),
        min_y.saturating_sub(px_pad),
        (max_x + px_pad).min(width),
        (max_y + px_pad).min(height),
    ))
}

fn edge_overlay(ref_image: &RgbImage, clay_image: &RgbImage, blur_radius: f32) -> RgbImage {
    let (width, height) = clay_image.dimensions();
    let ref_resized = if ref_image.dimensions() == (width, height) {
        ref_image.clone()
    } else {
        imageops::resize(ref_image, width, height, FilterType::Lanczos3)
    };
    let ref_edges = sobel_edges(&ref_resized, blur_radius);
    let clay_edges = sobel_edges(clay_image, 0.0);

    let mut output = RgbImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let ref_px = ref_resized.get_pixel(x, y);
            let ref_strength = 1.0 - ref_edges.get_pixel(x, y)[0] as f32 / 255.0;
            let clay_strength = 1.0 - clay_edges.get_pixel(x, y)[0] as f32 / 255.0;
            let ref_weight = (ref_strength * 1.4).clamp(0.0, 1.0);
            let clay_weight = (clay_strength * 1.4).clamp(0.0, 1.0);

            let mut red = ref_px[0] as f32 * 0.42 + 255.0 * 0.58;
            let mut green = ref_px[1] as f32 * 0.42 + 255.0 * 0.58;
            let mut blue = ref_px[2] as f32 * 0.42 + 255.0 * 0.58;

            red = red * (1.0 - ref_weight) + 0.0 * ref_weight;
            green = green * (1.0 - ref_weight) + 210.0 * ref_weight;
            blue = blue * (1.0 - ref_weight) + 235.0 * ref_weight;

            red = red * (1.0 - clay_weight) + 235.0 * clay_weight;
            green = green * (1.0 - clay_weight) + 45.0 * clay_weight;
            blue = blue * (1.0 - clay_weight) + 45.0 * clay_weight;

            output.put_pixel(
                x,
                y,
                Rgb([
                    red.clamp(0.0, 255.0) as u8,
                    green.clamp(0.0, 255.0) as u8,
                    blue.clamp(0.0, 255.0) as u8,
                ]),
            );
        }
    }
    output
}

fn quantile(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f32;
    let lower = pos.floor() as usize;
    let upper = pos.ceil() as usize;
    let frac = pos - lower as f32;
    sorted[lower] * (1.0 - frac) + sorted[upper] * frac
}

fn normalize_depth_png(path: &Path, crop_box: Option<&str>) -> Result<RgbImage, String> {
    let mut raw = image::open(path)
        .map_err(|error| format!("Failed to open depth PNG {}: {error}", path.display()))?;
    if let Some(box_spec) = crop_box {
        let (x0, y0, x1, y1) = parse_box(box_spec, raw.width(), raw.height())?;
        raw = raw.crop_imm(x0, y0, (x1 - x0).max(1), (y1 - y0).max(1));
    }
    let width = raw.width();
    let height = raw.height();
    let values: Vec<f32> = match raw {
        DynamicImage::ImageLuma16(gray16) => {
            gray16.pixels().map(|pixel| pixel[0] as f32).collect()
        }
        DynamicImage::ImageLumaA16(gray16) => {
            gray16.pixels().map(|pixel| pixel[0] as f32).collect()
        }
        other => other
            .to_luma8()
            .pixels()
            .map(|pixel| pixel[0] as f32)
            .collect(),
    };
    let mut foreground: Vec<f32> = values.iter().copied().filter(|&v| v > 0.0).collect();
    let mut output = RgbImage::new(width, height);
    if foreground.is_empty() {
        return Ok(output);
    }
    foreground.sort_by(f32::total_cmp);
    let low = quantile(&foreground, 0.25);
    let high = quantile(&foreground, 0.99);
    let denom = (high - low).max(1e-6);

    for (index, &value) in values.iter().enumerate() {
        let norm = if value <= 0.0 {
            0.0
        } else {
            ((value - low) / denom).clamp(0.0, 1.0)
        };
        let byte = (norm * 255.0) as u8;
        let x = (index as u32) % width;
        let y = (index as u32) / width;
        output.put_pixel(x, y, Rgb([byte, byte, byte]));
    }
    Ok(output)
}

fn draw_filled_rect(image: &mut RgbImage, x0: i32, y0: i32, x1: i32, y1: i32, color: [u8; 3]) {
    let width = image.width() as i32;
    let height = image.height() as i32;
    let start_x = x0.max(0);
    let start_y = y0.max(0);
    let end_x = x1.min(width);
    let end_y = y1.min(height);
    for y in start_y..end_y {
        for x in start_x..end_x {
            image.put_pixel(x as u32, y as u32, Rgb(color));
        }
    }
}

fn measure_text_width(font: &FontArc, px_scale: f32, text: &str) -> u32 {
    let scaled = font.as_scaled(PxScale::from(px_scale));
    let mut width = 0.0_f32;
    let mut previous = None;
    for ch in text.chars() {
        let glyph_id = font.glyph_id(ch);
        if let Some(prev_id) = previous {
            width += scaled.kern(prev_id, glyph_id);
        }
        width += scaled.h_advance(glyph_id);
        previous = Some(glyph_id);
    }
    width.ceil().max(0.0) as u32
}

fn draw_text(
    image: &mut RgbImage,
    font: &FontArc,
    x: i32,
    y: i32,
    px_scale: f32,
    text: &str,
    color: [u8; 3],
) {
    let scaled = font.as_scaled(PxScale::from(px_scale));
    let baseline = y as f32 + scaled.ascent();
    let mut cursor_x = x as f32;
    let mut previous = None;
    let width = image.width() as i32;
    let height = image.height() as i32;

    for ch in text.chars() {
        let glyph_id = font.glyph_id(ch);
        if let Some(prev_id) = previous {
            cursor_x += scaled.kern(prev_id, glyph_id);
        }
        let glyph = glyph_id.with_scale_and_position(px_scale, point(cursor_x, baseline));
        if let Some(outlined) = font.outline_glyph(glyph) {
            let bounds = outlined.px_bounds();
            let base_x = bounds.min.x.floor() as i32;
            let base_y = bounds.min.y.floor() as i32;
            outlined.draw(|gx, gy, coverage| {
                let px = base_x + gx as i32;
                let py = base_y + gy as i32;
                if px < 0 || py < 0 || px >= width || py >= height {
                    return;
                }
                let alpha = coverage.clamp(0.0, 1.0);
                if alpha <= 0.0 {
                    return;
                }
                let bg = image.get_pixel(px as u32, py as u32);
                let inv = 1.0 - alpha;
                let red = (color[0] as f32 * alpha + bg[0] as f32 * inv).round() as u8;
                let green = (color[1] as f32 * alpha + bg[1] as f32 * inv).round() as u8;
                let blue = (color[2] as f32 * alpha + bg[2] as f32 * inv).round() as u8;
                image.put_pixel(px as u32, py as u32, Rgb([red, green, blue]));
            });
        }
        cursor_x += scaled.h_advance(glyph_id);
        previous = Some(glyph_id);
    }
}

fn add_label(image: &RgbImage, text: &str, font: &FontArc) -> RgbImage {
    let mut output = image.clone();
    let text_w = measure_text_width(font, LABEL_FONT_SIZE, text);
    let banner_w = (text_w + 14).min(output.width()) as i32;
    draw_filled_rect(
        &mut output,
        0,
        0,
        banner_w,
        LABEL_BANNER_HEIGHT as i32,
        [24, 24, 24],
    );
    draw_text(
        &mut output,
        font,
        6,
        3,
        LABEL_FONT_SIZE,
        text,
        [245, 245, 245],
    );
    output
}

fn foreground_palette_bar(image: &RgbImage, width: u32, height: u32, bins: usize) -> RgbImage {
    let mut bar = RgbImage::from_pixel(width, height, Rgb([210, 210, 210]));
    let mut pixels: Vec<(f32, [f32; 3])> = Vec::new();
    for pixel in image.pixels() {
        if pixel[0] < 248 || pixel[1] < 248 || pixel[2] < 248 {
            let luminance =
                0.2126 * pixel[0] as f32 + 0.7152 * pixel[1] as f32 + 0.0722 * pixel[2] as f32;
            pixels.push((
                luminance,
                [pixel[0] as f32, pixel[1] as f32, pixel[2] as f32],
            ));
        }
    }
    if pixels.len() < bins {
        return bar;
    }
    let mut luminances: Vec<f32> = pixels.iter().map(|&(lum, _)| lum).collect();
    luminances.sort_by(f32::total_cmp);
    let edges: Vec<f32> = (0..=bins)
        .map(|index| quantile(&luminances, index as f32 / bins as f32))
        .collect();
    let total_sum = pixels.iter().fold([0.0_f32; 3], |acc, &(_, rgb)| {
        [acc[0] + rgb[0], acc[1] + rgb[1], acc[2] + rgb[2]]
    });
    let total_mean = [
        total_sum[0] / pixels.len() as f32,
        total_sum[1] / pixels.len() as f32,
        total_sum[2] / pixels.len() as f32,
    ];
    let slot_w = width as f32 / bins as f32;

    for index in 0..bins {
        let low = edges[index];
        let high = edges[index + 1];
        let mut sum = [0.0_f32; 3];
        let mut count = 0_usize;
        for &(lum, rgb) in &pixels {
            let in_bin = if index == bins - 1 {
                lum >= low && lum <= high
            } else {
                lum >= low && lum < high
            };
            if in_bin {
                sum[0] += rgb[0];
                sum[1] += rgb[1];
                sum[2] += rgb[2];
                count += 1;
            }
        }
        let mean = if count > 0 {
            [
                sum[0] / count as f32,
                sum[1] / count as f32,
                sum[2] / count as f32,
            ]
        } else {
            total_mean
        };
        let color = [
            mean[0].round().clamp(0.0, 255.0) as u8,
            mean[1].round().clamp(0.0, 255.0) as u8,
            mean[2].round().clamp(0.0, 255.0) as u8,
        ];
        let x0 = (index as f32 * slot_w).round() as i32;
        let x1 = ((index + 1) as f32 * slot_w).round() as i32;
        draw_filled_rect(&mut bar, x0, 0, x1, height as i32, color);
    }
    bar
}

fn palette_comparison_panel(
    ref_image: &RgbImage,
    lit_image: &RgbImage,
    width: u32,
    height: u32,
    font: &FontArc,
) -> RgbImage {
    let mut panel = RgbImage::from_pixel(width, height, Rgb([24, 24, 24]));
    let label_h = LABEL_BANNER_HEIGHT;
    let half_h = (height.saturating_sub(label_h * 2) / 2).max(1);
    let bottom_h = height.saturating_sub(label_h * 2 + half_h).max(1);
    let ref_bar = foreground_palette_bar(ref_image, width, half_h, 5);
    let lit_bar = foreground_palette_bar(lit_image, width, bottom_h, 5);
    imageops::overlay(&mut panel, &ref_bar, 0, label_h as i64);
    draw_text(
        &mut panel,
        font,
        6,
        3,
        LABEL_FONT_SIZE,
        "ref palette (dark -> light)",
        [245, 245, 245],
    );
    let y_lit = label_h + half_h;
    imageops::overlay(&mut panel, &lit_bar, 0, (y_lit + label_h) as i64);
    draw_text(
        &mut panel,
        font,
        6,
        y_lit as i32 + 3,
        LABEL_FONT_SIZE,
        "lit palette (dark -> light)",
        [245, 245, 245],
    );
    panel
}

fn load_pose_file(path: &Path) -> Result<(Option<String>, Option<String>, Vec<String>), String> {
    let content = fs::read_to_string(path)
        .map_err(|error| format!("Failed to read pose file {}: {error}", path.display()))?;
    let tokens = shlex::split(&content)
        .ok_or_else(|| format!("Failed to parse shell tokens in pose file {}", path.display()))?;
    let mut view = None;
    let mut fov = None;
    let mut poses = Vec::new();
    let mut index = 0;
    while index < tokens.len() {
        match tokens[index].as_str() {
            "--view" if index + 1 < tokens.len() => {
                view = Some(tokens[index + 1].clone());
                index += 2;
            }
            "--fov" if index + 1 < tokens.len() => {
                fov = Some(tokens[index + 1].clone());
                index += 2;
            }
            "--pose" if index + 1 < tokens.len() => {
                poses.push(tokens[index + 1].clone());
                index += 2;
            }
            _ => index += 1,
        }
    }
    Ok((view, fov, poses))
}

fn cache_base_dir() -> PathBuf {
    if let Ok(xdg) = env::var("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        return PathBuf::from(xdg).join("ulam").join("crop-cache");
    }
    let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home)
        .join(".cache")
        .join("ulam")
        .join("crop-cache")
}

fn round6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

fn crop_cache_path(
    image_path: &Path,
    prompt: &str,
    keep: &[String],
    pad: f64,
    threshold: f64,
) -> Result<PathBuf, String> {
    let bytes = fs::read(image_path)
        .map_err(|error| format!("Failed to read {}: {error}", image_path.display()))?;
    let mut keep_sorted: Vec<String> = keep.iter().map(|label| label.to_lowercase()).collect();
    keep_sorted.sort();
    let key_meta = serde_json::json!({
        "keep": keep_sorted,
        "pad": round6(pad),
        "prompt": prompt,
        "threshold": round6(threshold),
    });
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    hasher.update(key_meta.to_string().as_bytes());
    let digest = hex::encode(hasher.finalize());
    Ok(cache_base_dir().join(format!("{}.json", &digest[..24])))
}

#[allow(clippy::too_many_arguments)]
fn render_bbox_cache_path(
    model_path: &Path,
    ref_view: &str,
    fov: Option<&str>,
    poses: &[String],
    size: &str,
    ortho: bool,
    prompt: &str,
    keep: &[String],
    pad: f64,
    threshold: f64,
) -> PathBuf {
    let resolved_model = fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf());
    let mut keep_sorted: Vec<String> = keep.iter().map(|label| label.to_lowercase()).collect();
    keep_sorted.sort();
    let key_meta = serde_json::json!({
        "fov": fov,
        "keep": keep_sorted,
        "model": resolved_model.to_string_lossy(),
        "ortho": ortho,
        "pad": round6(pad),
        "poses": poses,
        "prompt": prompt,
        "ref_view": ref_view,
        "size": size,
        "threshold": round6(threshold),
    });
    let mut hasher = Sha256::new();
    hasher.update(key_meta.to_string().as_bytes());
    let digest = hex::encode(hasher.finalize());
    cache_base_dir().join(format!("render-bbox-{}.json", &digest[..24]))
}

fn detections_from_tuples(rows: Vec<(f32, f32, f32, f32, f32, String)>) -> Vec<Detection> {
    rows.into_iter()
        .map(|(x1, y1, x2, y2, score, label)| Detection {
            x1,
            y1,
            x2,
            y2,
            score,
            label,
        })
        .collect()
}

fn detections_to_tuples(detections: &[Detection]) -> Vec<(f32, f32, f32, f32, f32, String)> {
    detections
        .iter()
        .map(|det| (det.x1, det.y1, det.x2, det.y2, det.score, det.label.clone()))
        .collect()
}

fn run_crop_rs(
    image_path: &Path,
    prompt: &str,
    keep: &[String],
    pad: f64,
    threshold: f64,
    crop_cpu: bool,
    tmp_dir: &Path,
) -> (Option<String>, Vec<Detection>) {
    if let Ok(cache_file) = crop_cache_path(image_path, prompt, keep, pad, threshold)
        && let Ok(text) = fs::read_to_string(&cache_file)
        && let Ok(entry) = serde_json::from_str::<CropCacheEntry>(&text)
    {
        return (entry.union_box, detections_from_tuples(entry.detections));
    }

    let crop_script = repo_root().join("scripts").join("crop.rs");
    let stem = image_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("image");
    let out_png = tmp_dir.join(format!("{stem}_union.png"));

    let invoke_crop = |use_cpu: bool| {
        let mut command = Command::new("cargo");
        command
            .arg("-Zscript")
            .arg("--offline")
            .arg(&crop_script)
            .arg("--union")
            .arg("--pad")
            .arg(pad.to_string())
            .arg("--threshold")
            .arg(threshold.to_string());
        if use_cpu {
            command.arg("--cpu");
        }
        for label in keep {
            command.arg("--keep").arg(label);
        }
        command.arg(prompt).arg(image_path).arg(&out_png);
        if env::var_os("CARGO_TARGET_DIR").is_none() {
            command.env(
                "CARGO_TARGET_DIR",
                repo_root().join("target").join("render-compare"),
            );
        }
        command.output()
    };

    let mut output = match invoke_crop(crop_cpu) {
        Ok(output) => output,
        Err(error) => {
            eprintln!(
                "WARNING: failed to launch crop.rs on {}: {error}",
                image_path.display()
            );
            return (None, Vec::new());
        }
    };
    if !output.status.success() && !crop_cpu {
        let stderr_text = String::from_utf8_lossy(&output.stderr);
        if stderr_text.contains("out of memory") || stderr_text.contains("CUDA failure") {
            eprintln!(
                "NOTE: crop.rs CUDA run failed on {}; retrying once with --cpu",
                image_path.display()
            );
            output = match invoke_crop(true) {
                Ok(output) => output,
                Err(error) => {
                    eprintln!(
                        "WARNING: failed to launch crop.rs (--cpu retry) on {}: {error}",
                        image_path.display()
                    );
                    return (None, Vec::new());
                }
            };
        }
    }
    if !output.status.success() {
        eprintln!(
            "WARNING: crop.rs failed on {} (exit {}): {}",
            image_path.display(),
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
        return (None, Vec::new());
    }

    let mut detections = Vec::new();
    let mut union_box = None;
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() == 6 {
            if let (Ok(x1), Ok(y1), Ok(x2), Ok(y2), Ok(score)) = (
                parts[0].parse::<f32>(),
                parts[1].parse::<f32>(),
                parts[2].parse::<f32>(),
                parts[3].parse::<f32>(),
                parts[4].parse::<f32>(),
            ) {
                detections.push(Detection {
                    x1,
                    y1,
                    x2,
                    y2,
                    score,
                    label: parts[5].to_string(),
                });
            }
        } else if parts.len() == 7 && parts[6] == "union" {
            union_box = Some(format!(
                "{},{},{},{}",
                parts[1], parts[2], parts[3], parts[4]
            ));
        }
    }

    if let Ok(cache_file) = crop_cache_path(image_path, prompt, keep, pad, threshold) {
        if let Some(parent) = cache_file.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let entry = CropCacheEntry {
            union_box: union_box.clone(),
            detections: detections_to_tuples(&detections),
        };
        if let Ok(serialized) = serde_json::to_string(&entry) {
            let _ = fs::write(cache_file, serialized);
        }
    }
    (union_box, detections)
}

fn run_glbviewer_batches(batches: &[Vec<String>]) -> Result<(), String> {
    if batches.is_empty() {
        return Ok(());
    }
    let bin = find_glbviewer();
    let worker_ok = (|| -> Result<bool, String> {
        use std::io::{BufRead, Write};
        use std::process::Stdio;
        let mut child = Command::new(&bin)
            .arg("--worker")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| e.to_string())?;
        let req = serde_json::json!({ "batches": batches }).to_string();
        if let Some(mut stdin) = child.stdin.take() {
            let _ = writeln!(stdin, "{req}");
            let _ = writeln!(stdin, r#"{{"quit":true}}"#);
            let _ = stdin.flush();
        }
        let mut ok = false;
        if let Some(stdout) = child.stdout.take() {
            let reader = std::io::BufReader::new(stdout);
            if let Some(Ok(line)) = reader.lines().next()
                && let Ok(val) = serde_json::from_str::<serde_json::Value>(&line)
            {
                ok = val.get("ok").and_then(|v| v.as_bool()) == Some(true);
            }
        }
        let _ = child.wait();
        Ok(ok)
    })()
    .unwrap_or(false);

    if worker_ok {
        return Ok(());
    }
    for batch in batches {
        run_glbviewer(batch)?;
    }
    Ok(())
}

fn run_glbviewer(args: &[String]) -> Result<(), String> {
    let bin = find_glbviewer();
    let output = Command::new(&bin)
        .args(args)
        .output()
        .map_err(|error| format!("Failed to launch {bin}: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "glbviewer failed ({}): {bin} {}\n{}",
            output.status,
            args.join(" "),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(())
}

fn run_vision_map(
    ref_image: &Path,
    out_dir: &Path,
    detect: Option<&str>,
) -> Result<(PathBuf, PathBuf), String> {
    if detect.is_some() {
        eprintln!(
            "Warning: --vision-detect is no longer supported after switching to Marigold; use --crop-prompt instead."
        );
    }
    let scripts_dir = repo_root().join("scripts");
    let depth_script = scripts_dir.join("marigold-depth.py");
    let normals_script = scripts_dir.join("marigold-normals.py");
    let depth_out = out_dir.join("ref_vision_depth.png");
    let normals_out = out_dir.join("ref_vision_normals.png");

    let depth_output = Command::new(&depth_script)
        .arg(ref_image)
        .arg(&depth_out)
        .output()
        .map_err(|error| format!("Failed to run marigold-depth.py: {error}"))?;
    if !depth_output.status.success() {
        return Err(format!(
            "marigold-depth.py failed ({}): {}",
            depth_output.status,
            String::from_utf8_lossy(&depth_output.stderr)
        ));
    }

    let normals_output = Command::new(&normals_script)
        .arg(ref_image)
        .arg(&normals_out)
        .output()
        .map_err(|error| format!("Failed to run marigold-normals.py: {error}"))?;
    if !normals_output.status.success() {
        return Err(format!(
            "marigold-normals.py failed ({}): {}",
            normals_output.status,
            String::from_utf8_lossy(&normals_output.stderr)
        ));
    }

    Ok((depth_out, normals_out))
}

fn print_landmark_metrics(
    panel: &RgbImage,
    detections: &[Detection],
    crop_box: Option<(u32, u32, u32, u32)>,
    kind: &str,
) {
    if detections.is_empty() {
        return;
    }
    let (origin_x, origin_y, box_w, box_h) = match crop_box {
        Some((x0, y0, x1, y1)) => (
            x0 as f32,
            y0 as f32,
            x1.saturating_sub(x0).max(1) as f32,
            y1.saturating_sub(y0).max(1) as f32,
        ),
        None => (0.0, 0.0, panel.width().max(1) as f32, panel.height().max(1) as f32),
    };

    for det in detections {
        let local_x0 = det.x1 - origin_x;
        let local_y0 = det.y1 - origin_y;
        let local_x1 = det.x2 - origin_x;
        let local_y1 = det.y2 - origin_y;

        let nx0 = local_x0 / box_w;
        let ny0 = local_y0 / box_h;
        let nx1 = local_x1 / box_w;
        let ny1 = local_y1 / box_h;
        let nw = nx1 - nx0;
        let nh = ny1 - ny0;
        let ncx = nx0 + nw * 0.5;
        let ncy = ny0 + nh * 0.5;
        println!(
            "{kind} landmark '{}' (score={:.2}): center=({:.3},{:.3}) size=({:.3},{:.3}) box=({:.3},{:.3},{:.3},{:.3})",
            det.label, det.score, ncx, ncy, nw, nh, nx0, ny0, nx1, ny1
        );
    }
}

fn paste_rgb(canvas: &mut RgbImage, panel: &RgbImage, dst_x: u32, dst_y: u32) {
    let max_x = canvas.width().min(dst_x + panel.width());
    let max_y = canvas.height().min(dst_y + panel.height());
    for y in dst_y..max_y {
        for x in dst_x..max_x {
            canvas.put_pixel(x, y, *panel.get_pixel(x - dst_x, y - dst_y));
        }
    }
}

fn build_reference_comparison(
    cli: &Cli,
    ref_path: &Path,
    out_path: &Path,
    view: &str,
    fov: Option<&str>,
    poses: &[String],
    font: &FontArc,
) -> Result<(), String> {
    let tmp_dir = tempfile::tempdir()
        .map_err(|error| format!("Failed to create temporary directory: {error}"))?;
    let tmp = tmp_dir.path();
    let lit_path = tmp.join("lit.png");
    let clay_path = tmp.join("clay.png");
    let norm_path = tmp.join("normals.png");
    let depth_path = tmp.join("depth.png");

    let mut common = vec![
        "--view".to_string(),
        view.to_string(),
        "--size".to_string(),
        scaled_render_size(&cli.size, cli.render_crop.as_deref()),
        "-f".to_string(),
    ];
    if let Some(fov_val) = fov {
        common.extend(["--fov".to_string(), fov_val.to_string()]);
    }
    if let Some(ref zoom) = cli.zoom {
        common.extend(["--zoom".to_string(), zoom.clone()]);
    }
    if let Some(ref target) = cli.target {
        common.extend(["--target".to_string(), target.clone()]);
    }
    if let Some(ref part) = cli.part {
        common.extend(["--part".to_string(), part.clone()]);
    }
    if let Some(ref frame_part) = cli.frame_part {
        common.extend(["--frame-part".to_string(), frame_part.clone()]);
    }
    if let Some(ref hide_part) = cli.hide_part {
        common.extend(["--hide-part".to_string(), hide_part.clone()]);
    }
    for pose in poses {
        common.extend(["--pose".to_string(), pose.clone()]);
    }
    if cli.ortho {
        common.push("--ortho".to_string());
    }
    if let Some(ref light_preset) = cli.light_preset {
        common.extend(["--light-preset".to_string(), light_preset.clone()]);
    }
    if let Some(ref key_intensity) = cli.key_intensity {
        common.extend(["--key-intensity".to_string(), key_intensity.clone()]);
    }
    if let Some(ref ambient_intensity) = cli.ambient_intensity {
        common.extend(["--ambient-intensity".to_string(), ambient_intensity.clone()]);
    }
    if let Some(ref exposure) = cli.exposure {
        common.extend(["--exposure".to_string(), exposure.clone()]);
    }

    let mut lit_args = common.clone();
    lit_args.extend([
        "--mode".to_string(),
        "lit".to_string(),
        "--output".to_string(),
        lit_path.to_string_lossy().into_owned(),
        cli.model.to_string_lossy().into_owned(),
    ]);
    run_glbviewer(&lit_args)?;

    if !cli.ref_lit_only {
        for (mode, path) in [
            ("clay", &clay_path),
            ("view-normals", &norm_path),
            ("depth", &depth_path),
        ] {
            let mut mode_args = common.clone();
            mode_args.extend([
                "--mode".to_string(),
                mode.to_string(),
                "--output".to_string(),
                path.to_string_lossy().into_owned(),
                cli.model.to_string_lossy().into_owned(),
            ]);
            run_glbviewer(&mode_args)?;
        }
    }

    let mut ref_crop = cli.ref_crop.clone();
    let mut render_crop = cli.render_crop.clone();
    let mut ref_detections: Vec<Detection> = Vec::new();
    let mut render_detections: Vec<Detection> = Vec::new();

    if let Some(ref prompt) = cli.crop_prompt {
        if ref_crop.is_none() {
            let (found_ref, dets) = run_crop_rs(
                ref_path,
                prompt,
                &cli.crop_keep,
                cli.crop_pad,
                cli.crop_threshold,
                cli.crop_cpu,
                tmp,
            );
            if let Some(box_str) = found_ref {
                println!("Auto ref-crop ({} dets): {box_str}", dets.len());
                ref_crop = Some(box_str);
                ref_detections = dets;
            } else {
                eprintln!(
                    "WARNING: --crop-prompt found no reference detections on {}",
                    ref_path.display()
                );
            }
        }
        if render_crop.is_none() {
            let bbox_cache = render_bbox_cache_path(
                &cli.model,
                view,
                fov,
                poses,
                &cli.size,
                cli.ortho,
                prompt,
                &cli.crop_keep,
                cli.crop_pad,
                cli.crop_threshold,
            );
            if cli.skip_render_bbox {
                if let Ok(text) = fs::read_to_string(&bbox_cache)
                    && let Ok(cached) = serde_json::from_str::<RenderBboxCacheEntry>(&text)
                    && let Some(found_cached) = cached.render_crop
                {
                    println!("Cached render-crop (skipped recompute): {found_cached}");
                    render_crop = Some(found_cached);
                    render_detections = detections_from_tuples(cached.detections);
                }
                if render_crop.is_none() {
                    eprintln!(
                        "WARNING: --skip-render-bbox requested, but no cached render bbox exists for this view/prompt"
                    );
                }
            } else {
                let (found_render, dets) = run_crop_rs(
                    &lit_path,
                    prompt,
                    &cli.crop_keep,
                    cli.crop_pad,
                    cli.crop_threshold,
                    cli.crop_cpu,
                    tmp,
                );
                if let Some(box_str) = found_render {
                    println!("Auto render-crop ({} dets): {box_str}", dets.len());
                    render_crop = Some(box_str.clone());
                    render_detections = dets.clone();
                    if let Some(parent) = bbox_cache.parent() {
                        let _ = fs::create_dir_all(parent);
                    }
                    let entry = RenderBboxCacheEntry {
                        render_crop: Some(box_str),
                        detections: detections_to_tuples(&dets),
                    };
                    if let Ok(serialized) = serde_json::to_string(&entry) {
                        let _ = fs::write(bbox_cache, serialized);
                    }
                } else {
                    eprintln!(
                        "WARNING: --crop-prompt found no render detections on {}",
                        lit_path.display()
                    );
                }
            }
        }
    }

    let mut ref_image = composite_on_neutral(&open_image_with_exif(ref_path)?, [255, 255, 255]);
    let ref_crop_px = match ref_crop.as_deref() {
        Some(spec) => {
            let box_px = parse_box(spec, ref_image.width(), ref_image.height())?;
            ref_image = crop_rgb(&ref_image, box_px);
            Some(box_px)
        }
        None if cli.fit_bbox => {
            let box_px = foreground_bbox(&ref_image, 0.02);
            if let Some(b) = box_px {
                ref_image = crop_rgb(&ref_image, b);
            }
            box_px
        }
        None => None,
    };

    let mut auto_render_crop_px: Option<(u32, u32, u32, u32)> = None;
    if render_crop.is_none() && cli.fit_bbox {
        let raw_lit = image::open(&lit_path)
            .map_err(|error| format!("Failed to open {}: {error}", lit_path.display()))?;
        let rgb_lit = composite_on_neutral(&raw_lit, [255, 255, 255]);
        if let Some(b) = foreground_bbox(&rgb_lit, 0.02) {
            auto_render_crop_px = Some(b);
            render_crop = Some(format!("{},{},{},{}", b.0, b.1, b.2, b.3));
        }
    }
    let _ = auto_render_crop_px;

    let mut ref_depth = cli.ref_depth.clone();
    let mut ref_normals = cli.ref_normals.clone();
    if cli.vision_map && (ref_normals.is_none() || ref_depth.is_none()) {
        let cropped_ref_path = tmp.join("ref_cropped.png");
        ref_image
            .save(&cropped_ref_path)
            .map_err(|error| format!("Failed to save cropped ref: {error}"))?;
        let (gen_depth, gen_normals) =
            run_vision_map(&cropped_ref_path, tmp, cli.vision_detect.as_deref())?;
        if ref_depth.is_none() {
            ref_depth = Some(gen_depth);
        }
        if ref_normals.is_none() {
            ref_normals = Some(gen_normals);
        }
    }

    let load_render = |path: &Path| -> Result<(RgbImage, Option<(u32, u32, u32, u32)>), String> {
        let raw = image::open(path)
            .map_err(|error| format!("Failed to open {}: {error}", path.display()))?;
        let mut rgb = composite_on_neutral(&raw, [255, 255, 255]);
        let crop_px = match render_crop.as_deref() {
            Some(spec) => {
                let box_px = parse_box(spec, rgb.width(), rgb.height())?;
                rgb = crop_rgb(&rgb, box_px);
                Some(box_px)
            }
            None => None,
        };
        Ok((rgb, crop_px))
    };

    let (lit_image, render_crop_px) = load_render(&lit_path)?;
    print_landmark_metrics(&ref_image, &ref_detections, ref_crop_px, "ref");
    print_landmark_metrics(&lit_image, &render_detections, render_crop_px, "render");

    let rows: Vec<Vec<(String, RgbImage)>> = if cli.ref_lit_only {
        vec![vec![
            ("reference".to_string(), ref_image.clone()),
            ("lit".to_string(), lit_image.clone()),
        ]]
    } else {
        let (clay_image, _) = load_render(&clay_path)?;
        let (norm_image, _) = load_render(&norm_path)?;
        let depth_image = normalize_depth_png(&depth_path, render_crop.as_deref())?;
        let edge_ref = sobel_edges(&ref_image, cli.ref_edge_blur);
        let edge_clay = sobel_edges(&clay_image, 0.0);
        let overlay_image = edge_overlay(&ref_image, &clay_image, cli.ref_edge_blur);
        let palette_image =
            palette_comparison_panel(&ref_image, &lit_image, lit_image.width(), lit_image.height(), font);

        let mut all_rows = vec![vec![
            ("reference".to_string(), ref_image.clone()),
            ("lit".to_string(), lit_image.clone()),
            ("clay".to_string(), clay_image),
        ]];

        if ref_depth.is_some() || ref_normals.is_some() {
            if let Some(ref rd_path) = ref_depth {
                let mut rd_image = load_image_any(rd_path)?;
                if let Some(ref spec) = ref_crop
                    && !cli.vision_map
                {
                    let box_px = parse_box(spec, rd_image.width(), rd_image.height())?;
                    rd_image = crop_rgb(&rd_image, box_px);
                }
                all_rows.push(vec![
                    ("ref depth".to_string(), rd_image),
                    ("depth".to_string(), depth_image),
                ]);
            } else {
                all_rows.push(vec![("depth".to_string(), depth_image)]);
            }
            if let Some(ref rn_path) = ref_normals {
                let mut rn_image = load_image_any(rn_path)?;
                if let Some(ref spec) = ref_crop
                    && !cli.vision_map
                {
                    let box_px = parse_box(spec, rn_image.width(), rn_image.height())?;
                    rn_image = crop_rgb(&rn_image, box_px);
                }
                all_rows.push(vec![
                    ("ref normals".to_string(), rn_image),
                    ("normals".to_string(), norm_image),
                ]);
            } else {
                all_rows.push(vec![("normals".to_string(), norm_image)]);
            }
            all_rows.push(vec![
                ("ref edges".to_string(), edge_ref),
                ("clay edges".to_string(), edge_clay),
                ("overlay (ref=cyan, clay=red)".to_string(), overlay_image),
            ]);
            all_rows.push(vec![(String::new(), palette_image)]);
        } else {
            all_rows.push(vec![
                ("depth".to_string(), depth_image),
                ("normals".to_string(), norm_image),
                (String::new(), palette_image),
            ]);
            all_rows.push(vec![
                ("ref edges".to_string(), edge_ref),
                ("clay edges".to_string(), edge_clay),
                ("overlay (ref=cyan, clay=red)".to_string(), overlay_image),
            ]);
        }
        all_rows
    };

    let target_h = if cli.ref_lit_only {
        ref_image.height().min(lit_image.height())
    } else {
        lit_image.height()
    }
    .max(1);
    let pad = 8_u32;
    let mut rendered_rows: Vec<Vec<RgbImage>> = Vec::with_capacity(rows.len());
    for row in rows {
        let mut rendered_row = Vec::with_capacity(row.len());
        for (label, panel) in row {
            let resized = if panel.height() == target_h {
                panel
            } else {
                let scaled_w =
                    ((panel.width() as f64 * (target_h as f64 / panel.height() as f64)).round()
                        as u32)
                        .max(1);
                imageops::resize(&panel, scaled_w, target_h, FilterType::Lanczos3)
            };
            rendered_row.push(if label.is_empty() {
                resized
            } else {
                add_label(&resized, &label, font)
            });
        }
        rendered_rows.push(rendered_row);
    }

    let total_w = rendered_rows
        .iter()
        .map(|row| row.iter().map(RgbImage::width).sum::<u32>() + pad * (row.len() as u32 + 1))
        .max()
        .unwrap_or(pad * 2);
    let total_h = rendered_rows.len() as u32 * target_h + pad * (rendered_rows.len() as u32 + 1);
    let mut canvas = RgbImage::from_pixel(total_w, total_h, Rgb([210, 210, 210]));
    let mut y = pad;
    for row in &rendered_rows {
        let mut x = pad;
        for panel in row {
            paste_rgb(&mut canvas, panel, x, y);
            x += panel.width() + pad;
        }
        y += target_h + pad;
    }

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|error| format!("Failed to create output dir {}: {error}", parent.display()))?;
    }
    canvas
        .save(out_path)
        .map_err(|error| format!("Failed to save {}: {error}", out_path.display()))?;
    Ok(())
}

fn compare_previous_image(prev_path: &Path, curr_path: &Path) -> Result<(), String> {
    if !prev_path.is_file() {
        eprintln!("WARNING: --prev file not found: {}", prev_path.display());
        return Ok(());
    }
    let mut prev_img = composite_on_neutral(
        &image::open(prev_path)
            .map_err(|error| format!("Failed to open {}: {error}", prev_path.display()))?,
        [255, 255, 255],
    );
    let curr_img = composite_on_neutral(
        &image::open(curr_path)
            .map_err(|error| format!("Failed to open {}: {error}", curr_path.display()))?,
        [255, 255, 255],
    );
    if prev_img.dimensions() != curr_img.dimensions() {
        prev_img = imageops::resize(
            &prev_img,
            curr_img.width(),
            curr_img.height(),
            FilterType::Lanczos3,
        );
    }
    let (width, height) = curr_img.dimensions();
    let total_pixels = (width as usize) * (height as usize);
    let mut total_diff = 0.0_f64;
    let mut changed_pixels = 0_usize;
    let mut diff_vis = RgbImage::new(width, height);

    for y in 0..height {
        for x in 0..width {
            let pa = prev_img.get_pixel(x, y);
            let ca = curr_img.get_pixel(x, y);
            let dr = (ca[0] as f32 - pa[0] as f32).abs();
            let dg = (ca[1] as f32 - pa[1] as f32).abs();
            let db = (ca[2] as f32 - pa[2] as f32).abs();
            total_diff += (dr + dg + db) as f64;
            if dr.max(dg).max(db) > 4.0 {
                changed_pixels += 1;
            }
            diff_vis.put_pixel(
                x,
                y,
                Rgb([
                    (dr * 4.0).clamp(0.0, 255.0) as u8,
                    (dg * 4.0).clamp(0.0, 255.0) as u8,
                    (db * 4.0).clamp(0.0, 255.0) as u8,
                ]),
            );
        }
    }
    let mean_diff = total_diff / (total_pixels.max(1) as f64 * 3.0);
    let changed_pct = changed_pixels as f64 * 100.0 / total_pixels.max(1) as f64;
    println!(
        "Diff vs {}: mean_abs={mean_diff:.2}/255, changed={changed_pct:.2}%",
        prev_path.display()
    );
    if changed_pct < 1.0 {
        eprintln!(
            "WARNING: only {changed_pct:.2}% of pixels changed vs {} — verify the edit actually took effect!",
            prev_path.display()
        );
    }

    let stem = curr_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let ext = curr_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("png");
    let diff_out = curr_path.with_file_name(format!("{stem}_diff.{ext}"));
    diff_vis
        .save(&diff_out)
        .map_err(|error| format!("Failed to save diff image {}: {error}", diff_out.display()))?;
    println!("Wrote diff: {}", diff_out.display());
    Ok(())
}

fn parse_view_refs(entries: &[String]) -> Result<Vec<(String, PathBuf)>, String> {
    let mut parsed = Vec::with_capacity(entries.len());
    for entry in entries {
        let Some((view, path)) = entry.split_once('=') else {
            return Err(format!(
                "Invalid --view-ref '{entry}': expected VIEW=PATH"
            ));
        };
        let view = view.trim();
        let path = path.trim();
        if view.is_empty() || path.is_empty() {
            return Err(format!(
                "Invalid --view-ref '{entry}': both VIEW and PATH must be non-empty"
            ));
        }
        parsed.push((view.to_string(), PathBuf::from(path)));
    }
    Ok(parsed)
}

fn ref_map_cache_path(ref_path: &Path, kind: &str) -> PathBuf {
    let resolved = fs::canonicalize(ref_path).unwrap_or_else(|_| ref_path.to_path_buf());
    let mut hasher = Sha256::new();
    hasher.update(resolved.to_string_lossy().as_bytes());
    if let Ok(meta) = fs::metadata(&resolved) {
        hasher.update(meta.len().to_le_bytes());
        if let Ok(modified) = meta.modified()
            && let Ok(duration) = modified.duration_since(std::time::UNIX_EPOCH)
        {
            hasher.update(duration.as_nanos().to_le_bytes());
        }
    }
    let digest = hex::encode(hasher.finalize());
    cache_base_dir().join(format!("ref-{kind}-{}.png", &digest[..24]))
}

fn ensure_ref_map(ref_path: &Path, kind: &str, script_name: &str) -> Result<PathBuf, String> {
    let cache_path = ref_map_cache_path(ref_path, kind);
    if cache_path.is_file() {
        return Ok(cache_path);
    }
    if let Some(parent) = cache_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("Failed to create cache dir {}: {error}", parent.display()))?;
    }
    let script_path = repo_root().join("scripts").join(script_name);
    let output = Command::new(&script_path)
        .arg(ref_path)
        .arg(&cache_path)
        .output()
        .map_err(|error| format!("Failed to run {script_name}: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "{script_name} failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(cache_path)
}

fn ensure_ref_normals(ref_path: &Path) -> Result<PathBuf, String> {
    ensure_ref_map(ref_path, "normals", "marigold-normals.py")
}

fn ensure_ref_depth(ref_path: &Path) -> Result<PathBuf, String> {
    ensure_ref_map(ref_path, "depth", "marigold-depth.py")
}

fn load_and_crop_ref_map(
    path: &Path,
    ref_bbox: Option<(u32, u32, u32, u32)>,
    ref_dims: Option<(u32, u32)>,
) -> Result<RgbImage, String> {
    let mut img = load_image_any(path)?;
    if let (Some(bbox), Some(orig_dims)) = (ref_bbox, ref_dims) {
        if img.dimensions() == orig_dims {
            img = crop_rgb(&img, bbox);
        } else {
            // Scale bbox proportionally if precomputed map has a different resolution.
            let sx = img.width() as f64 / orig_dims.0.max(1) as f64;
            let sy = img.height() as f64 / orig_dims.1.max(1) as f64;
            let scaled = (
                (bbox.0 as f64 * sx).round() as u32,
                (bbox.1 as f64 * sy).round() as u32,
                ((bbox.2 as f64 * sx).round() as u32).clamp(1, img.width()),
                ((bbox.3 as f64 * sy).round() as u32).clamp(1, img.height()),
            );
            if scaled.2 > scaled.0 && scaled.3 > scaled.1 {
                img = crop_rgb(&img, scaled);
            }
        }
    }
    Ok(img)
}

fn parse_view_crops(entries: &[String]) -> Result<Vec<(String, String)>, String> {
    let mut parsed = Vec::with_capacity(entries.len());
    for entry in entries {
        let Some((view, crop)) = entry.split_once('=') else {
            return Err(format!(
                "Invalid --view-ref-crop '{entry}': expected VIEW=x0,y0,x1,y1"
            ));
        };
        let view = view.trim();
        let crop = crop.trim();
        if view.is_empty() || crop.is_empty() {
            return Err(format!(
                "Invalid --view-ref-crop '{entry}': both VIEW and crop box must be non-empty"
            ));
        }
        parsed.push((view.to_string(), crop.to_string()));
    }
    Ok(parsed)
}

fn build_contact_sheet_with_refs(
    cli: &Cli,
    views: &[&str],
    columns: &[String],
    view_refs: &[(String, PathBuf)],
    view_ref_normals: &[(String, PathBuf)],
    view_ref_depths: &[(String, PathBuf)],
    view_ref_crops: &[(String, String)],
    fov: Option<&str>,
    poses: &[String],
    font: &FontArc,
) -> Result<(), String> {
    let tmp_dir = tempfile::tempdir()
        .map_err(|error| format!("Failed to create temporary directory: {error}"))?;
    let tmp = tmp_dir.path();

    let mut common = vec!["--size".to_string(), cli.size.clone(), "-f".to_string()];
    if let Some(fov_val) = fov {
        common.extend(["--fov".to_string(), fov_val.to_string()]);
    }
    if let Some(ref zoom) = cli.zoom {
        common.extend(["--zoom".to_string(), zoom.clone()]);
    }
    if let Some(ref target) = cli.target {
        common.extend(["--target".to_string(), target.clone()]);
    }
    if let Some(ref part) = cli.part {
        common.extend(["--part".to_string(), part.clone()]);
    }
    if let Some(ref frame_part) = cli.frame_part {
        common.extend(["--frame-part".to_string(), frame_part.clone()]);
    }
    if let Some(ref hide_part) = cli.hide_part {
        common.extend(["--hide-part".to_string(), hide_part.clone()]);
    }
    for pose in poses {
        common.extend(["--pose".to_string(), pose.clone()]);
    }
    if cli.ortho {
        common.push("--ortho".to_string());
    }
    if let Some(ref light_preset) = cli.light_preset {
        common.extend(["--light-preset".to_string(), light_preset.clone()]);
    }
    if let Some(ref key_intensity) = cli.key_intensity {
        common.extend(["--key-intensity".to_string(), key_intensity.clone()]);
    }
    if let Some(ref ambient_intensity) = cli.ambient_intensity {
        common.extend(["--ambient-intensity".to_string(), ambient_intensity.clone()]);
    }
    if let Some(ref exposure) = cli.exposure {
        common.extend(["--exposure".to_string(), exposure.clone()]);
    }
    if cli.wireframe {
        common.push("--wireframe".to_string());
    }

    // Collect unique glbviewer render modes requested in columns (preserving order).
    let mut render_modes: Vec<&str> = Vec::new();
    for column in columns {
        if column != "ref"
            && column != "ref-normals"
            && column != "ref-depth"
            && !render_modes.contains(&column.as_str())
        {
            render_modes.push(column.as_str());
        }
    }

    // Render all views for all modes in a single persistent glbviewer --worker session.
    let mut rendered_paths: Vec<Vec<PathBuf>> =
        vec![Vec::with_capacity(render_modes.len()); views.len()];
    let mut batches: Vec<Vec<String>> = Vec::with_capacity(render_modes.len());
    for (mode_index, mode) in render_modes.iter().enumerate() {
        let mut args = common.clone();
        args.extend(["--mode".to_string(), (*mode).to_string()]);
        for (view_index, view) in views.iter().enumerate() {
            let tile_path = tmp.join(format!("view_{view_index}_mode_{mode_index}.png"));
            args.extend([
                "--view".to_string(),
                (*view).to_string(),
                "--output".to_string(),
                tile_path.to_string_lossy().into_owned(),
            ]);
            rendered_paths[view_index].push(tile_path);
        }
        args.push(cli.model.to_string_lossy().into_owned());
        batches.push(args);
    }
    run_glbviewer_batches(&batches)?;

    // Load tiles and compute consistent target row height and per-column widths.
    let mut rows: Vec<Vec<(String, Option<RgbImage>)>> = Vec::with_capacity(views.len());
    let mut target_h = 0_u32;

    for (view_index, view) in views.iter().enumerate() {
        let ref_match = view_refs.iter().find(|(name, _)| name == view);
        let ref_normals_match = view_ref_normals.iter().find(|(name, _)| name == view);
        let ref_depth_match = view_ref_depths.iter().find(|(name, _)| name == view);
        let ref_crop_match = view_ref_crops.iter().find(|(name, _)| name == view);

        // Compute optional crop bbox from --view-ref-crop or --fit-bbox so ref and ref-normals stay aligned.
        let mut ref_bbox: Option<(u32, u32, u32, u32)> = None;
        let mut ref_dims: Option<(u32, u32)> = None;
        let ref_image_cached: Option<RgbImage> = match ref_match {
            Some((_, path)) => {
                let mut img =
                    composite_on_neutral(&open_image_with_exif(path)?, [255, 255, 255]);
                let dims = img.dimensions();
                ref_dims = Some(dims);
                if let Some((_, crop_spec)) = ref_crop_match {
                    let bbox = parse_box(crop_spec, dims.0, dims.1)?;
                    ref_bbox = Some(bbox);
                    img = crop_rgb(&img, bbox);
                    // Optionally tighten further within the cropped box when --fit-bbox is also set.
                    if cli.fit_bbox
                        && let Some(inner) = foreground_bbox(&img, 0.02)
                    {
                        let combined = (
                            bbox.0 + inner.0,
                            bbox.1 + inner.1,
                            bbox.0 + inner.2,
                            bbox.1 + inner.3,
                        );
                        ref_bbox = Some(combined);
                        img = crop_rgb(&img, inner);
                    }
                } else if cli.fit_bbox
                    && let Some(bbox) = foreground_bbox(&img, 0.02)
                {
                    ref_bbox = Some(bbox);
                    img = crop_rgb(&img, bbox);
                }
                Some(img)
            }
            None => None,
        };

        let needs_ref_normals = columns.iter().any(|c| c == "ref-normals");
        let ref_normals_cached: Option<RgbImage> = if needs_ref_normals {
            let rn_path = if let Some((_, path)) = ref_normals_match {
                Some(path.clone())
            } else if let Some((_, ref_path)) = ref_match {
                Some(ensure_ref_normals(ref_path)?)
            } else {
                None
            };
            match rn_path {
                Some(path) => Some(load_and_crop_ref_map(&path, ref_bbox, ref_dims)?),
                None => None,
            }
        } else {
            None
        };

        let needs_ref_depth = columns.iter().any(|c| c == "ref-depth");
        let ref_depth_cached: Option<RgbImage> = if needs_ref_depth {
            let rd_path = if let Some((_, path)) = ref_depth_match {
                Some(path.clone())
            } else if let Some((_, ref_path)) = ref_match {
                Some(ensure_ref_depth(ref_path)?)
            } else {
                None
            };
            match rd_path {
                Some(path) => Some(load_and_crop_ref_map(&path, ref_bbox, ref_dims)?),
                None => None,
            }
        } else {
            None
        };

        let mut row = Vec::with_capacity(columns.len());
        for column in columns {
            if column == "ref" {
                row.push((format!("ref ({view})"), ref_image_cached.clone()));
            } else if column == "ref-normals" {
                row.push((format!("ref normals ({view})"), ref_normals_cached.clone()));
            } else if column == "ref-depth" {
                row.push((format!("ref depth ({view})"), ref_depth_cached.clone()));
            } else if let Some(mode_index) = render_modes.iter().position(|&m| m == column.as_str())
            {
                let path = &rendered_paths[view_index][mode_index];
                let raw = image::open(path)
                    .map_err(|error| format!("Failed to open {}: {error}", path.display()))?;
                let mut img = composite_on_neutral(&raw, [255, 255, 255]);
                if cli.fit_bbox
                    && let Some(bbox) = foreground_bbox(&img, 0.02)
                {
                    img = crop_rgb(&img, bbox);
                }
                target_h = target_h.max(img.height());
                row.push((column.clone(), Some(img)));
            }
        }
        rows.push(row);
    }

    if target_h == 0 {
        for row in &rows {
            for (_, maybe_img) in row {
                if let Some(img) = maybe_img {
                    target_h = target_h.max(img.height());
                }
            }
        }
    }
    let target_h = target_h.max(1);
    let col_count = columns.len();
    let mut col_widths = vec![1_u32; col_count];
    let mut scaled_rows: Vec<Vec<(String, Option<RgbImage>)>> = Vec::with_capacity(rows.len());

    for row in rows {
        let mut scaled_row = Vec::with_capacity(row.len());
        for (col_index, (label, maybe_img)) in row.into_iter().enumerate() {
            let scaled = maybe_img.map(|img| {
                if img.height() == target_h {
                    img
                } else {
                    let scaled_w =
                        ((img.width() as f64 * (target_h as f64 / img.height() as f64)).round()
                            as u32)
                            .max(1);
                    imageops::resize(&img, scaled_w, target_h, FilterType::Lanczos3)
                }
            });
            if let Some(ref img) = scaled {
                col_widths[col_index] = col_widths[col_index].max(img.width());
            }
            scaled_row.push((label, scaled));
        }
        scaled_rows.push(scaled_row);
    }

    let pad = 8_u32;
    let total_w = col_widths.iter().sum::<u32>() + pad * (col_count as u32 + 1);
    let total_h = scaled_rows.len() as u32 * target_h + pad * (scaled_rows.len() as u32 + 1);
    let mut canvas = RgbImage::from_pixel(total_w, total_h, Rgb([210, 210, 210]));

    let mut y = pad;
    for row in scaled_rows {
        let mut x = pad;
        for (col_index, (label, maybe_img)) in row.into_iter().enumerate() {
            let cell_w = col_widths[col_index];
            let mut cell = RgbImage::from_pixel(cell_w, target_h, Rgb([255, 255, 255]));
            if let Some(img) = maybe_img {
                let offset_x = (cell_w.saturating_sub(img.width())) / 2;
                paste_rgb(&mut cell, &img, offset_x, 0);
            }
            let labeled = add_label(&cell, &label, font);
            paste_rgb(&mut canvas, &labeled, x, y);
            x += cell_w + pad;
        }
        y += target_h + pad;
    }

    if let Some(parent) = cli.output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|error| format!("Failed to create output dir {}: {error}", parent.display()))?;
    }
    canvas
        .save(&cli.output)
        .map_err(|error| format!("Failed to save {}: {error}", cli.output.display()))?;
    Ok(())
}

fn comparison_output_path(output: &Path, no_sheet: bool) -> PathBuf {
    if no_sheet {
        return output.to_path_buf();
    }
    let stem = output
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    match output.extension().and_then(|s| s.to_str()) {
        Some(ext) => output.with_file_name(format!("{stem}_compare.{ext}")),
        None => output.with_file_name(format!("{stem}_compare")),
    }
}

fn run() -> Result<i32, String> {
    let cli = Cli::parse();
    let font = load_system_font()?;

    let (pf_view, pf_fov, pf_poses) = match cli.pose_file {
        Some(ref path) => load_pose_file(path)?,
        None => (None, None, Vec::new()),
    };
    let fov = cli.fov.as_deref().or(pf_fov.as_deref());
    let ref_view = cli.ref_view.as_deref().or(pf_view.as_deref()).unwrap_or("25,10");
    let mut poses = pf_poses;
    poses.extend(cli.pose.iter().cloned());

    if !cli.no_sheet {
        let views: Vec<&str> = cli
            .views
            .split(';')
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .collect();
        let modes: Vec<&str> = cli
            .modes
            .split(',')
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .collect();

        if cli.columns.is_some()
            || !cli.view_ref.is_empty()
            || !cli.view_ref_normals.is_empty()
            || !cli.view_ref_depth.is_empty()
            || !cli.view_ref_crop.is_empty()
        {
            let view_refs = parse_view_refs(&cli.view_ref)?;
            let view_ref_normals = parse_view_refs(&cli.view_ref_normals)?;
            let view_ref_depths = parse_view_refs(&cli.view_ref_depth)?;
            let view_ref_crops = parse_view_crops(&cli.view_ref_crop)?;
            let columns: Vec<String> = match cli.columns {
                Some(ref spec) => spec
                    .split(',')
                    .map(str::trim)
                    .filter(|c| !c.is_empty())
                    .map(String::from)
                    .collect(),
                None => {
                    let mut cols = Vec::with_capacity(1 + modes.len());
                    cols.push("ref".to_string());
                    cols.extend(modes.iter().map(|m| (*m).to_string()));
                    cols
                }
            };
            if columns.is_empty() {
                return Err("--columns must specify at least one column".to_string());
            }
            build_contact_sheet_with_refs(
                &cli,
                &views,
                &columns,
                &view_refs,
                &view_ref_normals,
                &view_ref_depths,
                &view_ref_crops,
                fov,
                &poses,
                &font,
            )?;
            println!("Wrote sheet: {}", cli.output.display());
        } else {
            let mut args = vec![
                "--sheet".to_string(),
                "--size".to_string(),
                cli.size.clone(),
                "-f".to_string(),
                "--output".to_string(),
                cli.output.to_string_lossy().into_owned(),
            ];
            for mode in modes {
                args.extend(["--mode".to_string(), mode.to_string()]);
            }
            for view in views {
                args.extend(["--view".to_string(), view.to_string()]);
            }
            if let Some(fov_val) = fov {
                args.extend(["--fov".to_string(), fov_val.to_string()]);
            }
            if let Some(ref zoom) = cli.zoom {
                args.extend(["--zoom".to_string(), zoom.clone()]);
            }
            if let Some(ref target) = cli.target {
                args.extend(["--target".to_string(), target.clone()]);
            }
            if let Some(ref part) = cli.part {
                args.extend(["--part".to_string(), part.clone()]);
            }
            if let Some(ref frame_part) = cli.frame_part {
                args.extend(["--frame-part".to_string(), frame_part.clone()]);
            }
            if let Some(ref hide_part) = cli.hide_part {
                args.extend(["--hide-part".to_string(), hide_part.clone()]);
            }
            for pose in &poses {
                args.extend(["--pose".to_string(), pose.clone()]);
            }
            if cli.ortho {
                args.push("--ortho".to_string());
            }
            if let Some(ref light_preset) = cli.light_preset {
                args.extend(["--light-preset".to_string(), light_preset.clone()]);
            }
            if let Some(ref key_intensity) = cli.key_intensity {
                args.extend(["--key-intensity".to_string(), key_intensity.clone()]);
            }
            if let Some(ref ambient_intensity) = cli.ambient_intensity {
                args.extend(["--ambient-intensity".to_string(), ambient_intensity.clone()]);
            }
            if let Some(ref exposure) = cli.exposure {
                args.extend(["--exposure".to_string(), exposure.clone()]);
            }
            if cli.wireframe {
                args.push("--wireframe".to_string());
            }
            args.push(cli.model.to_string_lossy().into_owned());

            run_glbviewer(&args)?;
            println!("Wrote sheet: {}", cli.output.display());
        }
    }

    if let Some(ref ref_path) = cli.reference {
        let cmp_out = comparison_output_path(&cli.output, cli.no_sheet);
        build_reference_comparison(&cli, ref_path, &cmp_out, ref_view, fov, &poses, &font)?;
        println!("Wrote comparison: {}", cmp_out.display());
    } else if cli.no_sheet {
        eprintln!("Error: --no-sheet requires --ref");
        return Ok(2);
    }

    if let Some(ref prev_path) = cli.prev {
        compare_previous_image(prev_path, &cli.output)?;
    }

    Ok(0)
}

fn main() {
    match run() {
        Ok(code) => std::process::exit(code),
        Err(error) => {
            eprintln!("Error: {error}");
            std::process::exit(1);
        }
    }
}

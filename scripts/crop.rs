#!/usr/bin/env -S cargo -Zscript
---
package= { edition= "2024"}
[dependencies]
clap = { version = "4", features = ["derive"] }
half = "2"
image = "0.25"
ndarray = "0.17"
ort = { version = "2.0.0-rc.15", features = ["download-binaries", "cuda", "half"] }
tokenizers = "0.21"
---

use clap::Parser;
use half::f16;
use image::{imageops::FilterType, GenericImageView};
use ndarray::{Array2, Array3, Array4};
use ort::{
    ep::{
        cuda::ConvAlgorithmSearch,
        ArenaExtendStrategy, CUDA,
    },
    session::{builder::GraphOptimizationLevel, Session},
    value::TensorRef,
};
use std::{fs, path::PathBuf};
use tokenizers::{Encoding, Tokenizer};

#[derive(Parser)]
#[command(about = "Zero-shot object cropping with MM-Grounding-DINO (FP16 ONNX)")]
struct Cli {
    /// Text prompt (separate multiple classes with '.', e.g. "lion face. mane.")
    prompt: String,
    /// Input image path
    image: PathBuf,
    /// Optional output directory (or file path with --union) for cropped PNGs (prints CSV rows if omitted)
    out_dir: Option<PathBuf>,
    /// Path to FP16 ONNX model
    #[arg(long, default_value = "/var/cache/huggingface/gdino.onnx")]
    model: PathBuf,
    /// Path to tokenizer.json
    #[arg(long, default_value = "/var/cache/huggingface/gdino.json")]
    tokenizer: PathBuf,
    /// Inference size <WxH> (rounded up to multiples of 384 in 384..=1536) or "auto" to preserve aspect ratio
    #[arg(long, default_value = "auto")]
    size: String,
    /// Longest side target when --size auto is used (padded to multiple of 384 in 384..=1536)
    #[arg(long, default_value_t = 800)]
    max_side: u32,
    /// Confidence threshold
    #[arg(long, default_value_t = 0.35)]
    threshold: f32,
    /// Relative box padding fraction (e.g. 0.05 = 5% on each side)
    #[arg(long, default_value_t = 0.0)]
    pad: f32,
    /// NMS IoU threshold
    #[arg(long, default_value_t = 0.5)]
    nms: f32,
    /// Merge all kept detections into a single bounding box before padding/cropping
    #[arg(long)]
    union: bool,
    /// Only keep detections matching these labels (repeatable, e.g. --keep snout --keep eyes)
    #[arg(long)]
    keep: Vec<String>,
    /// Run inference on CPU instead of CUDA (useful when GPU VRAM is constrained)
    #[arg(long)]
    cpu: bool,
}

#[derive(Clone)]
struct Detection {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    score: f32,
    label: String,
}

fn ceil384(v: u32) -> u32 {
    v.div_ceil(384).clamp(1, 4) * 384
}

fn parse_size(
    spec: &str,
    orig_w: u32,
    orig_h: u32,
    max_side: u32,
) -> Result<(u32, u32, u32, u32), String> {
    let (target_w, target_h) = if spec.eq_ignore_ascii_case("auto") {
        let scale = max_side.clamp(1, 1536) as f32 / orig_w.max(orig_h).max(1) as f32;
        (
            ((orig_w as f32 * scale).round() as u32).clamp(1, 1536),
            ((orig_h as f32 * scale).round() as u32).clamp(1, 1536),
        )
    } else {
        let (w, h) = spec
            .split_once(['x', 'X'])
            .ok_or_else(|| format!("Invalid --size '{spec}', expected WxH or auto"))?;
        let w: u32 = w.parse().map_err(|_| format!("Invalid width in '{spec}'"))?;
        let h: u32 = h.parse().map_err(|_| format!("Invalid height in '{spec}'"))?;
        (w.clamp(1, 1536), h.clamp(1, 1536))
    };
    let canvas_w = ceil384(target_w);
    let canvas_h = ceil384(target_h);
    let scale = (canvas_w as f32 / orig_w.max(1) as f32)
        .min(canvas_h as f32 / orig_h.max(1) as f32);
    let resized_w = ((orig_w as f32 * scale).round() as u32).clamp(1, canvas_w);
    let resized_h = ((orig_h as f32 * scale).round() as u32).clamp(1, canvas_h);
    Ok((resized_w, resized_h, canvas_w, canvas_h))
}

fn normalize_prompt(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.ends_with('.') {
        trimmed.to_string()
    } else {
        format!("{trimmed}.")
    }
}

fn build_token_labels(prompt: &str, ids: &[i64], encoding: &Encoding) -> Vec<String> {
    let mut spans: Vec<(usize, usize, String)> = Vec::new();
    let mut start = 0;
    for part in prompt.split('.') {
        let end = start + part.len();
        let label = part.trim();
        if !label.is_empty() {
            spans.push((start, end, label.to_string()));
        }
        start = end + 1;
    }

    let offsets = encoding.get_offsets();
    let offset_shift = usize::from(encoding.get_ids().first() != Some(&101));

    ids.iter()
        .enumerate()
        .map(|(i, &id)| {
            if id == 101 || id == 102 || id == 1012 {
                return String::new();
            }
            if let Some(&(cs, ce)) = i.checked_sub(offset_shift).and_then(|k| offsets.get(k)) {
                for &(ps, pe, ref label) in &spans {
                    if cs >= ps && ce <= pe {
                        return label.clone();
                    }
                }
            }
            spans
                .first()
                .map(|(_, _, l)| l.clone())
                .unwrap_or_else(|| "object".to_string())
        })
        .collect()
}

fn sanitize_label(label: &str) -> String {
    let s: String = label
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' })
        .collect();
    s.trim_matches('_').to_string()
}

fn iou(a: &Detection, b: &Detection) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) * (b.y2 - b.y1).max(0.0);
    let union = area_a + area_b - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

fn nms(mut dets: Vec<Detection>, iou_thresh: f32) -> Vec<Detection> {
    dets.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Detection> = Vec::new();
    for d in dets {
        if kept.iter().all(|k| k.label != d.label || iou(k, &d) < iou_thresh) {
            kept.push(d);
        }
    }
    kept
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    let env = if cli.cpu {
        ort::init().build()?
    } else {
        let cuda = CUDA::default()
            .with_arena_extend_strategy(ArenaExtendStrategy::SameAsRequested)
            .with_conv_algorithm_search(ConvAlgorithmSearch::Default)
            .build();
        ort::init().with_execution_providers([cuda]).build()?
    };
    let mut session = Session::builder(&env)?
        .with_optimization_level(GraphOptimizationLevel::Level1)
        .map_err(|e| format!("{e}"))?
        .with_memory_pattern(false)
        .map_err(|e| format!("{e}"))?
        .commit_from_file(&cli.model)?;

    let tokenizer = Tokenizer::from_file(&cli.tokenizer)
        .map_err(|e| e as Box<dyn std::error::Error>)?;
    let prompt = normalize_prompt(&cli.prompt);
    let encoding = tokenizer
        .encode(prompt.as_str(), true)
        .map_err(|e| e as Box<dyn std::error::Error>)?;

    let mut ids: Vec<i64> = encoding.get_ids().iter().map(|&v| v as i64).collect();
    if ids.first() != Some(&101) {
        ids.insert(0, 101);
    }
    if ids.last() != Some(&102) {
        ids.push(102);
    }
    let token_labels = build_token_labels(&prompt, &ids, &encoding);
    let seq_len = ids.len();

    let input_ids = Array2::from_shape_vec((1, seq_len), ids)?;
    let token_type_ids = Array2::<i64>::zeros((1, seq_len));
    let attention_mask = Array2::<i64>::ones((1, seq_len));

    let img = image::open(&cli.image)?;
    let (orig_w, orig_h) = img.dimensions();
    let (resized_w, resized_h, canvas_w, canvas_h) =
        parse_size(&cli.size, orig_w, orig_h, cli.max_side)?;

    let resized = img
        .resize_exact(resized_w, resized_h, FilterType::Triangle)
        .to_rgb8();
    let mut pixel_values =
        Array4::<f16>::from_elem((1, 3, canvas_h as usize, canvas_w as usize), f16::ZERO);
    let mut pixel_mask = Array3::<i64>::zeros((1, canvas_h as usize, canvas_w as usize));
    let mean = [0.485_f32, 0.456, 0.406];
    let std = [0.229_f32, 0.224, 0.225];

    for (x, y, px) in resized.enumerate_pixels() {
        pixel_mask[[0, y as usize, x as usize]] = 1;
        for c in 0..3 {
            let v = (px[c] as f32 / 255.0 - mean[c]) / std[c];
            pixel_values[[0, c, y as usize, x as usize]] = f16::from_f32(v);
        }
    }

    let outputs = session.run(ort::inputs![
        "input_ids" => TensorRef::from_array_view(&input_ids)?,
        "token_type_ids" => TensorRef::from_array_view(&token_type_ids)?,
        "attention_mask" => TensorRef::from_array_view(&attention_mask)?,
        "pixel_mask" => TensorRef::from_array_view(&pixel_mask)?,
        "pixel_values" => TensorRef::from_array_view(&pixel_values)?,
    ])?;

    let logits = outputs["logits"].try_extract_array::<f16>()?;
    let boxes = outputs["pred_boxes"].try_extract_array::<f16>()?;

    let num_queries = logits.shape()[1];
    let token_end = seq_len.saturating_sub(1).min(logits.shape()[2]);
    let mut phrase_spans: Vec<(String, Vec<usize>)> = Vec::new();
    for (t, label) in token_labels.iter().enumerate().take(token_end).skip(1) {
        if label.is_empty() {
            continue;
        }
        if let Some((_, indices)) = phrase_spans.last_mut().filter(|(l, _)| l == label) {
            indices.push(t);
        } else {
            phrase_spans.push((label.clone(), vec![t]));
        }
    }
    let mut dets = Vec::new();

    for q in 0..num_queries {
        let mut best_logit = f32::NEG_INFINITY;
        let mut best_label = "";
        for (label, indices) in &phrase_spans {
            let min_logit = indices
                .iter()
                .map(|&t| logits[[0, q, t]].to_f32())
                .fold(f32::INFINITY, f32::min);
            if min_logit > best_logit {
                best_logit = min_logit;
                best_label = label.as_str();
            }
        }
        let score = 1.0 / (1.0 + (-best_logit).exp());
        if score < cli.threshold {
            continue;
        }

        let x_scale = canvas_w as f32 / resized_w as f32;
        let y_scale = canvas_h as f32 / resized_h as f32;
        let cx = boxes[[0, q, 0]].to_f32() * x_scale * orig_w as f32;
        let cy = boxes[[0, q, 1]].to_f32() * y_scale * orig_h as f32;
        let bw = boxes[[0, q, 2]].to_f32() * x_scale * orig_w as f32;
        let bh = boxes[[0, q, 3]].to_f32() * y_scale * orig_h as f32;

        dets.push(Detection {
            x1: (cx - bw * 0.5).clamp(0.0, orig_w as f32),
            y1: (cy - bh * 0.5).clamp(0.0, orig_h as f32),
            x2: (cx + bw * 0.5).clamp(0.0, orig_w as f32),
            y2: (cy + bh * 0.5).clamp(0.0, orig_h as f32),
            score,
            label: best_label.to_string(),
        });
    }

    let mut kept = nms(dets, cli.nms);
    if !cli.keep.is_empty() {
        kept.retain(|d| cli.keep.iter().any(|k| k.eq_ignore_ascii_case(&d.label)));
    }
    if cli.union {
        for d in &kept {
            println!(
                "{:.2},{:.2},{:.2},{:.2},{:.4},{}",
                d.x1, d.y1, d.x2, d.y2, d.score, d.label
            );
        }
        if !kept.is_empty() {
            let union_det = Detection {
                x1: kept.iter().map(|d| d.x1).fold(f32::INFINITY, f32::min),
                y1: kept.iter().map(|d| d.y1).fold(f32::INFINITY, f32::min),
                x2: kept.iter().map(|d| d.x2).fold(f32::NEG_INFINITY, f32::max),
                y2: kept.iter().map(|d| d.y2).fold(f32::NEG_INFINITY, f32::max),
                score: kept.iter().map(|d| d.score).fold(0.0_f32, f32::max),
                label: "union".to_string(),
            };
            kept = vec![union_det];
        }
    }
    if cli.pad > 0.0 {
        for d in &mut kept {
            let pad_x = (d.x2 - d.x1) * cli.pad;
            let pad_y = (d.y2 - d.y1) * cli.pad;
            d.x1 = (d.x1 - pad_x).clamp(0.0, orig_w as f32);
            d.y1 = (d.y1 - pad_y).clamp(0.0, orig_h as f32);
            d.x2 = (d.x2 + pad_x).clamp(0.0, orig_w as f32);
            d.y2 = (d.y2 + pad_y).clamp(0.0, orig_h as f32);
        }
    }

    if let Some(out_target) = &cli.out_dir {
        let stem = cli
            .image
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("crop");
        let direct_file = cli.union && !out_target.is_dir() && out_target.extension().is_some();
        if direct_file {
            if let Some(parent) = out_target.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent)?;
            }
        } else {
            fs::create_dir_all(out_target)?;
        }
        for (i, d) in kept.iter().enumerate() {
            let x = d.x1.floor() as u32;
            let y = d.y1.floor() as u32;
            let w = (d.x2.ceil() as u32).saturating_sub(x).max(1).min(orig_w - x);
            let h = (d.y2.ceil() as u32).saturating_sub(y).max(1).min(orig_h - y);
            let crop = img.crop_imm(x, y, w, h);
            let out_path = if direct_file {
                out_target.clone()
            } else {
                let tag = sanitize_label(&d.label);
                out_target.join(format!("{stem}_{i}_{tag}_{:.2}.png", d.score))
            };
            crop.save(&out_path)?;
            println!(
                "{},{:.2},{:.2},{:.2},{:.2},{:.4},{}",
                out_path.display(),
                d.x1,
                d.y1,
                d.x2,
                d.y2,
                d.score,
                d.label
            );
        }
	} else {
		for d in &kept {
			println!(
			"{:.2},{:.2},{:.2},{:.2},{:.4},{}",
			d.x1, d.y1, d.x2, d.y2, d.score, d.label
			);
		}
	}
	Ok(())
}

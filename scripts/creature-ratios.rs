#!/usr/bin/env -S cargo -Zscript
---
package = { edition = "2024" }
---

use std::env;
use std::fs;
use std::io::{self, Read};
use std::process;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Reference,
    Render,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FaceHeightMode {
    Union,
    Span,
}

#[derive(Debug, Clone)]
struct Landmark {
    side: Side,
    label: String,
    score: f64,
    center_x: f64,
    center_y: f64,
    width: f64,
    _height: f64,
    box_x0: f64,
    box_y0: f64,
    box_x1: f64,
    box_y1: f64,
}

#[derive(Debug, Default)]
struct SideRatios {
    face_height: Option<f64>,
    eye_pair: Option<(Landmark, Landmark)>,
    eye_spacing: Option<f64>,
    snout: Option<Landmark>,
    eye_spacing_over_face_height: Option<f64>,
    snout_width_over_eye_spacing: Option<f64>,
    eye_to_snout_y_over_face_height: Option<f64>,
    notes: Vec<String>,
}

fn print_usage() {
    eprintln!(
        "Usage: creature-ratios.rs [--face-height union|span] [INPUT_FILE]\n\
         \n\
         Reads render-compare.rs stdout from INPUT_FILE or stdin and prints\n\
         creature landmark ratio comparisons (ref, render, delta = render - ref).\n\
         \n\
         Options:\n\
           --face-height union|span  Denominator for face_height (default: union = 1.0)\n\
           -h, --help                Show this help message"
    );
}

fn parse_pair(text: &str) -> Option<(f64, f64)> {
    let mut parts = text.split(',');
    let first = parts.next()?.trim().parse::<f64>().ok()?;
    let second = parts.next()?.trim().parse::<f64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((first, second))
}

fn parse_quad(text: &str) -> Option<(f64, f64, f64, f64)> {
    let mut parts = text.split(',');
    let first = parts.next()?.trim().parse::<f64>().ok()?;
    let second = parts.next()?.trim().parse::<f64>().ok()?;
    let third = parts.next()?.trim().parse::<f64>().ok()?;
    let fourth = parts.next()?.trim().parse::<f64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((first, second, third, fourth))
}

fn parse_landmark_line(line: &str) -> Option<Result<Landmark, String>> {
    let trimmed = line.trim();
    let (side, rest) = if let Some(remainder) = trimmed.strip_prefix("ref landmark '") {
        (Side::Reference, remainder)
    } else if let Some(remainder) = trimmed.strip_prefix("render landmark '") {
        (Side::Render, remainder)
    } else {
        return None;
    };

    let parse_inner = || -> Option<Landmark> {
        let label_end = rest.find('\'')?;
        let label = rest[..label_end].to_string();
        let after_label = &rest[label_end + 1..];

        let score_start = after_label.strip_prefix(" (score=")?;
        let score_end = score_start.find("):")?;
        let score = score_start[..score_end].trim().parse::<f64>().ok()?;
        let metrics = &score_start[score_end + 2..];

        let center_start = metrics.trim_start().strip_prefix("center=(")?;
        let center_end = center_start.find(')')?;
        let (center_x, center_y) = parse_pair(&center_start[..center_end])?;
        let after_center = &center_start[center_end + 1..];

        let size_start = after_center.trim_start().strip_prefix("size=(")?;
        let size_end = size_start.find(')')?;
        let (width, _height) = parse_pair(&size_start[..size_end])?;
        let after_size = &size_start[size_end + 1..];

        let box_start = after_size.trim_start().strip_prefix("box=(")?;
        let box_end = box_start.find(')')?;
        let (box_x0, box_y0, box_x1, box_y1) = parse_quad(&box_start[..box_end])?;

        Some(Landmark {
            side,
            label,
            score,
            center_x,
            center_y,
            width,
            _height,
            box_x0,
            box_y0,
            box_x1,
            box_y1,
        })
    };

    match parse_inner() {
        Some(landmark) => Some(Ok(landmark)),
        None => Some(Err(format!("Could not parse landmark line: {trimmed}"))),
    }
}

fn select_eye_pair(landmarks: &[&Landmark]) -> Result<(Landmark, Landmark), String> {
    let eye_candidates: Vec<&Landmark> = landmarks
        .iter()
        .copied()
        .filter(|landmark| {
            landmark.label.eq_ignore_ascii_case("eyes")
                || landmark.label.eq_ignore_ascii_case("eye")
        })
        .collect();

    if eye_candidates.len() < 2 {
        return Err(format!(
            "missing eyes pair (found {} 'eyes'/'eye' landmark{})",
            eye_candidates.len(),
            if eye_candidates.len() == 1 { "" } else { "s" }
        ));
    }

    if eye_candidates.len() == 2 {
        let mut first = eye_candidates[0].clone();
        let mut second = eye_candidates[1].clone();
        if first.center_x > second.center_x {
            std::mem::swap(&mut first, &mut second);
        }
        return Ok((first, second));
    }

    // Filter out likely union boxes that horizontally enclose the centers of >= 2 other eye boxes.
    let non_union: Vec<&Landmark> = eye_candidates
        .iter()
        .copied()
        .filter(|candidate| {
            let enclosed_others = eye_candidates
                .iter()
                .filter(|other| {
                    !std::ptr::eq(*candidate, **other)
                        && other.center_x >= candidate.box_x0
                        && other.center_x <= candidate.box_x1
                })
                .count();
            enclosed_others < 2
        })
        .collect();

    let mut pool = if non_union.len() >= 2 {
        non_union
    } else {
        eye_candidates
    };

    // Pick the two smallest-width boxes, breaking ties by highest score.
    pool.sort_by(|left, right| {
        left.width
            .total_cmp(&right.width)
            .then_with(|| right.score.total_cmp(&left.score))
    });

    let mut first = pool[0].clone();
    let mut second = pool[1].clone();
    if first.center_x > second.center_x {
        std::mem::swap(&mut first, &mut second);
    }
    Ok((first, second))
}

fn select_snout(landmarks: &[&Landmark]) -> Option<Landmark> {
    landmarks
        .iter()
        .copied()
        .filter(|landmark| landmark.label.eq_ignore_ascii_case("snout"))
        .max_by(|left, right| left.score.total_cmp(&right.score))
        .cloned()
}

fn compute_side_ratios(landmarks: &[&Landmark], face_height_mode: FaceHeightMode) -> SideRatios {
    let mut result = SideRatios::default();

    if landmarks.is_empty() {
        result.notes.push("no landmarks detected".to_string());
        return result;
    }

    let face_height = match face_height_mode {
        FaceHeightMode::Union => 1.0,
        FaceHeightMode::Span => {
            let min_y = landmarks
                .iter()
                .map(|landmark| landmark.box_y0)
                .fold(f64::INFINITY, f64::min);
            let max_y = landmarks
                .iter()
                .map(|landmark| landmark.box_y1)
                .fold(f64::NEG_INFINITY, f64::max);
            let span = max_y - min_y;
            if span.is_finite() && span > 1e-6 {
                span
            } else {
                result
                    .notes
                    .push("invalid landmark vertical span (<= 0)".to_string());
                return result;
            }
        }
    };
    result.face_height = Some(face_height);

    match select_eye_pair(landmarks) {
        Ok((left_eye, right_eye)) => {
            let delta_x = right_eye.center_x - left_eye.center_x;
            let delta_y = right_eye.center_y - left_eye.center_y;
            let spacing = (delta_x * delta_x + delta_y * delta_y).sqrt();
            if spacing > 1e-6 {
                result.eye_spacing = Some(spacing);
                result.eye_spacing_over_face_height = Some(spacing / face_height);
            } else {
                result
                    .notes
                    .push("degenerate eye pair (eye spacing ~ 0)".to_string());
            }
            result.eye_pair = Some((left_eye, right_eye));
        }
        Err(reason) => {
            result.notes.push(reason);
        }
    }

    match select_snout(landmarks) {
        Some(snout) => {
            if let Some(spacing) = result.eye_spacing {
                result.snout_width_over_eye_spacing = Some(snout.width / spacing);
            }
            if let Some((ref left_eye, ref right_eye)) = result.eye_pair {
                let eye_center_y = 0.5 * (left_eye.center_y + right_eye.center_y);
                result.eye_to_snout_y_over_face_height =
                    Some((snout.center_y - eye_center_y) / face_height);
            }
            result.snout = Some(snout);
        }
        None => {
            result.notes.push("missing 'snout' landmark".to_string());
        }
    }

    result
}

fn format_value(value: Option<f64>) -> String {
    match value {
        Some(number) => format!("{number:.3}"),
        None => "n/a".to_string(),
    }
}

fn format_delta(reference: Option<f64>, render: Option<f64>) -> String {
    match (reference, render) {
        (Some(ref_value), Some(render_value)) => format!("{:+.3}", render_value - ref_value),
        _ => "n/a".to_string(),
    }
}

fn print_selection_summary(side_label: &str, ratios: &SideRatios) {
    let eye_text = match &ratios.eye_pair {
        Some((left, right)) => format!(
            "eyes=({:.3},{:.3}) [s={:.2}, w={:.3}] & ({:.3},{:.3}) [s={:.2}, w={:.3}]",
            left.center_x,
            left.center_y,
            left.score,
            left.width,
            right.center_x,
            right.center_y,
            right.score,
            right.width
        ),
        None => "eyes=none".to_string(),
    };
    let snout_text = match &ratios.snout {
        Some(snout) => format!(
            "snout=({:.3},{:.3}) [s={:.2}, w={:.3}]",
            snout.center_x, snout.center_y, snout.score, snout.width
        ),
        None => "snout=none".to_string(),
    };
    let face_height_text = format_value(ratios.face_height);
    println!("  {side_label:<6}: face_height={face_height_text}, {eye_text}, {snout_text}");
    for note in &ratios.notes {
        println!("  {side_label:<6} note: {note}");
    }
}

fn main() {
    let mut face_height_mode = FaceHeightMode::Union;
    let mut input_path: Option<String> = None;

    let mut arguments = env::args().skip(1);
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "-h" | "--help" => {
                print_usage();
                return;
            }
            "--face-height" => {
                let Some(value) = arguments.next() else {
                    eprintln!("Error: --face-height requires 'union' or 'span'.");
                    process::exit(2);
                };
                face_height_mode = match value.as_str() {
                    "union" => FaceHeightMode::Union,
                    "span" => FaceHeightMode::Span,
                    other => {
                        eprintln!(
                            "Error: invalid --face-height value '{other}'; expected 'union' or 'span'."
                        );
                        process::exit(2);
                    }
                };
            }
            other if other.starts_with('-') => {
                eprintln!("Error: unknown option '{other}'.");
                print_usage();
                process::exit(2);
            }
            path => {
                if input_path.is_some() {
                    eprintln!("Error: multiple input files provided; expected at most one.");
                    process::exit(2);
                }
                input_path = Some(path.to_string());
            }
        }
    }

    let content = match input_path {
        Some(path) => match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) => {
                eprintln!("Error: failed to read '{path}': {error}");
                process::exit(1);
            }
        },
        None => {
            let mut buffer = String::new();
            if let Err(error) = io::stdin().read_to_string(&mut buffer) {
                eprintln!("Error: failed to read stdin: {error}");
                process::exit(1);
            }
            buffer
        }
    };

    let mut landmarks: Vec<Landmark> = Vec::new();
    for line in content.lines() {
        if let Some(parsed) = parse_landmark_line(line) {
            match parsed {
                Ok(landmark) => landmarks.push(landmark),
                Err(warning) => eprintln!("Warning: {warning}"),
            }
        }
    }

    let reference_landmarks: Vec<&Landmark> = landmarks
        .iter()
        .filter(|landmark| landmark.side == Side::Reference)
        .collect();
    let render_landmarks: Vec<&Landmark> = landmarks
        .iter()
        .filter(|landmark| landmark.side == Side::Render)
        .collect();

    let ref_ratios = compute_side_ratios(&reference_landmarks, face_height_mode);
    let render_ratios = compute_side_ratios(&render_landmarks, face_height_mode);

    let mode_name = match face_height_mode {
        FaceHeightMode::Union => "union (1.0)",
        FaceHeightMode::Span => "span (max y1 - min y0)",
    };

    println!("Creature landmark ratios (face_height = {mode_name}):");
    println!(
        "{:<32} {:>8} {:>8} {:>12}",
        "ratio", "ref", "render", "delta"
    );
    println!("{}", "-".repeat(64));

    let rows = [
        (
            "eye_spacing / face_height",
            ref_ratios.eye_spacing_over_face_height,
            render_ratios.eye_spacing_over_face_height,
        ),
        (
            "snout_width / eye_spacing",
            ref_ratios.snout_width_over_eye_spacing,
            render_ratios.snout_width_over_eye_spacing,
        ),
        (
            "eye_to_snout_y / face_height",
            ref_ratios.eye_to_snout_y_over_face_height,
            render_ratios.eye_to_snout_y_over_face_height,
        ),
    ];

    for (name, ref_value, render_value) in rows {
        println!(
            "{name:<32} {:>8} {:>8} {:>12}",
            format_value(ref_value),
            format_value(render_value),
            format_delta(ref_value, render_value),
        );
    }

    println!();
    println!("Selected landmarks:");
    print_selection_summary("ref", &ref_ratios);
    print_selection_summary("render", &render_ratios);
}

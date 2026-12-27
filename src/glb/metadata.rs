use super::*;

#[derive(Debug, Clone, PartialEq)]
pub enum GlbParamValue {
    Integer(i64),
    Float(f32),
    Bool(bool),
    String(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct GlbParamMetadata {
    pub name: String,
    pub ty: String,
    pub value: Option<GlbParamValue>,
    pub source: &'static str,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GlbMetadata {
    pub name: Option<String>,
    pub inputs: Vec<String>,
    pub entry: String,
    pub command_line: Option<String>,
    pub args: Vec<String>,
    pub parameters: Vec<GlbParamMetadata>,
}

/// Quotes a single argument for POSIX shells when it contains whitespace or metacharacters.
pub fn quote_shell_arg(arg: &str) -> String {
    if !arg.is_empty()
        && arg.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(b, b'-' | b'_' | b'.' | b'/' | b':' | b'=' | b'+' | b',' | b'@')
        })
    {
        arg.to_string()
    } else {
        let mut quoted = String::with_capacity(arg.len() + 2);
        quoted.push('\'');
        for ch in arg.chars() {
            if ch == '\'' {
                quoted.push_str("'\\''");
            } else {
                quoted.push(ch);
            }
        }
        quoted.push('\'');
        quoted
    }
}

/// Joins command-line arguments into a shell-quoted command string for easy regeneration.
pub fn format_command_line(args: &[String]) -> String {
    args.iter()
        .map(|arg| quote_shell_arg(arg))
        .collect::<Vec<_>>()
        .join(" ")
}

pub(super) fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

pub(super) fn json_f32(v: f32) -> String {
    if v.is_finite() {
        format!("{}", v)
    } else {
        "null".to_string()
    }
}

fn bounds_json(min: [f32; 3], max: [f32; 3]) -> String {
    let center = [
        (min[0] + max[0]) * 0.5,
        (min[1] + max[1]) * 0.5,
        (min[2] + max[2]) * 0.5,
    ];
    let size = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
    format!(
        r#"{{"min":[{},{},{}],"max":[{},{},{}],"center":[{},{},{}],"size":[{},{},{}]}}"#,
        json_f32(min[0]), json_f32(min[1]), json_f32(min[2]),
        json_f32(max[0]), json_f32(max[1]), json_f32(max[2]),
        json_f32(center[0]), json_f32(center[1]), json_f32(center[2]),
        json_f32(size[0]), json_f32(size[1]), json_f32(size[2]),
    )
}

pub(super) fn root_extras_json(
    meta: &GlbMetadata,
    submeshes: &[SubMesh],
    submesh_metas_json: &[String],
    overall_min: [f32; 3],
    overall_max: [f32; 3],
) -> String {
    let inputs_json: Vec<String> = meta
        .inputs
        .iter()
        .map(|p| format!(r#""{}""#, escape_json_str(p)))
        .collect();
    let params_json: Vec<String> = meta
        .parameters
        .iter()
        .map(|p| {
            let val_json = match &p.value {
                Some(GlbParamValue::Integer(n)) => n.to_string(),
                Some(GlbParamValue::Float(f)) => json_f32(*f),
                Some(GlbParamValue::Bool(b)) => b.to_string(),
                Some(GlbParamValue::String(s)) => format!(r#""{}""#, escape_json_str(s)),
                None => "null".to_string(),
            };
            format!(
                r#"{{"name":"{}","type":"{}","value":{},"source":"{}"}}"#,
                escape_json_str(&p.name),
                escape_json_str(&p.ty),
                val_json,
                escape_json_str(p.source),
            )
        })
        .collect();
    let total_verts: usize = submeshes.iter().map(|sm| sm.positions.len()).sum();
    let total_tris: usize = submeshes.iter().map(|sm| sm.indices.len()).sum();
    let mut cmd_fields = String::new();
    if let Some(ref command_line) = meta.command_line {
        cmd_fields.push_str(&format!(
            r#","command_line":"{}""#,
            escape_json_str(command_line)
        ));
    }
    if !meta.args.is_empty() {
        let args_json: Vec<String> = meta
            .args
            .iter()
            .map(|a| format!(r#""{}""#, escape_json_str(a)))
            .collect();
        cmd_fields.push_str(&format!(r#","args":[{}]"#, args_json.join(",")));
    }
    format!(
        r#"{{"ulam":{{"version":1,"inputs":[{}],"entry":"{}"{},"coordinate_system":{{"up":[0,1,0],"forward":[0,0,1],"handedness":"right"}},"bounds":{},"stats":{{"submeshes":{},"vertices":{},"triangles":{}}},"parameters":[{}],"submeshes":[{}]}}}}"#,
        inputs_json.join(","),
        escape_json_str(&meta.entry),
        cmd_fields,
        bounds_json(overall_min, overall_max),
        submeshes.len(),
        total_verts,
        total_tris,
        params_json.join(","),
        submesh_metas_json.join(","),
    )
}

pub(super) fn submesh_meta_json(
    index: usize,
    sm: &SubMesh,
    min: [f32; 3],
    max: [f32; 3],
    has_alpha: bool,
) -> String {
    let mut fields = vec![format!(r#""index":{}"#, index)];
    if let Some(ref name) = sm.material.name {
        fields.push(format!(r#""name":"{}""#, escape_json_str(name)));
    }
    fields.push(format!(r#""vertices":{}"#, sm.positions.len()));
    fields.push(format!(r#""triangles":{}"#, sm.indices.len()));
    fields.push(format!(r#""bounds":{}"#, bounds_json(min, max)));

    let alpha_mode_str = match sm.material.alpha_mode {
        Some(AlphaMode::Opaque) => r#""OPAQUE""#,
        Some(AlphaMode::Mask) => r#""MASK""#,
        Some(AlphaMode::Blend) => r#""BLEND""#,
        None if sm.material.alpha_cutoff.is_some() || has_alpha => r#""MASK""#,
        None => "null",
    };
    let alpha_cutoff_str = match sm.material.alpha_cutoff {
        Some(c) => json_f32(c),
        None if has_alpha && sm.material.alpha_mode.is_none() => "0.5".to_string(),
        None => "null".to_string(),
    };
    fields.push(format!(
        r#""material":{{"roughness":{},"metallic":{},"alpha_mode":{},"alpha_cutoff":{}}}"#,
        json_f32(sm.material.roughness),
        json_f32(sm.material.metallic),
        alpha_mode_str,
        alpha_cutoff_str,
    ));

    if let Some(ref tex) = sm.texture {
        fields.push(format!(
            r#""texture":{{"width":{},"height":{},"has_alpha":{},"has_normal":{},"has_metallic_roughness":{},"has_biome_mask":{}}}"#,
            tex.width,
            tex.height,
            tex.alpha.is_some(),
            tex.normal_rgb.is_some(),
            tex.metallic_roughness_rgb.is_some(),
            tex.biome_mask.is_some(),
        ));
    }

    if let Some(info) = sm.sdf_info {
        fields.push(format!(
            r#""sdf_grid":{{"res":[{},{},{}],"voxel_min":[{},{},{}],"voxel_max":[{},{},{}]}}"#,
            info.res[0], info.res[1], info.res[2],
            json_f32(info.min_voxel[0]), json_f32(info.min_voxel[1]), json_f32(info.min_voxel[2]),
            json_f32(info.max_voxel[0]), json_f32(info.max_voxel[1]), json_f32(info.max_voxel[2]),
        ));
    }

    if !sm.zones.is_empty() {
        let zones_json: Vec<String> = sm
            .zones
            .iter()
            .map(|zone| {
                let ranges_json: Vec<String> = zone
                    .ranges
                    .iter()
                    .map(|[start, end]| format!("[{},{}]", start, end))
                    .collect();
                format!(
                    r#"{{"name":"{}","ranges":[{}]}}"#,
                    escape_json_str(&zone.name),
                    ranges_json.join(","),
                )
            })
            .collect();
        fields.push(format!(r#""zones":[{}]"#, zones_json.join(",")));
    }

    format!("{{{}}}", fields.join(","))
}

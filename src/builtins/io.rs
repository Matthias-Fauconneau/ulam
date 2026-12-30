//! I/O, raycast, image sampling, and intermediate-value inspection builtins.

use std::{fs, rc::Rc};
use crate::{
	ast::{
		span::nospan,
		Expr, Parameter, Type, TypeKind,
	},
	eval::{
		builtins::{register_with_named_args as register, Args},
		Environment, FromValue, TypeError, Value,
	},
	surface::{Surface, TextureData},
};
use super::vec3;

fn vec3_record<'t>(v: [f32; 3]) -> Value<'t> {
	Value::Record(Rc::new(vec![
		("x", Value::Float(v[0])),
		("y", Value::Float(v[1])),
		("z", Value::Float(v[2])),
	]))
}

fn uv_record<'t>(u: f32, v: f32) -> Value<'t> {
	Value::Record(Rc::new(vec![
		("u", Value::Float(u)),
		("v", Value::Float(v)),
	]))
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency JSON parser / serializer for `Value`

struct JsonParser<'a> {
	bytes: &'a [u8],
	pos: usize,
}

impl<'a> JsonParser<'a> {
	fn new(src: &'a str) -> Self {
		Self { bytes: src.as_bytes(), pos: 0 }
	}

	fn skip_ws(&mut self) {
		while self.pos < self.bytes.len() {
			match self.bytes[self.pos] {
				b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
				_ => break,
			}
		}
	}

	fn peek(&self) -> Option<u8> {
		self.bytes.get(self.pos).copied()
	}

	fn parse_value<'t>(&mut self) -> Result<Value<'t>, String> {
		self.skip_ws();
		match self.peek() {
			Some(b'{') => self.parse_object(),
			Some(b'[') => self.parse_array(),
			Some(b'"') => self.parse_string().map(Value::String),
			Some(b't') => self.expect_bytes(b"true").map(|_| Value::Bool(true)),
			Some(b'f') => self.expect_bytes(b"false").map(|_| Value::Bool(false)),
			Some(b'n') => self.expect_bytes(b"null").map(|_| Value::Bool(false)),
			Some(b'-' | b'0'..=b'9') => self.parse_number(),
			Some(c) => Err(format!("unexpected byte '{}' at offset {}", c as char, self.pos)),
			None => Err("unexpected end of JSON input".to_string()),
		}
	}

	fn expect_bytes(&mut self, expected: &[u8]) -> Result<(), String> {
		if self.bytes[self.pos..].starts_with(expected) {
			self.pos += expected.len();
			Ok(())
		} else {
			Err(format!("invalid JSON literal at offset {}", self.pos))
		}
	}

	fn parse_object<'t>(&mut self) -> Result<Value<'t>, String> {
		self.pos += 1; // '{'
		self.skip_ws();
		let mut fields: Vec<(&'t str, Value<'t>)> = Vec::new();
		if self.peek() == Some(b'}') {
			self.pos += 1;
			return Ok(Value::Record(Rc::new(fields)));
		}
		loop {
			self.skip_ws();
			let key = self.parse_string()?;
			// Intern field name into a leaked &'static str so it satisfies Value::Record<'t>.
			let key_ref: &'t str = Box::leak(key.into_boxed_str());
			self.skip_ws();
			if self.peek() != Some(b':') {
				return Err(format!("expected ':' at offset {}", self.pos));
			}
			self.pos += 1;
			let val = self.parse_value()?;
			fields.push((key_ref, val));
			self.skip_ws();
			match self.peek() {
				Some(b',') => self.pos += 1,
				Some(b'}') => {
					self.pos += 1;
					break;
				}
				_ => return Err(format!("expected ',' or '}}' at offset {}", self.pos)),
			}
		}
		Ok(Value::Record(Rc::new(fields)))
	}

	fn parse_array<'t>(&mut self) -> Result<Value<'t>, String> {
		self.pos += 1; // '['
		self.skip_ws();
		let mut items = Vec::new();
		if self.peek() == Some(b']') {
			self.pos += 1;
			return Ok(Value::List(Rc::new(items)));
		}
		loop {
			items.push(self.parse_value()?);
			self.skip_ws();
			match self.peek() {
				Some(b',') => self.pos += 1,
				Some(b']') => {
					self.pos += 1;
					break;
				}
				_ => return Err(format!("expected ',' or ']' at offset {}", self.pos)),
			}
		}
		Ok(Value::List(Rc::new(items)))
	}

	fn parse_string(&mut self) -> Result<String, String> {
		if self.peek() != Some(b'"') {
			return Err(format!("expected '\"' at offset {}", self.pos));
		}
		self.pos += 1;
		let mut out = String::new();
		while let Some(b) = self.peek() {
			self.pos += 1;
			match b {
				b'"' => return Ok(out),
				b'\\' => {
					let esc = self.peek().ok_or_else(|| "unterminated escape sequence".to_string())?;
					self.pos += 1;
					match esc {
						b'"' => out.push('"'),
						b'\\' => out.push('\\'),
						b'/' => out.push('/'),
						b'b' => out.push('\u{0008}'),
						b'f' => out.push('\u{000c}'),
						b'n' => out.push('\n'),
						b'r' => out.push('\r'),
						b't' => out.push('\t'),
						b'u' => {
							if self.pos + 4 > self.bytes.len() {
								return Err("truncated \\u escape".to_string());
							}
							let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
								.map_err(|_| "invalid \\u escape".to_string())?;
							let code = u32::from_str_radix(hex, 16)
								.map_err(|_| "invalid \\u hex".to_string())?;
							if let Some(ch) = char::from_u32(code) {
								out.push(ch);
							}
							self.pos += 4;
						}
						other => return Err(format!("invalid escape '\\{}'", other as char)),
					}
				}
				other => out.push(other as char),
			}
		}
		Err("unterminated JSON string".to_string())
	}

	fn parse_number<'t>(&mut self) -> Result<Value<'t>, String> {
		let start = self.pos;
		let mut is_float = false;
		if self.peek() == Some(b'-') {
			self.pos += 1;
		}
		while let Some(b'0'..=b'9') = self.peek() {
			self.pos += 1;
		}
		if self.peek() == Some(b'.') {
			is_float = true;
			self.pos += 1;
			while let Some(b'0'..=b'9') = self.peek() {
				self.pos += 1;
			}
		}
		if matches!(self.peek(), Some(b'e' | b'E')) {
			is_float = true;
			self.pos += 1;
			if matches!(self.peek(), Some(b'+' | b'-')) {
				self.pos += 1;
			}
			while let Some(b'0'..=b'9') = self.peek() {
				self.pos += 1;
			}
		}
		let slice = std::str::from_utf8(&self.bytes[start..self.pos])
			.map_err(|_| "invalid UTF-8 in number".to_string())?;
		if !is_float
			&& let Ok(i) = slice.parse::<i64>()
		{
			return Ok(Value::Integer(i));
		}
		let f = slice.parse::<f32>().map_err(|_| format!("invalid number '{slice}'"))?;
		Ok(Value::Float(f))
	}
}

fn json_escape_string(s: &str, out: &mut String) {
	out.push('"');
	for ch in s.chars() {
		match ch {
			'"' => out.push_str("\\\""),
			'\\' => out.push_str("\\\\"),
			'\n' => out.push_str("\\n"),
			'\r' => out.push_str("\\r"),
			'\t' => out.push_str("\\t"),
			c => out.push(c),
		}
	}
	out.push('"');
}

fn value_to_json(val: &Value<'_>, out: &mut String, indent: usize) {
	match val {
		Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
		Value::Integer(i) => out.push_str(&i.to_string()),
		Value::Float(f) => {
			if f.is_finite() {
				out.push_str(&format!("{f}"));
			} else {
				out.push_str("null");
			}
		}
		Value::String(s) => json_escape_string(s, out),
		Value::List(items) => {
			if items.is_empty() {
				out.push_str("[]");
				return;
			}
			out.push('[');
			for (idx, item) in items.iter().enumerate() {
				if idx > 0 {
					out.push_str(", ");
				}
				value_to_json(item, out, indent);
			}
			out.push(']');
		}
		Value::Record(fields) => {
			if fields.is_empty() {
				out.push_str("{}");
				return;
			}
			let pad = "  ".repeat(indent + 1);
			let end_pad = "  ".repeat(indent);
			out.push_str("{\n");
			for (idx, (k, v)) in fields.iter().enumerate() {
				if idx > 0 {
					out.push_str(",\n");
				}
				out.push_str(&pad);
				json_escape_string(k, out);
				out.push_str(": ");
				value_to_json(v, out, indent + 1);
			}
			out.push('\n');
			out.push_str(&end_pad);
			out.push('}');
		}
		Value::Surface(surface) => {
			let verts: usize = surface.submeshes.iter().map(|m| m.positions.len()).sum();
			let tris: usize = surface.submeshes.iter().map(|m| m.indices.len()).sum();
			out.push_str(&format!(
				"{{\"type\": \"Surface\", \"submeshes\": {}, \"vertices\": {verts}, \"triangles\": {tris}}}",
				surface.submeshes.len()
			));
		}
		Value::Texture(tex) => {
			out.push_str(&format!("{{\"type\": \"Texture\", \"width\": {}, \"height\": {}}}", tex.width, tex.height));
		}
		other => {
			json_escape_string(&format!("<{}>", other.type_name()), out);
		}
	}
}

fn format_inspect(val: &Value<'_>, depth: usize) -> String {
	match val {
		Value::Bool(b) => b.to_string(),
		Value::Integer(i) => i.to_string(),
		Value::Float(f) => format!("{f:.6}"),
		Value::String(s) => format!("{s:?}"),
		Value::List(items) => {
			if depth >= 2 || items.len() > 8 {
				let preview: Vec<String> = items.iter().take(4).map(|x| format_inspect(x, depth + 1)).collect();
				if items.len() > 4 {
					format!("[len={}: {}, ...]", items.len(), preview.join(", "))
				} else {
					format!("[{}]", preview.join(", "))
				}
			} else {
				let parts: Vec<String> = items.iter().map(|x| format_inspect(x, depth + 1)).collect();
				format!("[{}]", parts.join(", "))
			}
		}
		Value::Record(fields) => {
			if depth >= 2 {
				let keys: Vec<&str> = fields.iter().map(|(k, _)| *k).collect();
				format!("({}...)", keys.join(", "))
			} else {
				let parts: Vec<String> = fields
					.iter()
					.map(|(k, v)| format!("{k}: {}", format_inspect(v, depth + 1)))
					.collect();
				format!("({})", parts.join(", "))
			}
		}
		Value::Surface(surface) => {
			let verts: usize = surface.submeshes.iter().map(|m| m.positions.len()).sum();
			let tris: usize = surface.submeshes.iter().map(|m| m.indices.len()).sum();
			let mut min = [f32::INFINITY; 3];
			let mut max = [f32::NEG_INFINITY; 3];
			for mesh in &surface.submeshes {
				for p in &mesh.positions {
					for i in 0..3 {
						min[i] = min[i].min(p[i]);
						max[i] = max[i].max(p[i]);
					}
				}
			}
			if verts == 0 {
				"Surface(empty)".to_string()
			} else {
				format!(
					"Surface(submeshes={}, verts={verts}, tris={tris}, min=({:.4},{:.4},{:.4}), max=({:.4},{:.4},{:.4}))",
					surface.submeshes.len(),
					min[0], min[1], min[2],
					max[0], max[1], max[2]
				)
			}
		}
		Value::Texture(tex) => {
			format!("Texture({}x{}, rgb={}, alpha={})", tex.width, tex.height, tex.rgb.is_some(), tex.alpha.is_some())
		}
		other => format!("<{}>", other.type_name()),
	}
}

fn hit_to_value<'t>(hit: Option<crate::surface::RaycastHit>, miss_dist: f32) -> Value<'t> {
	if let Some(hit) = hit {
		Value::Record(Rc::new(vec![
			("hit", Value::Bool(true)),
			("position", vec3_record(hit.position)),
			("normal", vec3_record(hit.normal)),
			("uv", uv_record(hit.uv[0], hit.uv[1])),
			("distance", Value::Float(hit.distance)),
			("part", Value::String(hit.part)),
		]))
	} else {
		Value::Record(Rc::new(vec![
			("hit", Value::Bool(false)),
			("position", vec3_record([0.0, 0.0, 0.0])),
			("normal", vec3_record([0.0, 1.0, 0.0])),
			("uv", uv_record(0.0, 0.0)),
			("distance", Value::Float(miss_dist)),
			("part", Value::String(String::new())),
		]))
	}
}

#[allow(unused_doc_comments)]
pub fn register_io<'t>(env: &mut Environment<'t>) {
	let raycast_ret = Type::anonymous(TypeKind::Record(vec![
		("hit", nospan(Type::anonymous(TypeKind::Bool))),
		("position", nospan(vec3::expected_type())),
		("normal", nospan(vec3::expected_type())),
		("uv", nospan(Type {
			kind: TypeKind::Record(vec![
				("u", nospan(Type::anonymous(TypeKind::Float))),
				("v", nospan(Type::anonymous(TypeKind::Float))),
			]),
			alias: Some("uv"),
		})),
		("distance", nospan(Type::anonymous(TypeKind::Float))),
		("part", nospan(Type::anonymous(TypeKind::String))),
	]));

	/// Casts a directional ray from `origin` along `dir` against triangles of `surface`
	/// (optionally filtered to a single named `part`).
	/// Returns `(hit, position, normal, uv, distance, part)` for the closest hit within `max_dist`.
	register(
		env,
		"raycast",
		vec![
			Parameter { name: nospan("surface"), ty: nospan(Rc::<Surface>::expected_type()), default: None },
			Parameter { name: nospan("origin"), ty: nospan(vec3::expected_type()), default: None },
			Parameter { name: nospan("dir"), ty: nospan(vec3::expected_type()), default: None },
			Parameter { name: nospan("max_dist"), ty: nospan(Type::anonymous(TypeKind::Float)), default: Some(nospan(Expr::Float(1e6))) },
			Parameter { name: nospan("part"), ty: nospan(Type::anonymous(TypeKind::String)), default: Some(nospan(Expr::String("".to_string()))) },
		],
		raycast_ret.clone(),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let origin = args.get::<vec3>("origin")?.0;
			let dir = args.get::<vec3>("dir")?.0;
			let max_dist = args.get_or::<f32>("max_dist", 1e6)?;
			let part = args.get_or::<String>("part", String::new())?;
			let part_filter = if part.is_empty() { None } else { Some(part.as_str()) };
			Ok(hit_to_value(Surface::raycast_rc_filtered(&surface, origin, dir, max_dist, part_filter), max_dist))
		},
	);

	/// Casts a directional ray from `origin` along `dir` against triangles of `surface`
	/// (optionally filtered to a single named `part`).
	/// Returns all hits within `max_dist`, sorted by increasing `distance`.
	register(
		env,
		"raycast_all",
		vec![
			Parameter { name: nospan("surface"), ty: nospan(Rc::<Surface>::expected_type()), default: None },
			Parameter { name: nospan("origin"), ty: nospan(vec3::expected_type()), default: None },
			Parameter { name: nospan("dir"), ty: nospan(vec3::expected_type()), default: None },
			Parameter { name: nospan("max_dist"), ty: nospan(Type::anonymous(TypeKind::Float)), default: Some(nospan(Expr::Float(1e6))) },
			Parameter { name: nospan("part"), ty: nospan(Type::anonymous(TypeKind::String)), default: Some(nospan(Expr::String("".to_string()))) },
		],
		Type::anonymous(TypeKind::List(Box::new(nospan(raycast_ret.clone())))),
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let origin = args.get::<vec3>("origin")?.0;
			let dir = args.get::<vec3>("dir")?.0;
			let max_dist = args.get_or::<f32>("max_dist", 1e6)?;
			let part = args.get_or::<String>("part", String::new())?;
			let part_filter = if part.is_empty() { None } else { Some(part.as_str()) };
			let hits = surface.raycast_all(origin, dir, max_dist, part_filter)
				.into_iter()
				.map(|h| hit_to_value(Some(h), max_dist))
				.collect();
			Ok(Value::List(Rc::new(hits)))
		},
	);

	/// Finds the closest point on `surface` to `point` within `max_dist`
	/// (optionally filtered to a single named `part`).
	/// Returns `(hit, position, normal, uv, distance, part)`.
	register(
		env,
		"closest_point",
		vec![
			Parameter { name: nospan("surface"), ty: nospan(Rc::<Surface>::expected_type()), default: None },
			Parameter { name: nospan("point"), ty: nospan(vec3::expected_type()), default: None },
			Parameter { name: nospan("max_dist"), ty: nospan(Type::anonymous(TypeKind::Float)), default: Some(nospan(Expr::Float(1e6))) },
			Parameter { name: nospan("part"), ty: nospan(Type::anonymous(TypeKind::String)), default: Some(nospan(Expr::String("".to_string()))) },
		],
		raycast_ret,
		|_, args: &mut Args| {
			let surface = args.get::<Rc<Surface>>("surface")?;
			let point = args.get::<vec3>("point")?.0;
			let max_dist = args.get_or::<f32>("max_dist", 1e6)?;
			let part = args.get_or::<String>("part", String::new())?;
			let part_filter = if part.is_empty() { None } else { Some(part.as_str()) };
			Ok(hit_to_value(surface.closest_point(point, max_dist, part_filter), max_dist))
		},
	);

	/// Parses a JSON file into ulam records, lists, numbers, strings, and booleans (`null` becomes `false`).
	register(
		env,
		"read_json",
		vec![Parameter { name: nospan("path"), ty: nospan(Type::anonymous(TypeKind::String)), default: None }],
		Type::anonymous(TypeKind::Any),
		|_, args: &mut Args| {
			let span = args.call_span;
			let path = args.get::<String>("path")?;
			let content = fs::read_to_string(&path)
				.map_err(|e| TypeError::IoError { message: format!("read_json failed for '{path}': {e}"), span })?;
			let mut parser = JsonParser::new(&content);
			let value = parser.parse_value()
				.map_err(|e| TypeError::IoError { message: format!("read_json parse error in '{path}': {e}"), span })?;
			Ok(value)
		},
	);

	/// Serializes any ulam value to a JSON file for intermediate inspection or second-pass loading.
	register(
		env,
		"write_json",
		vec![
			Parameter { name: nospan("path"), ty: nospan(Type::anonymous(TypeKind::String)), default: None },
			Parameter { name: nospan("value"), ty: nospan(Type::anonymous(TypeKind::Any)), default: None },
		],
		Type::anonymous(TypeKind::String),
		|_, args: &mut Args| {
			let span = args.call_span;
			let path = args.get::<String>("path")?;
			let value = args.get::<Value<'t>>("value")?;
			let mut out = String::new();
			value_to_json(&value, &mut out, 0);
			out.push('\n');
			fs::write(&path, out)
				.map_err(|e| TypeError::IoError { message: format!("write_json failed for '{path}': {e}"), span })?;
			Ok(Value::String(path))
		},
	);

	/// Loads a PNG image from disk into a `Texture` (sRGB `rgb` and optional linear `alpha`).
	register(
		env,
		"load_image",
		vec![Parameter { name: nospan("path"), ty: nospan(Type::anonymous(TypeKind::String)), default: None }],
		Type::anonymous(TypeKind::Texture),
		|_, args: &mut Args| {
			let span = args.call_span;
			let path = args.get::<String>("path")?;
			let img = image::open(&path)
				.map_err(|e| TypeError::IoError { message: format!("load_image failed for '{path}': {e}"), span })?;
			let rgba = img.to_rgba8();
			let (width, height) = rgba.dimensions();
			let n_px = (width * height) as usize;
			let mut rgb = Vec::with_capacity(n_px * 3);
			let mut alpha = Vec::with_capacity(n_px);
			let mut has_alpha = false;
			for p in rgba.pixels() {
				rgb.push(p[0]);
				rgb.push(p[1]);
				rgb.push(p[2]);
				alpha.push(p[3]);
				if p[3] < 255 {
					has_alpha = true;
				}
			}
			Ok(Value::Texture(Rc::new(TextureData {
				width,
				height,
				rgb: Some(rgb),
				alpha: if has_alpha { Some(alpha) } else { None },
				normal_rgb: None,
				metallic_roughness_rgb: None,
				biome_mask: None,
				occlusion: None,
				emissive_rgb: None,
			})))
		},
	);

	/// Returns `(width, height)` in pixels of a `Texture`.
	register(
		env,
		"texture_size",
		vec![Parameter { name: nospan("texture"), ty: nospan(Type::anonymous(TypeKind::Texture)), default: None }],
		Type::anonymous(TypeKind::Record(vec![
			("width", nospan(Type::anonymous(TypeKind::Integer))),
			("height", nospan(Type::anonymous(TypeKind::Integer))),
		])),
		|_, args: &mut Args| {
			let span = args.call_span;
			let tex = match args.get::<Value<'t>>("texture")? {
				Value::Texture(t) => t,
				other => {
					return Err(TypeError::IoError {
						message: format!("texture_size expects Texture, got {}", other.type_name()),
						span,
					});
				}
			};
			Ok(Value::Record(Rc::new(vec![
				("width", Value::Integer(tex.width as i64)),
				("height", Value::Integer(tex.height as i64)),
			])))
		},
	);

	/// Bilinearly samples a `Texture` at clamped normalized coordinates `(u, v)` (`u=0` left, `v=0` top).
	/// Returns `(r, g, b, a)` normalized to `[0, 1]`.
	register(
		env,
		"sample_texture",
		vec![
			Parameter { name: nospan("texture"), ty: nospan(Type::anonymous(TypeKind::Texture)), default: None },
			Parameter { name: nospan("u"), ty: nospan(Type::anonymous(TypeKind::Float)), default: None },
			Parameter { name: nospan("v"), ty: nospan(Type::anonymous(TypeKind::Float)), default: None },
		],
		Type::anonymous(TypeKind::Record(vec![
			("r", nospan(Type::anonymous(TypeKind::Float))),
			("g", nospan(Type::anonymous(TypeKind::Float))),
			("b", nospan(Type::anonymous(TypeKind::Float))),
			("a", nospan(Type::anonymous(TypeKind::Float))),
		])),
		|_, args: &mut Args| {
			let span = args.call_span;
			let tex = match args.get::<Value<'t>>("texture")? {
				Value::Texture(t) => t,
				other => {
					return Err(TypeError::IoError {
						message: format!("sample_texture expects Texture, got {}", other.type_name()),
						span,
					});
				}
			};
			let u = args.get::<f32>("u")?.clamp(0.0, 1.0);
			let v = args.get::<f32>("v")?.clamp(0.0, 1.0);
			let w = tex.width.max(1) as usize;
			let h = tex.height.max(1) as usize;
			let fx = u * (w.saturating_sub(1)) as f32;
			let fy = v * (h.saturating_sub(1)) as f32;
			let x0 = (fx.floor() as usize).min(w - 1);
			let y0 = (fy.floor() as usize).min(h - 1);
			let x1 = (x0 + 1).min(w - 1);
			let y1 = (y0 + 1).min(h - 1);
			let tx = fx - x0 as f32;
			let ty = fy - y0 as f32;
			let sample_rgb = |ch: usize| -> f32 {
				let Some(rgb) = tex.rgb.as_deref() else { return 0.0 };
				let p = |x: usize, y: usize| rgb[(y * w + x) * 3 + ch] as f32 / 255.0;
				let top = p(x0, y0) * (1.0 - tx) + p(x1, y0) * tx;
				let bot = p(x0, y1) * (1.0 - tx) + p(x1, y1) * tx;
				top * (1.0 - ty) + bot * ty
			};
			let sample_a = || -> f32 {
				let Some(alpha) = tex.alpha.as_deref() else { return 1.0 };
				let p = |x: usize, y: usize| alpha[y * w + x] as f32 / 255.0;
				let top = p(x0, y0) * (1.0 - tx) + p(x1, y0) * tx;
				let bot = p(x0, y1) * (1.0 - tx) + p(x1, y1) * tx;
				top * (1.0 - ty) + bot * ty
			};
			Ok(Value::Record(Rc::new(vec![
				("r", Value::Float(sample_rgb(0))),
				("g", Value::Float(sample_rgb(1))),
				("b", Value::Float(sample_rgb(2))),
				("a", Value::Float(sample_a())),
			])))
		},
	);

	/// Prints a concise summary of `value` (with optional `label`) to stderr and returns `value`
	/// unchanged for zero-friction instrumentation inside `|>` pipelines.
	register(
		env,
		"inspect",
		vec![
			Parameter { name: nospan("value"), ty: nospan(Type::anonymous(TypeKind::Any)), default: None },
			Parameter { name: nospan("label"), ty: nospan(Type::anonymous(TypeKind::String)), default: Some(nospan(Expr::String(String::new()))) },
		],
		Type::anonymous(TypeKind::Any),
		|_, args: &mut Args| {
			let value = args.get::<Value<'t>>("value")?;
			let label = args.get_or::<String>("label", String::new())?;
			if label.is_empty() {
				eprintln!("[inspect] {}", format_inspect(&value, 0));
			} else {
				eprintln!("[inspect {label}] {}", format_inspect(&value, 0));
			}
			Ok(value)
		},
	);
}

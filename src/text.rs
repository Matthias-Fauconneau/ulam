use std::{
	fs::File,
	io::{Read, Result},
	ops::Range,
	path::Path,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFile {
	pub id: String,
	pub start: usize,
	pub end: usize,
	pub content: String,
}

/// Maps concatenated module byte spans back to individual source files and local byte offsets.
#[derive(Debug, Clone, Default)]
pub struct SourceMap {
	files: Vec<SourceFile>,
	combined: String,
}

impl SourceMap {
	pub fn new() -> Self {
		Self::default()
	}

	pub fn push(&mut self, id: impl Into<String>, content: String) {
		if !self.combined.is_empty() && !self.combined.ends_with('\n') {
			self.combined.push('\n');
		}
		let start = self.combined.len();
		self.combined.push_str(&content);
		let end = self.combined.len();
		self.files.push(SourceFile {
			id: id.into(),
			start,
			end,
			content,
		});
	}

	pub fn combined(&self) -> &str {
		&self.combined
	}

	pub fn files(&self) -> &[SourceFile] {
		&self.files
	}

	pub fn sources(&self) -> impl Iterator<Item = (String, &str)> {
		self.files
			.iter()
			.map(|f| (f.id.clone(), f.content.as_str()))
	}

	/// Resolves a byte span in the concatenated source to `(file_id, local_byte_range)`.
	pub fn resolve(&self, span: Range<usize>) -> (String, Range<usize>) {
		let file = self
			.files
			.iter()
			.find(|f| span.start >= f.start && span.start < f.end)
			.or_else(|| self.files.iter().rfind(|f| span.start >= f.start && span.start <= f.end))
			.or_else(|| self.files.iter().rfind(|f| span.start >= f.start))
			.or_else(|| self.files.first());

		if let Some(file) = file {
			let local_start = span.start.saturating_sub(file.start).min(file.content.len());
			let local_end = span
				.end
				.saturating_sub(file.start)
				.min(file.content.len())
				.max(local_start);
			(file.id.clone(), local_start..local_end)
		} else {
			("<unknown>".to_string(), 0..0)
		}
	}
}

/// Inspects a byte slice for binary characteristics.
fn is_text_buffer(bytes: &[u8]) -> bool {
	// 1. Immediate rejection: presence of null bytes
	if bytes.contains(&0) {
		return false;
	}

	// 2. UTF-8 validation
	match std::str::from_utf8(bytes) {
		Ok(_) => true,
		Err(e) => {
			// If the only error is an incomplete sequence at the very end of our chunk,
			// it's still valid UTF-8 text cut off by buffer size.
			if e.valid_up_to() > 0 && e.error_len().is_none() {
				true
			} else {
				false
			}
		},
	}
}

/// Checks if a file appears to be plain UTF-8 text by inspecting the first chunk.
pub fn is_text_file<P: AsRef<Path>>(path: P) -> Result<bool> {
	let mut file = File::open(path)?;
	let mut buffer = [0u8; 4096];
	let bytes_read = file.read(&mut buffer)?;

	// An empty file can safely be considered text
	if bytes_read == 0 {
		return Ok(true);
	}

	Ok(is_text_buffer(&buffer[..bytes_read]))
}

use std::collections::HashSet;
use std::path::PathBuf;

fn parse_shebang_modules(first_line: &str) -> Option<Vec<&str>> {
	let rest = first_line.strip_prefix("#!")?.trim();
	let mut tokens = rest.split_whitespace();
	let first = tokens.next()?;
	let after_env = if Path::new(first).file_name().is_some_and(|name| name == "env") {
		let next = tokens.next()?;
		if next == "-S" { tokens.next()? } else { next }
	} else {
		first
	};
	if !Path::new(after_env).file_name().is_some_and(|name| name == "ulam") {
		return None;
	}
	let modules: Vec<&str> = tokens.collect();
	if modules.is_empty() { None } else { Some(modules) }
}

/// Rewrites matching module tokens in an `ulam` first-line `#!` shebang,
/// preserving whitespace and line endings. Non-ulam shebangs are unchanged.
pub fn rename_shebang_module_reference(source: &str, old_name: &str, new_name: &str) -> String {
	let Some(old_file_name) = Path::new(old_name.trim()).file_name().and_then(|name| name.to_str()) else {
		return source.to_string();
	};
	let Some(new_file_name) = Path::new(new_name.trim()).file_name().and_then(|name| name.to_str()) else {
		return source.to_string();
	};
	if old_file_name == new_file_name {
		return source.to_string();
	}

	let line_end = source
		.find('\n')
		.map(|index| {
			if index > 0 && source.as_bytes()[index - 1] == b'\r' { index - 1 } else { index }
		})
		.unwrap_or(source.len());
	let first_line = &source[..line_end];
	if parse_shebang_modules(first_line).is_none() {
		return source.to_string();
	}

	let mut rewritten = String::with_capacity(first_line.len());
	let mut token_start = None;
	for (index, ch) in first_line.char_indices() {
		if ch.is_whitespace() {
			if let Some(start) = token_start.take() {
				rewrite_shebang_token(&mut rewritten, &first_line[start..index], old_file_name, new_file_name);
			}
			rewritten.push(ch);
		} else if token_start.is_none() {
			token_start = Some(index);
		}
	}
	if let Some(start) = token_start {
		rewrite_shebang_token(&mut rewritten, &first_line[start..], old_file_name, new_file_name);
	}

	if rewritten == first_line {
		return source.to_string();
	}
	rewritten.push_str(&source[line_end..]);
	rewritten
}

fn rewrite_shebang_token(output: &mut String, token: &str, old_file_name: &str, new_file_name: &str) {
	let path = Path::new(token);
	if path.file_name().and_then(|name| name.to_str()) != Some(old_file_name) {
		output.push_str(token);
		return;
	}
	match path.parent() {
		Some(parent) if !parent.as_os_str().is_empty() => {
			output.push_str(&parent.join(new_file_name).to_string_lossy());
		},
		_ => output.push_str(new_file_name),
	}
}

pub fn expand_shebang_dependencies(path: &Path) -> std::result::Result<Vec<PathBuf>, String> {
	let display = path.to_string_lossy();
	match is_text_file(path) {
		Ok(true) => {},
		Ok(false) => {
			return Err(format!(
				"Error: '{}' appears to be a binary file, expected UTF-8 text source.",
				display
			));
		},
		Err(err) => {
			return Err(format!("Error: Failed to read '{}': {}", display, err));
		},
	}

	let code = std::fs::read_to_string(path)
		.map_err(|err| format!("Error: Failed to read '{}': {}", display, err))?;
	let Some(first_line) = code.lines().next() else {
		return Ok(vec![path.to_path_buf()]);
	};
	let Some(modules) = parse_shebang_modules(first_line) else {
		return Ok(vec![path.to_path_buf()]);
	};

	let base_dir = path.parent().filter(|p| !p.as_os_str().is_empty());
	let mut resolved: Vec<PathBuf> = modules
		.into_iter()
		.map(|module| match base_dir {
			Some(dir) => dir.join(module),
			None => PathBuf::from(module),
		})
		.collect();

	let canonical_self = std::fs::canonicalize(path).ok();
	let has_self = resolved.iter().any(|candidate| {
		if let Some(ref self_canon) = canonical_self {
			std::fs::canonicalize(candidate).ok().as_ref() == Some(self_canon)
		} else {
			candidate == path
		}
	});
	if !has_self {
		resolved.push(path.to_path_buf());
	}

	Ok(resolved)
}

pub fn resolve_input_paths(paths: &[PathBuf]) -> std::result::Result<Vec<PathBuf>, String> {
	if paths.len() == 1 {
		return expand_shebang_dependencies(&paths[0]);
	}

	let fallback_dir = paths
		.last()
		.and_then(|p| p.parent())
		.filter(|p| !p.as_os_str().is_empty());

	let mut seen_canonical: HashSet<PathBuf> = HashSet::new();
	let mut resolved = Vec::with_capacity(paths.len());
	for path in paths {
		let candidate = if path.exists() {
			path.clone()
		} else if path.is_relative() {
			match fallback_dir.map(|dir| dir.join(path)) {
				Some(joined) if joined.exists() => joined,
				_ => path.clone(),
			}
		} else {
			path.clone()
		};

		if let Ok(canon) = std::fs::canonicalize(&candidate) {
			if !seen_canonical.insert(canon) {
				continue;
			}
		}
		resolved.push(candidate);
	}

	Ok(resolved)
}

pub fn load_modules(paths: &[PathBuf]) -> std::result::Result<SourceMap, String> {
	let mut source_map = SourceMap::new();
	for path in paths {
		let display = path.to_string_lossy();
		match is_text_file(path) {
			Ok(true) => {},
			Ok(false) => {
				return Err(format!(
					"Error: '{}' appears to be a binary file, expected UTF-8 text source.",
					display
				));
			},
			Err(err) => {
				return Err(format!("Error: Failed to read '{}': {}", display, err));
			},
		}

		let code = std::fs::read_to_string(path)
			.map_err(|err| format!("Error: Failed to read '{}': {}", display, err))?;

		source_map.push(display.into_owned(), code);
	}
	Ok(source_map)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn test_source_map_resolve_across_modules() {
		let mut map = SourceMap::new();
		map.push("a.ulam", "fn a() -> int = 1".to_string()); // 0..17, '\n' at 17
		map.push("b.ulam", "fn b() -> int = a()".to_string()); // 18..37

		assert_eq!(map.resolve(3..4), ("a.ulam".to_string(), 3..4));
		assert_eq!(map.resolve(18..20), ("b.ulam".to_string(), 0..2));
		assert_eq!(map.resolve(34..37), ("b.ulam".to_string(), 16..19));
		// Span crossing module boundary clamps to the starting module
		assert_eq!(map.resolve(0..37), ("a.ulam".to_string(), 0..17));
		// EOF of last module
		assert_eq!(map.resolve(37..37), ("b.ulam".to_string(), 19..19));
	}

	#[test]
	fn test_source_map_resolve_with_empty_first_module() {
		let mut map = SourceMap::new();
		map.push("empty.ulam", String::new()); // 0..0
		map.push("main.ulam", "fn main() = 1".to_string()); // 0..13

		assert_eq!(map.resolve(0..2), ("main.ulam".to_string(), 0..2));
		assert_eq!(map.resolve(13..13), ("main.ulam".to_string(), 13..13));
	}

	#[test]
	fn test_rename_shebang_module_reference() {
		let source = "#!/usr/bin/env -S ulam common.ulam old_model.ulam\nfn main() {}\n";
		assert_eq!(
			rename_shebang_module_reference(source, "old_model.ulam", "new_model.ulam"),
			"#!/usr/bin/env -S ulam common.ulam new_model.ulam\nfn main() {}\n"
		);

		let spaced = concat!(
			"#!/usr/bin/env -S ulam  common.ulam   subdir/old_model.ulam ",
			"old_model.ulam\r\nfn main() {}\r\n"
		);
		assert_eq!(
			rename_shebang_module_reference(spaced, "/tmp/old_model.ulam", "new_model.ulam"),
			concat!(
				"#!/usr/bin/env -S ulam  common.ulam   subdir/new_model.ulam ",
				"new_model.ulam\r\nfn main() {}\r\n"
			)
		);

		assert_eq!(rename_shebang_module_reference(source, "other.ulam", "new.ulam"), source);
		assert_eq!(
			rename_shebang_module_reference("#!/bin/sh\nold_model.ulam\n", "old_model.ulam", "new.ulam"),
			"#!/bin/sh\nold_model.ulam\n"
		);
		assert_eq!(
			rename_shebang_module_reference("// no shebang\nold_model.ulam\n", "old_model.ulam", "new.ulam"),
			"// no shebang\nold_model.ulam\n"
		);
	}
}

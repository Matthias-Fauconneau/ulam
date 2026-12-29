use std::{ops::Range, sync::OnceLock};
use syntect::{
	easy::HighlightLines,
	highlighting::ThemeSet,
	parsing::{SyntaxDefinition, SyntaxSet, SyntaxSetBuilder},
	util::LinesWithEndings,
};

const ULAM_SUBLIME_SYNTAX: &str = include_str!("../editors/sublime-ulam/ulam.sublime-syntax");

/// A syntax-highlighted byte range into the original source string with its RGB foreground color.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HighlightSpan {
	pub range: Range<usize>,
	pub color: [u8; 3],
}

fn ulam_syntax_set() -> &'static SyntaxSet {
	static SYNTAX_SET: OnceLock<SyntaxSet> = OnceLock::new();
	SYNTAX_SET.get_or_init(|| {
		let def = SyntaxDefinition::load_from_str(ULAM_SUBLIME_SYNTAX, true, None)
			.expect("embedded Ulam.sublime-syntax must be valid");
		let mut builder = SyntaxSetBuilder::new();
		builder.add(def);
		builder.build()
	})
}

fn default_theme_set() -> &'static ThemeSet {
	static THEME_SET: OnceLock<ThemeSet> = OnceLock::new();
	THEME_SET.get_or_init(ThemeSet::load_defaults)
}

/// Highlights Ulam source code as flat byte-range [`HighlightSpan`] values with zero per-token string allocations.
pub fn highlight_to_spans(source: &str) -> Vec<HighlightSpan> {
	let ss = ulam_syntax_set();
	let syntax = ss
		.find_syntax_by_extension("ulam")
		.expect("Ulam syntax must be registered");
	let theme = &default_theme_set().themes["base16-ocean.dark"];
	let mut highlighter = HighlightLines::new(syntax, theme);
	let mut spans = Vec::new();
	let mut byte_offset = 0usize;

	for line in LinesWithEndings::from(source) {
		let ranges = highlighter
			.highlight_line(line, ss)
			.expect("syntect highlight_line should not fail");
		for (style, text) in ranges {
			let len = text.len();
			let trimmed_len = text.trim_end_matches(&['\r', '\n'][..]).len();
			if trimmed_len > 0 {
				let c = style.foreground;
				spans.push(HighlightSpan {
					range: byte_offset..(byte_offset + trimmed_len),
					color: [c.r, c.g, c.b],
				});
			}
			byte_offset += len;
		}
	}
	spans
}

/// Highlights Ulam source code as 24-bit ANSI escape sequences.
pub fn highlight_to_ansi(source: &str) -> String {
	use std::fmt::Write as _;

	let spans = highlight_to_spans(source);
	let mut out = String::with_capacity(source.len() * 2);
	let mut cursor = 0usize;
	for span in spans {
		if span.range.start > cursor {
			out.push_str(&source[cursor..span.range.start]);
		}
		let [r, g, b] = span.color;
		let _ = write!(out, "\x1b[38;2;{r};{g};{b}m{}", &source[span.range.clone()]);
		cursor = span.range.end;
	}
	if cursor < source.len() {
		out.push_str(&source[cursor..]);
	}
	out.push_str("\x1b[0m");
	out
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn loads_embedded_ulam_syntax_and_highlights() {
		let sample = "#!/usr/bin/env ulam common.ulam example.ulam\n// comment\ntype Vec3 = (x: float, y: float, z: float);\nfn main() -> Surface { combine([]) }\n";
		let spans = highlight_to_spans(sample);
		assert!(!spans.is_empty());
		for span in &spans {
			assert!(span.range.end <= sample.len());
			assert!(sample.is_char_boundary(span.range.start));
			assert!(sample.is_char_boundary(span.range.end));
		}
		let highlighted = highlight_to_ansi(sample);
		assert!(highlighted.contains("\x1b[38;2;"), "expected 24-bit ANSI escapes");
		assert!(highlighted.ends_with("\x1b[0m"));
		assert!(highlighted.contains("Vec3"));
		assert!(highlighted.contains("combine"));
	}
}

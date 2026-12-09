use std::sync::OnceLock;
use syntect::{
	easy::HighlightLines,
	highlighting::ThemeSet,
	parsing::{SyntaxDefinition, SyntaxSet, SyntaxSetBuilder},
	util::{LinesWithEndings, as_24_bit_terminal_escaped},
};

const ULAM_SUBLIME_SYNTAX: &str = include_str!("../editors/sublime-ulam/ulam.sublime-syntax");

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

/// Highlights Ulam source code as 24-bit ANSI escape sequences using `syntect`.
pub fn highlight_to_ansi(source: &str) -> String {
	let ss = ulam_syntax_set();
	let syntax = ss
		.find_syntax_by_extension("ulam")
		.expect("Ulam syntax must be registered");
	let theme = &default_theme_set().themes["base16-ocean.dark"];
	let mut highlighter = HighlightLines::new(syntax, theme);
	let mut out = String::with_capacity(source.len() * 2);

	for line in LinesWithEndings::from(source) {
		let ranges = highlighter
			.highlight_line(line, ss)
			.expect("syntect highlight_line should not fail");
		out.push_str(&as_24_bit_terminal_escaped(&ranges, false));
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
		let highlighted = highlight_to_ansi(sample);
		assert!(highlighted.contains("\x1b[38;2;"), "expected 24-bit ANSI escapes");
		assert!(highlighted.ends_with("\x1b[0m"));
		assert!(highlighted.contains("Vec3"));
		assert!(highlighted.contains("combine"));
	}
}

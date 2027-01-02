use ariadne::{Color, Label, Report, ReportKind, sources};
use crate::text::SourceMap;
use super::{
	span::{Span, Spanned},
	Type, TypeKind, UnaryOp, BinaryOp, Value,
};

pub type Result<'t, T = Value<'t>> = std::result::Result<T, TypeError<'t>>;

pub fn find_similar<'a>(target: &str, candidates: &[&'a str]) -> Option<&'a str> {
	let target_len = target.len();

	// Don't offer typo suggestions for 1- or 2-letter variables
	let max_dist = match target_len {
		0..=2 => return None,
		3..=5 => 1,
		6..=9 => 2,
		_ => 3,
	};

	candidates
		.into_iter()
		.filter(|cand| {
			// Fast length pre-filter before running the matrix
			cand.len().abs_diff(target_len) <= max_dist
		})
		.map(|cand| (cand, strsim::damerau_levenshtein(target, cand)))
		.filter(|&(_, dist)| dist <= max_dist)
		.min_by_key(|&(_, dist)| dist)
		.map(|(cand, _)| &**cand)
}

#[derive(Clone, Debug, PartialEq)]
pub enum TypeError<'t> {
	// --- Core Type Equivalence & Unification ---
	Mismatch {
		expected: Spanned<Type<'t>>,
		actual: Spanned<Type<'t>>,
	},

	// --- Scoping ---
	UndefinedVariable {
		name: &'t str,
		span: Span,
		similar: Option<&'t str>,
		available: Vec<&'t str>,
	},

	// --- Type Alias Lowering & Resolution ---
	UnresolvedAlias {
		alias: &'t str,
		span: Span,
		//similar: Option<&'t str>,
	},
	DuplicateAlias {
		alias: &'t str,
		first_span: Span,
		duplicate_span: Span,
	},
	CyclicAlias {
		alias: &'t str,
		span: Span,
		cycle_path: Vec<&'t str>, //Vec<(&'t str, Span)>,
	},

	// --- Records & Structural Product Types ---
	MissingField {
		field_name: &'t str,
		available: Vec<&'t str>,
		similar: Option<&'t str>,
		base_span: Span,
		field_span: Span,
	},
	/*UnexpectedField {
		field_name: &'t str,
		expected_fields: Vec<&'t str>,
		field_span: Span,
		base_span: Span,
	},*/
	NotARecord {
		actual_type: Spanned<Type<'t>>,
		access_span: Span,
	},

	// --- Callables & Function Application ---
	NotCallable {
		actual_type: Spanned<Type<'t>>,
		call_span: Span,
	},
	/// E0105: Call site supplied too few or too many positional arguments.
	ArityMismatch {
		/// Call site span where arguments were provided.
		call_span: Span,
		/// Minimum number of arguments required (parameters without default values).
		min_expected: usize,
		/// Maximum number of arguments accepted (total parameters declared).
		max_expected: usize,
		/// Actual number of positional arguments provided.
		actual: usize,
		/// Span of the function definition or callee parameter signature (if available).
		fn_span: Option<Span>,
		/// Formatted callable signature for diagnostics.
		signature: String,
	},
	MissingArgument {
		/// Name of the missing parameter.
		name: &'t str,
		/// Expected type of the missing parameter.
		expected_type: Type<'t>,
		/// Declaration span of the missing parameter in the function signature.
		param_span: Span,
		/// Call-site span where arguments were provided.
		call_span: Span,
		/// Span of the function definition or callee identifier (optional context).
		fn_span: Option<Span>,
		/// Formatted callable signature for diagnostics.
		signature: String,
	},
	UnexpectedArgument {
		/// `Some(name)` if passed as a named argument (`foo = val`), `None` if positional.
		name: Option<&'t str>,
		/// Token span of the unexpected argument (the identifier for named, or expression for positional).
		span: Span,
		/// List of valid parameter names declared on the callee.
		available: Vec<&'t str>,
		/// Best Damerau-Levenshtein match if within threshold.
		similar: Option<&'t str>,
		/// Total count of expected parameters (for positional arity reporting).
		expected_count: usize,
		/// Actual positional index attempted
		actual_position: Option<usize>,
		/// Formatted callable signature for diagnostics.
		signature: String,
	},
	DuplicateArgument {
		parameter_name: &'t str,
		first_span: Span,
		duplicate_span: Span,
		/// Formatted callable signature for diagnostics.
		signature: String,
	},
	PositionalAfterNamedArgument {
		/// Span of the invalid positional argument.
		positional_span: Span,
		/// Span of the preceding named argument that forced keyword mode.
		named_span: Span,
		/// Optional name of the preceding argument for clear error prose.
		named_name: &'t str,
		/// Formatted callable signature for diagnostics.
		signature: String,
	},
	/// E0106: A named argument was passed that does not match any declared parameter.
	UnexpectedNamedArgument {
		/// Identifier token of the unknown argument name.
		name: Spanned<&'t str>,
		/// All valid parameter names declared on the callee.
		available: Vec<&'t str>,
		/// Best Damerau-Levenshtein match within distance threshold.
		similar: Option<&'t str>,
		/// Definition span of the callee/parameter list (if available).
		fn_span: Option<Span>,
		/// Formatted callable signature for diagnostics.
		signature: String,
	},
	/*/// E0107: Too many positional arguments passed.
	TooManyArguments {
		/// Number of positional parameters declared by the callee.
		expected: usize,
		/// Total number of positional arguments passed.
		actual: usize,
		/// Call site envelope span.
		call_span: Span,
		/// Specific span(s) of the extraneous argument(s).
		surplus_spans: Vec<Span>,
		/// Callee declaration span (if known).
		fn_span: Option<Span>,
	},*/

	// --- Operators ---
	InvalidUnaryOp {
		op: UnaryOp,
		operand_type: Spanned<Type<'t>>,
		span: Span,
	},
	InvalidBinaryOp {
		op: BinaryOp,
		lhs: Spanned<Type<'t>>,
		rhs: Spanned<Type<'t>>,
		span: Span,
	},
	/// Pipe-map `|>>` applied to a non-collection / non-iterable base.
	NotIterable {
		actual_type: Spanned<Type<'t>>,
		span: Span,
		op_span: Span,
	},
	/// Target expression is not indexable.
	NotIndexable {
		base_type: Spanned<Type<'t>>,
		base_span: Span,
		index_span: Span,
	},
	IndexOutOfBounds {
		index: i64,
		len: usize,
		index_span: Span,
		collection_span: Span,
	},
	/// A shader/generator callback passed to a hot builtin (`bake`, `sdf_mesh`,
	/// `bandmesh`, `texture`) failed to JIT-compile.
	JitCompileError {
		context: &'static str,
		reason: String,
		span: Span,
	},
	/// An I/O or file-parsing builtin (`read_json`, `write_json`, `load_image`) failed.
	IoError {
		message: String,
		span: Span,
	},
	/*// --- Math ---
	DivisionByZero {
		span: Span,
	},
	// --- Geometry ---
	DegenerateSpline {
		point_count: usize,
		span: Span,
	},*/
}

impl<'t> Type<'t> {
	/// Formats the alias alongside its expanded structural kind.
	/// Example: `Vertex (i.e. (position: Point, color: Color))`
	pub fn display_expanded(&self) -> String {
		match self.alias {
			Some(alias) if !matches!(self.kind, TypeKind::Unresolved) => {
				format!("{alias} (i.e. `{}`)", self.kind)
			},
			Some(alias) => alias.to_string(),
			None => self.kind.to_string(),
		}
	}
}

fn with_signature(message: String, signature: &str) -> String {
	if signature.is_empty() {
		message
	} else {
		format!("{message} (signature: {signature})")
	}
}

impl<'t> TypeError<'t> {
	/// Returns the primary source span associated with this error.
	pub fn primary_span(&self) -> Span {
		match self {
			TypeError::Mismatch { actual, .. } => actual.span,
			TypeError::UndefinedVariable { span, .. } => *span,
			TypeError::UnresolvedAlias { span, .. } => *span,
			TypeError::DuplicateAlias { duplicate_span, .. } => *duplicate_span,
			TypeError::CyclicAlias { span, .. } => *span,
			TypeError::MissingField { field_span, .. } => *field_span,
			TypeError::NotARecord { access_span, .. } => *access_span,
			TypeError::NotCallable { call_span, .. } => *call_span,
			TypeError::ArityMismatch { call_span, .. } => *call_span,
			TypeError::MissingArgument { call_span, .. } => *call_span,
			TypeError::UnexpectedArgument { span, .. } => *span,
			TypeError::DuplicateArgument { duplicate_span, .. } => *duplicate_span,
			TypeError::PositionalAfterNamedArgument { positional_span, .. } => *positional_span,
			TypeError::UnexpectedNamedArgument { name, .. } => name.span,
			TypeError::InvalidUnaryOp { span, .. } => *span,
			TypeError::InvalidBinaryOp { span, .. } => *span,
			TypeError::NotIterable { span, .. } => *span,
			TypeError::NotIndexable { index_span, .. } => *index_span,
			TypeError::IndexOutOfBounds { index_span, .. } => *index_span,
			TypeError::JitCompileError { span, .. } => *span,
			TypeError::IoError { span, .. } => *span,
		}
	}

	/// Returns a concise, single-line human-readable error message.
	pub fn summary(&self) -> String {
		match self {
			TypeError::Mismatch { expected, actual } => {
				format!(
					"Type mismatch: expected `{}`, found `{}`",
					expected.inner, actual.inner
				)
			}
			TypeError::UndefinedVariable { name, similar, .. } => {
				if let Some(suggestion) = similar {
					format!("Undefined variable `{name}` (did you mean `{suggestion}`?)")
				} else {
					format!("Undefined variable `{name}`")
				}
			}
			TypeError::UnresolvedAlias { alias, .. } => format!("Unresolved type alias `{alias}`"),
			TypeError::DuplicateAlias { alias, .. } => format!("Duplicate type alias `{alias}`"),
			TypeError::CyclicAlias { alias, cycle_path, .. } => {
				format!("Cyclic type alias `{alias}`: {}", cycle_path.join(" -> "))
			}
			TypeError::MissingField {
				field_name, similar, ..
			} => {
				if let Some(suggestion) = similar {
					format!("Missing field `{field_name}` (did you mean `{suggestion}`?)")
				} else {
					format!("Missing field `{field_name}`")
				}
			}
			TypeError::NotARecord { actual_type, .. } => {
				format!("Expected a record, found `{}`", actual_type.inner)
			}
			TypeError::NotCallable { actual_type, .. } => {
				format!("Value of type `{}` is not callable", actual_type.inner)
			}
			TypeError::ArityMismatch {
				min_expected,
				max_expected,
				actual,
				signature,
				..
			} => {
				let message = if min_expected == max_expected {
					format!("Expected {min_expected} argument(s), got {actual}")
				} else {
					format!("Expected {min_expected}..={max_expected} argument(s), got {actual}")
				};
				with_signature(message, signature)
			}
			TypeError::MissingArgument {
				name,
				expected_type,
				signature,
				..
			} => with_signature(
				format!("Missing required argument `{name}: {expected_type}`"),
				signature,
			),
			TypeError::UnexpectedArgument {
				name,
				similar,
				signature,
				..
			} => {
				let message = match (name, similar) {
					(Some(arg), Some(suggestion)) => {
						format!("Unexpected argument `{arg}` (did you mean `{suggestion}`?)")
					},
					(Some(arg), None) => format!("Unexpected argument `{arg}`"),
					(None, _) => "Unexpected positional argument".to_string(),
				};
				with_signature(message, signature)
			},
			TypeError::DuplicateArgument {
				parameter_name,
				signature,
				..
			} => with_signature(format!("Duplicate argument `{parameter_name}`"), signature),
			TypeError::PositionalAfterNamedArgument {
				named_name,
				signature,
				..
			} => with_signature(
				format!("Positional argument after named argument `{named_name}`"),
				signature,
			),
			TypeError::UnexpectedNamedArgument {
				name,
				similar,
				signature,
				..
			} => {
				let message = if let Some(suggestion) = similar {
					format!("Unknown argument `{}` (did you mean `{suggestion}`?)", name.inner)
				} else {
					format!("Unknown argument `{}`", name.inner)
				};
				with_signature(message, signature)
			}
			TypeError::InvalidUnaryOp {
				op, operand_type, ..
			} => format!("Cannot apply `{op:?}` to `{}`", operand_type.inner),
			TypeError::InvalidBinaryOp { op, lhs, rhs, .. } => {
				format!("Cannot apply `{op:?}` to `{}` and `{}`", lhs.inner, rhs.inner)
			}
			TypeError::NotIterable { actual_type, .. } => {
				format!("Value of type `{}` is not iterable", actual_type.inner)
			}
			TypeError::NotIndexable { base_type, .. } => {
				format!("Value of type `{}` is not indexable", base_type.inner)
			}
			TypeError::IndexOutOfBounds { index, len, .. } => {
				format!("Index {index} out of bounds for length {len}")
			}
			TypeError::JitCompileError {
				context, reason, ..
			} => format!("Shader callback in `{context}` failed to JIT-compile: {reason}"),
			TypeError::IoError { message, .. } => message.clone(),
		}
	}

	/// Formats this error as `file:line:col: message` (plus the offending source line).
	pub fn format_diagnostic(&self, source_map: &SourceMap) -> String {
		let span = self.primary_span();
		let (file_name, local_range) = source_map.resolve(span.into_range());
		let file_content = source_map
			.files()
			.iter()
			.find(|file| file.id == file_name)
			.map(|file| file.content.as_str())
			.unwrap_or("");
		let byte_offset = local_range.start.min(file_content.len());
		let prefix = &file_content[..byte_offset];
		let line_number = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
		let column_number = prefix
			.rfind('\n')
			.map_or(byte_offset + 1, |idx| byte_offset - idx);
		let line_text = file_content
			.lines()
			.nth(line_number.saturating_sub(1))
			.unwrap_or("")
			.trim_end();
		let message = self.summary();
		if line_text.is_empty() {
			format!("{file_name}:{line_number}:{column_number}: {message}")
		} else {
			format!("{file_name}:{line_number}:{column_number}: {message}\n  {line_text}")
		}
	}

	pub fn emit(&self, source_map: &SourceMap) {
		macro_rules! loc {
			($span:expr) => {
				source_map.resolve($span.into_range())
			};
		}
		let report = match self {
			TypeError::Mismatch { expected, actual } => {
				let Spanned {
					inner: exp_ty,
					span: exp_span,
				} = expected;
				let Spanned {
					inner: act_ty,
					span: act_span,
				} = actual;

				let mut builder = Report::build(ReportKind::Error, loc!(act_span))
					.with_code("E0101")
					.with_message(format!("Type mismatch: expected `{exp_ty}`, found `{act_ty}`"))
					.with_label(
						Label::new(loc!(act_span))
							.with_message(format!("this expression has type `{act_ty}`"))
							.with_color(Color::Red),
					)
					.with_label(
						Label::new(loc!(exp_span))
							.with_message(format!("expected `{exp_ty}` due to this constraint"))
							.with_color(Color::Cyan),
					);

				if exp_ty.alias.is_some() || act_ty.alias.is_some() {
					builder.set_note(format!(
						"Expected: {}\nFound:    {}",
						exp_ty.display_expanded(),
						act_ty.display_expanded()
					));
				}

				builder.finish()
			},

			TypeError::MissingField {
				field_name,
				available,
				similar,
				base_span,
				field_span,
			} => {
				let mut builder = Report::build(ReportKind::Error, loc!(field_span))
					.with_code("E0106")
					.with_message(format!("Missing field `{field_name}` on record"))
					.with_label(
						Label::new(loc!(field_span))
							.with_message(format!("expected field `{field_name}`"))
							.with_color(Color::Red),
					)
					.with_label(
						Label::new(loc!(base_span))
							.with_message("record defined or evaluated here")
							.with_color(Color::Cyan),
					);

				if let Some(suggestion) = similar {
					builder.set_help(format!("A field with a similar name exists: `{suggestion}`"));
				}

				if !available.is_empty() {
					builder.set_note(format!("Available fields: {}", available.join(", ")));
				}

				builder.finish()
			},

			/*TypeError::UnexpectedField {
				field_name,
				expected_fields,
				field_span,
				base_span,
			} => {
				let mut builder = Report::build(ReportKind::Error, loc!(field_span))
					.with_code("E0107")
					.with_message(format!("Unexpected field `{field_name}` in record"))
					.with_label(
						Label::new(loc!(field_span))
							.with_message("not declared in target record schema")
							.with_color(Color::Red),
					)
					.with_label(
						Label::new(loc!(base_span))
							.with_message("target schema defined here")
							.with_color(Color::Cyan),
					);

				if !expected_fields.is_empty() {
					builder.set_note(format!("Allowed fields: {}", expected_fields.join(", ")));
				}

				builder.finish()
			},*/

			TypeError::NotARecord { actual_type, access_span } => {
				Report::build(ReportKind::Error, loc!(access_span))
					.with_code("E0108")
					.with_message(format!("Cannot access field on non-record type `{}`", actual_type.inner))
					.with_label(
						Label::new(loc!(access_span))
							.with_message(format!("expression has type `{}`", actual_type.inner))
							.with_color(Color::Red),
					)
					.finish()
			},

			TypeError::UnresolvedAlias { alias, span/*, similar*/ } => {
				let report = Report::build(ReportKind::Error, loc!(span))
					.with_code("E0105")
					.with_message(format!("Unresolved type alias `{alias}`"))
					.with_label(
						Label::new(loc!(span))
							.with_message("not found in this scope")
							.with_color(Color::Red),
					);

				/*if let Some(suggestion) = similar {
					builder.set_help(format!("Did you mean `{suggestion}`?"));
				}*/

				report.finish()
			},

			TypeError::DuplicateAlias {
				alias,
				first_span,
				duplicate_span,
			} => Report::build(ReportKind::Error, loc!(duplicate_span))
				.with_code("E0103")
				.with_message(format!("Duplicate type alias `{alias}`"))
				.with_label(
					Label::new(loc!(duplicate_span))
						.with_message("redefined here")
						.with_color(Color::Red),
				)
				.with_label(
					Label::new(loc!(first_span))
						.with_message("first defined here")
						.with_color(Color::Cyan),
				)
				.finish(),

			TypeError::CyclicAlias { alias, span, cycle_path } => {
				let cycle_str = cycle_path
					.iter()
					.map(|/*(name, _)*/ name| *name)
					.chain(std::iter::once(*alias))
					.collect::<Vec<_>>()
					.join(" -> ");

				let mut builder = Report::build(ReportKind::Error, loc!(span))
					.with_code("E0104")
					.with_message(format!("Cyclic dependency detected for type alias `{alias}`"))
					.with_note(format!("Cycle: {cycle_str}"));

				// Primary label on the culprit being resolved
				builder.add_label(
					Label::new(loc!(span))
						.with_message(format!("cycle closes here, forming loop: {cycle_str}"))
						.with_color(Color::Red),
				);

				/*// Contextual labels highlighting each link in the chain
				for (step_name, step_span) in cycle_path {
					builder.add_label(
						Label::new(loc!(step_span))
							.with_message(format!("references `{step_name}`"))
							.with_color(Color::Yellow),
					);
				}*/

				builder.finish()
			},

			TypeError::UndefinedVariable {
				name,
				span,
				similar,
				available,
			} => {
				let mut report = Report::build(ReportKind::Error, loc!(span))
					.with_code("E0112")
					.with_message(format!("Cannot find value `{name}` in this scope"))
					.with_label(
						Label::new(loc!(span))
							.with_message("not found in scope")
							.with_color(Color::Red),
					);

				if let Some(suggestion) = similar {
					report.set_help(format!("A local variable with a similar name exists: `{suggestion}`"));
				} else if !available.is_empty() {
					let sample = if available.len() > 6 {
						format!("{}, ...", available[..6].join(", "))
					} else {
						available.join(", ")
					};
					report.set_note(format!("Available in current scope: [{sample}]"));
				}

				report.finish()
			},

			TypeError::NotCallable { actual_type, call_span } => Report::build(ReportKind::Error, loc!(call_span))
				.with_code("E0111")
				.with_message(format!("Cannot call non-function type `{}`", actual_type.inner))
				.with_label(
					Label::new(loc!(call_span))
						.with_message(format!("expression has type `{}`", actual_type.inner))
						.with_color(Color::Red),
				)
				.finish(),

			TypeError::ArityMismatch {
				call_span,
				min_expected,
				max_expected,
				actual,
				fn_span,
				signature,
			} => {
				let mut report = Report::build(ReportKind::Error, loc!(call_span)).with_code("E0105");

				let expected_str = if min_expected == max_expected {
					format!("{min_expected}")
				} else {
					format!("{min_expected} to {max_expected}")
				};

				report.set_message(format!(
					"Function expected {expected_str} argument{}, but found {actual}",
					if *max_expected == 1 { "" } else { "s" }
				));
				if !signature.is_empty() {
					report.set_note(format!("Signature: {signature}"));
				}

				report.add_label(
					Label::new(loc!(call_span))
						.with_message(format!("supplied {actual} argument{}", if *actual == 1 { "" } else { "s" }))
						.with_color(Color::Red),
				);

				if let Some(target_fn_span) = fn_span {
					report.add_label(
						Label::new(loc!(target_fn_span))
							.with_message(format!(
								"defined to take {expected_str} argument{}",
								if *max_expected == 1 { "" } else { "s" }
							))
							.with_color(Color::Blue),
					);
				}

				if *actual < *min_expected {
					let diff = min_expected - actual;
					report.set_help(format!(
						"Supply {diff} more required argument{} or use named parameters.",
						if diff == 1 { "" } else { "s" }
					));
				} else {
					let diff = actual - max_expected;
					report.set_help(format!("Remove {diff} unexpected argument{}.", if diff == 1 { "" } else { "s" }));
				}

				report.finish()
			},

			TypeError::MissingArgument {
				name,
				expected_type,
				param_span,
				call_span,
				fn_span,
				signature,
			} => {
				let mut report = Report::build(ReportKind::Error, loc!(call_span))
					.with_code("E0109")
					.with_message(format!("Missing required argument `{name}` of type `{expected_type}`"))
					.with_label(
						Label::new(loc!(call_span))
							.with_message(format!("missing argument `{name}: {expected_type}` in this invocation"))
							.with_color(Color::Red),
					)
					.with_label(
						Label::new(loc!(param_span))
							.with_message(format!("`{name}: {expected_type}` declared here without a default value"))
							.with_color(Color::Blue),
					);

				if !signature.is_empty() {
					report.set_note(format!("Signature: {signature}"));
				}
				if let Some(target_fn_span) = fn_span {
					report.add_label(
						Label::new(loc!(target_fn_span))
							.with_message("in this callable definition")
							.with_color(Color::Yellow),
					);
				}

				report.set_help(format!(
					"Pass the missing argument by name (`{name} = ...`) or in its positional slot."
				));

				report.finish()
			},
			TypeError::UnexpectedArgument {
				name,
				span,
				available,
				similar,
				expected_count,
				actual_position,
				signature,
			} => {
				let mut report = Report::build(ReportKind::Error, loc!(span)).with_code("E0106");
				if !signature.is_empty() {
					report.set_note(format!("Signature: {signature}"));
				}

				if let Some(arg_name) = name {
					// --- Case 1: Unexpected Named Argument ---
					report.set_message(format!("Unknown named argument `{arg_name}`"));
					report.add_label(
						Label::new(loc!(span))
							.with_message(format!("unexpected argument `{arg_name}`"))
							.with_color(Color::Red),
					);

					if let Some(suggested) = similar {
						report.set_help(format!("A parameter with a similar name exists: did you mean `{suggested}`?"));
					} else if !available.is_empty() {
						report.set_note(format!("Available parameters: {}", available.join(", ")));
					} else {
						report.set_note("This function takes no parameters.");
					}
				} else {
					// --- Case 2: Extraneous Positional Argument ---
					let pos_str = actual_position.map(|p| format!(" (argument #{p})")).unwrap_or_default();

					report.set_message(format!("Too many positional arguments: expected at most {expected_count}"));
					report.add_label(
						Label::new(loc!(span))
							.with_message(format!("unexpected extra argument{pos_str}"))
							.with_color(Color::Red),
					);

					if *expected_count == 0 {
						report.set_help("This function takes no arguments.");
					} else {
						report.set_help(format!(
							"Function expects {expected_count} parameter(s): [{}]",
							available.join(", ")
						));
					}
				}

				report.finish()
			},

			TypeError::DuplicateArgument {
				parameter_name,
				first_span,
				duplicate_span,
				signature,
			} => {
				let mut report = Report::build(ReportKind::Error, loc!(duplicate_span))
					.with_code("E0115")
					.with_message(format!("Argument `{parameter_name}` passed multiple times"))
					.with_label(
						Label::new(loc!(duplicate_span))
							.with_message("duplicate argument provided here")
							.with_color(Color::Red),
					)
					.with_label(
						Label::new(loc!(first_span))
							.with_message("first passed here")
							.with_color(Color::Cyan),
					);
				if !signature.is_empty() {
					report.set_note(format!("Signature: {signature}"));
				}
				report.finish()
			},

			TypeError::PositionalAfterNamedArgument {
				positional_span,
				named_span,
				named_name,
				signature,
			} => {
				let mut report = Report::build(ReportKind::Error, loc!(positional_span))
					.with_code("E0108")
					.with_message("Positional argument cannot follow a named argument")
					.with_label(
						Label::new(loc!(positional_span))
							.with_message("positional argument not allowed here")
							.with_color(Color::Red),
					)
					.with_label(
						Label::new(loc!(named_span))
							.with_message(format!("keyword arguments started here with `{named_name}`"))
							.with_color(Color::Blue),
					)
					.with_help(
						"Move all positional arguments before named arguments, or specify this parameter by name: `param_name = ...`.",
					);
				if !signature.is_empty() {
					report.set_note(format!("Signature: {signature}"));
				}
				report.finish()
			},

			TypeError::UnexpectedNamedArgument {
				name,
				available,
				similar,
				fn_span,
				signature,
			} => {
				let mut report = Report::build(ReportKind::Error, loc!(name.span))
					.with_code("E0106")
					.with_message(format!("Unexpected named argument `{}`", name.inner))
					.with_label(
						Label::new(loc!(name.span))
							.with_message(format!("unknown parameter `{}`", name.inner))
							.with_color(Color::Red),
					);
				if !signature.is_empty() {
					report.set_note(format!("Signature: {signature}"));
				}

				if let Some(target_fn_span) = fn_span {
					report.add_label(
						Label::new(loc!(target_fn_span))
							.with_message("parameters declared here")
							.with_color(Color::Blue),
					);
				}

				if let Some(suggestion) = similar {
					report.set_help(format!("A parameter with a similar name exists: did you mean `{suggestion}`?"));
				} else if !available.is_empty() {
					report.set_note(format!("Available parameters: {}", available.join(", ")));
				} else {
					report.set_note("This function takes no parameters.");
				}

				report.finish()
			},
			/*TypeError::TooManyArguments {
				expected,
				actual,
				call_span,
				surplus_spans,
				fn_span,
			} => {
				let excess = actual - expected;
				let s_expected = if *expected == 1 { "" } else { "s" };
				let s_excess = if excess == 1 { "" } else { "s" };

				let mut report = Report::build(ReportKind::Error, loc!(call_span))
					.with_code("E0107")
					.with_message(format!("Function takes {expected} argument{s_expected} but {actual} were supplied"))
					.with_label(
						Label::new(loc!(call_span))
							.with_message(format!("call supplied {actual} arguments"))
							.with_color(Color::Red),
					);

				// Highlight each surplus argument directly
				for (i, span) in surplus_spans.iter().enumerate() {
					report.add_label(
						Label::new(loc!(span))
							.with_message(format!("unexpected argument #{}", expected + i + 1))
							.with_color(Color::Yellow),
					);
				}

				if let Some(target_fn_span) = fn_span {
					report.add_label(
						Label::new(loc!(target_fn_span))
							.with_message(format!("defined to take {expected} argument{s_expected} here"))
							.with_color(Color::Blue),
					);
				}

				report.set_help(format!("Remove the {excess} superfluous argument{s_excess}."));

				report.finish()
			},*/

			TypeError::InvalidUnaryOp { op, operand_type, span } => Report::build(ReportKind::Error, loc!(span))
				.with_code("E0116")
				.with_message(format!("Operator `{op:?}` cannot be applied to type `{}`", operand_type.inner))
				.with_label(
					Label::new(loc!(operand_type.span))
						.with_message(format!("has type `{}`", operand_type.inner))
						.with_color(Color::Red),
				)
				.finish(),

			TypeError::InvalidBinaryOp { op, lhs, rhs, span } => Report::build(ReportKind::Error, loc!(span))
				.with_code("E0117")
				.with_message(format!(
					"Operator `{op:?}` cannot be applied to types `{}` and `{}`",
					lhs.inner, rhs.inner
				))
				.with_label(
					Label::new(loc!(lhs.span))
						.with_message(format!("left operand has type `{}`", lhs.inner))
						.with_color(Color::Cyan),
				)
				.with_label(
					Label::new(loc!(rhs.span))
						.with_message(format!("right operand has type `{}`", rhs.inner))
						.with_color(Color::Red),
				)
				.finish(),

			TypeError::NotIterable {
				actual_type,
				span,
				op_span,
			} => Report::build(ReportKind::Error, loc!(span))
				.with_code("E0120")
				.with_message(format!("Cannot apply pipe-map `|>>` to non-iterable type `{}`", actual_type.inner))
				.with_label(
					Label::new(loc!(span))
						.with_message(format!("this has type `{}`, expected a collection", actual_type.inner))
						.with_color(Color::Red),
				)
				.with_label(
					Label::new(loc!(op_span))
						.with_message("pipe-map `|>>` maps over items in a collection")
						.with_color(Color::Cyan),
				)
				.with_help("Did you mean to use regular pipe `|>` instead of pipe-map `|>>`?")
				.finish(),

			TypeError::NotIndexable {
				base_type,
				base_span,
				index_span,
			} => Report::build(ReportKind::Error, loc!(base_span))
				.with_code("E0117")
				.with_message(format!("Cannot index into value of type `{}`", base_type.inner))
				.with_label(
					Label::new(loc!(base_span))
						.with_message(format!("this has type `{}`", base_type.inner))
						.with_color(Color::Red),
				)
				.with_label(
					Label::new(loc!(index_span))
						.with_message("index access `[...]` requires a List or collection")
						.with_color(Color::Cyan),
				)
				.finish(),

			TypeError::IndexOutOfBounds {
				index,
				len,
				index_span,
				collection_span,
			} => {
				let mut report = Report::build(ReportKind::Error, loc!(index_span))
					.with_code("E0123")
					.with_message(format!("Index out of bounds: index is {index}, but collection length is {len}"))
					.with_label(
						Label::new(loc!(index_span))
							.with_message(format!("index {index} is out of range"))
							.with_color(Color::Red),
					)
					.with_label(
						Label::new(loc!(collection_span))
							.with_message(format!("this list has a length of {len}"))
							.with_color(Color::Blue),
					);

				if *len == 0 {
					report.set_help("The list is empty; no index is valid.");
				} else if *index < 0 {
					report.set_help("Indices must be non-negative integers starting from 0.");
				} else {
					report.set_help(format!("Valid indices for this collection are in the range `0..{}`.", len - 1));
				}

				report.finish()
			},

			TypeError::JitCompileError {
				context,
				reason,
				span,
			} => Report::build(ReportKind::Error, loc!(span))
				.with_code("E0201")
				.with_message(format!("Shader callback in `{context}` failed to JIT-compile: {reason}"))
				.with_label(
					Label::new(loc!(span))
						.with_message("shader callback could not be compiled by Cranelift JIT")
						.with_color(Color::Red),
				)
				.with_help("Simplify the callback to JIT-supported types/operations, or pass `ULAM_NO_JIT=1` to run interpreted.")
				.finish(),

			TypeError::IoError { message, span } => Report::build(ReportKind::Error, loc!(span))
				.with_code("E0202")
				.with_message(message.clone())
				.with_label(Label::new(loc!(span)).with_message("I/O error here").with_color(Color::Red))
				.finish(),
		};
		let _ = report.eprint(sources(source_map.sources()));
	}
}

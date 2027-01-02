use crate::ast::{Spanned, *};
use chumsky::{
	extra::{Full, SimpleState},
	prelude::*,
};
pub use chumsky::Parser;

use crate::text::SourceMap;
use ariadne::{Color, Fmt, Label, Report, ReportKind, sources};
use chumsky::error::Rich;
use chumsky::span::SimpleSpan;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseWarning {
	pub span: SimpleSpan<usize>,
	pub message: String,
}

impl ParseWarning {
	pub fn emit(&self, source_map: &SourceMap) {
		let loc = source_map.resolve(self.span.into_range());
		let mut report = Report::build(ReportKind::Warning, loc.clone())
			.with_code("W0001")
			.with_message(&self.message)
			.with_label(
				Label::new(loc)
					.with_message(format!("{}", self.message.as_str().fg(Color::Yellow)))
					.with_color(Color::Yellow),
			);
		if self.message.contains("semicolon") {
			report = report.with_help(format!(
				"Add a `{}` to terminate this statement.",
				";".fg(Color::Yellow)
			));
		}
		report
			.finish()
			.eprint(sources(source_map.sources()))
			.unwrap();
	}
}

pub type ParserExtra<'t> = Full<Rich<'t, char>, SimpleState<Vec<ParseWarning>>, ()>;

pub fn parse<'t>(
	src: &'t str,
) -> (
	Option<Program<'t>>,
	Vec<Rich<'t, char, SimpleSpan<usize>>>,
	Vec<ParseWarning>,
) {
	let mut state = SimpleState(Vec::new());
	let (program, errors) = parser().parse_with_state(src, &mut state).into_output_errors();
	(program, errors, state.0)
}

pub trait EmitParseError {
	fn emit(&self, source_map: &SourceMap);
}

const CONDITIONAL_ASSIGNMENT_HELP: &str = "Ulam is declarative and expression-based: `if` must produce a value in each branch. Bind the conditional result once, for example `result = if condition { left_value } else { right_value };`; do not assign to an outer variable inside the branches.";

/// Detects an imperative conditional whose branch ends with an assignment.
/// Such a branch has no value, while Ulam `if` expressions must yield one.
pub fn conditional_assignment_hint(source: &str, error_offset: usize) -> bool {
	let start = error_offset.saturating_sub(160).min(source.len());
	let end = error_offset.saturating_add(320).min(source.len());
	let mut start = start;
	let mut end = end;
	while !source.is_char_boundary(start) {
		start -= 1;
	}
	while !source.is_char_boundary(end) {
		end += 1;
	}
	let context = &source[start..end];
	let Some(if_start) = context.rfind("if") else {
		return false;
	};
	let after_if = &context[if_start + 2..];
	let Some(open) = after_if.find('{') else {
		return false;
	};
	let Some(close) = after_if[open + 1..].find('}') else {
		return false;
	};
	let branch = after_if[open + 1..open + 1 + close].trim_end();
	branch.ends_with(';') && branch.contains('=')
}

impl<'a> EmitParseError for Rich<'a, char, SimpleSpan<usize>> {
	fn emit(&self, source_map: &SourceMap) {
		let loc = source_map.resolve(self.span().into_range());

		let mut builder = Report::build(ReportKind::Error, loc.clone())
			.with_code("E0001")
			.with_message(self.reason().to_string())
			.with_label(
				Label::new(loc)
					.with_message(format!("{}", self.reason().fg(Color::Red)))
					.with_color(Color::Red),
			);

		// Add contextual hints from Chumsky's expected tokens
		let expected: Vec<_> = self.expected().map(|e| e.to_string()).collect();
		if !expected.is_empty() {
			builder = builder.with_help(format!("Expected one of: {}", expected.join(", ").as_str().fg(Color::Yellow)));
		}
		if conditional_assignment_hint(source_map.combined(), self.span().end) {
			builder = builder.with_help(CONDITIONAL_ASSIGNMENT_HELP);
		}

		builder.finish().eprint(sources(source_map.sources())).unwrap();
	}
}

pub fn parser<'t>() -> impl Parser<'t, &'t str, Program<'t>, ParserExtra<'t>> {
	let comment = just("--")
		.or(just("//"))
		.or(just("#"))
		.then(any().and_is(text::newline().not()).repeated())
		.ignored();

	let ws = choice((text::whitespace().at_least(1).ignored(), comment)).repeated().ignored();

	let semi_or_warn = |context: &'static str| {
		ws.clone()
			.ignore_then(just(';'))
			.padded_by(ws.clone())
			.ignored()
			.or(empty()
				.map_with(move |_, extra: &mut chumsky::input::MapExtra<'_, '_, &'t str, ParserExtra<'t>>| {
					let span = extra.span();
					let warnings = &mut extra.state().0;
					if warnings.last().map(|w| w.span) != Some(span) {
						warnings.push(ParseWarning {
							span,
							message: format!("missing semicolon after {context}"),
						});
					}
				})
				.then_ignore(ws.clone()))
	};

	let id = text::ident();

	macro_rules! span {
		() => {
			|inner, extra| Spanned {
				inner,
				span: extra.span(),
			}
		};
	}

	let ty = recursive(
		|ty: Recursive<chumsky::recursive::Direct<'t, '_, &'t str, Type, ParserExtra<'t>>>| {
			let fn_type = just("fn")
				.padded()
				.ignore_then(
					ty.clone().map_with(span!())
						.separated_by(just(',').padded())
						.allow_trailing()
						.collect::<Vec<_>>()
						.delimited_by(just('(').padded(), just(')').padded()),
				)
				.then_ignore(just("->").padded())
				.then(ty.clone().map_with(span!()))
				.map(|(parameter_types, return_type)| Type::anonymous(TypeKind::Function {
					parameter_types,
					return_type: Box::new(return_type),
				}));

			let list_ty = ty
				.clone()
				.padded_by(ws)
				.delimited_by(just('['), just(']'))
				.map_with(span!())
				.map(|t| Type::anonymous(TypeKind::List(Box::new(t))));

			let field = id
				.clone()
				.padded_by(ws)
				.then_ignore(just(':'))
				.then(ty.clone().map_with(span!()).padded_by(ws));

			let record_ty = field
				.separated_by(just(','))
				.allow_trailing()
				.collect::<Vec<_>>()
				.padded_by(ws)
				.delimited_by(just('('), just(')'))
				.map(|fields| Type::anonymous(TypeKind::Record(fields)));

			let primitive_ty = choice((
				text::keyword("bool").to(TypeKind::Bool),
				text::keyword("int").to(TypeKind::Integer),
				text::keyword("float").to(TypeKind::Float),
				text::keyword("string").to(TypeKind::String),
				text::keyword("CubicPath").to(TypeKind::CubicPath),
				text::keyword("Surface").to(TypeKind::Surface),
				text::keyword("Texture").to(TypeKind::Texture),
				//text::keyword("volume").to(Type::Volume),
			)).map(Type::anonymous);

			let fn_ty = text::keyword("fn")
				.ignore_then(
					ty.clone().map_with(span!())
						.separated_by(just(','))
						.allow_trailing()
						.collect::<Vec<_>>()
						.delimited_by(just('('), just(')'))
						.padded_by(ws.clone()),
				)
				.then_ignore(just("->").padded_by(ws.clone()))
				.then(ty.clone().map_with(span!()).map(Box::new))
				.map(|(parameter_types, return_type)| Type::anonymous(TypeKind::Function {
					parameter_types,
					return_type,
				}));

			let named = id.map(|id| Type{kind:TypeKind::Unresolved, alias:Some(id)});

			choice((fn_type, list_ty, record_ty, primitive_ty, fn_ty, named))
		},
	);

	let expr = recursive(|expr| {
		let binding_head = choice((
			text::keyword("var")
				.padded_by(ws.clone())
				.then(id.padded_by(ws.clone()))
				.map(|(_, name)| (true, name)),
			id.padded_by(ws.clone()).map(|name| (false, name)),
		));

		let binding = binding_head
			.then_ignore(just('=').padded_by(ws))
			.then(expr.clone())
			.then(semi_or_warn("binding"))
			.map_with(move |(((has_var, name), expr), _), extra: &mut chumsky::input::MapExtra<'_, '_, &'t str, ParserExtra<'t>>| {
				if has_var {
					let span = extra.span();
					let warnings = &mut extra.state().0;
					warnings.push(ParseWarning {
						span,
						message: "unnecessary `var` keyword in binding".to_string(),
					});
				}
				Statement::Binding { name, expr }
			});

		let expr_stmt = ws
			.ignore_then(expr.clone())
			.then(
				ws.ignore_then(just(';'))
					.padded_by(ws)
					.to(true)
					.or(ws
						.ignore_then(none_of("}"))
						.rewind()
						.to(false)
						.then_ignore(ws)),
			)
			.validate(|(expr, has_semi), extra: &mut chumsky::input::MapExtra<'_, '_, &'t str, ParserExtra<'t>>, emitter| {
				let is_trivial_standalone = matches!(
					expr.inner,
					Expr::Ident(_) | Expr::Bool(_) | Expr::Integer(_) | Expr::Float(_) | Expr::String(_)
				);
				if !has_semi {
					if is_trivial_standalone {
						emitter.emit(Rich::custom(
							expr.span,
							"standalone expression statement is not allowed",
						));
					} else {
						let warnings = &mut extra.state().0;
						if warnings.last().map(|w| w.span) != Some(expr.span) {
							warnings.push(ParseWarning {
								span: expr.span,
								message: "missing semicolon after expression statement".to_string(),
							});
						}
					}
				} else if is_trivial_standalone {
					emitter.emit(Rich::custom(
						expr.span,
						"standalone expression statement is not allowed",
					));
				}
				Statement::Expr(expr)
			});

		let stmt = choice((binding, expr_stmt));

		let block = stmt
			.repeated()
			.collect::<Vec<_>>()
			.then(expr.clone().padded_by(ws))
			.delimited_by(just('{'), just('}'))
			.map(|(statements, tail_expression)| Block {
				statements,
				tail_expression: Box::new(tail_expression),
			})
			.map_with(span!())
			.boxed();

		let string_lit = just('"')
			.ignore_then(
				none_of("\\\"")
					.or(just('\\').ignore_then(any()).map(|c| match c {
						'n' => '\n',
						't' => '\t',
						'\\' => '\\',
						'"' => '"',
						other => other,
					}))
					.repeated()
					.collect::<String>(),
			)
			.then_ignore(just('"'))
			.map(Expr::String);

		let literal = choice((
			text::keyword("true").to(Expr::Bool(true)),
			text::keyword("false").to(Expr::Bool(false)),
			string_lit,
			text::int(10)
				.then(just('.'))
				.then(text::digits(10).or_not())
				.to_slice()
				.map(|s: &str| Expr::Float(s.parse::<f32>().unwrap())),
			text::int(10).to_slice().map(|s: &str| Expr::Integer(s.parse::<i64>().unwrap())),
		));

		let list_expr = expr
			.clone()
			.padded_by(ws)
			.separated_by(just(',').padded_by(ws))
			.allow_trailing()
			.collect::<Vec<_>>()
			.delimited_by(just('['), just(']'))
			.map(Expr::List);

		let record_field = id.padded_by(ws).then_ignore(just(':')).then(expr.clone().padded_by(ws));

		let record_expr = record_field
			.separated_by(just(','))
			.allow_trailing()
			.collect::<Vec<_>>()
			.padded_by(ws)
			.delimited_by(just('('), just(')'))
			.map(Expr::Record);

		// 1. Explicitly named argument: `foo: <expr>`
		let named_arg = id.map_with(span!())
			.padded_by(ws.clone())
			.then_ignore(just(':').padded_by(ws.clone()))
			.then(expr.clone().padded_by(ws.clone()))
			.map(|(name, value)| CallArg { name: Some(name), expr: value });

		// 2. Positional argument: `<expr>`
		let positional_arg = expr.clone().padded_by(ws.clone()).map(|value| CallArg { name: None, expr: value });

		// Put `named_arg` first so `ident :` is matched before falling back to `expr`
		let single_arg = choice((named_arg, positional_arg));

		// Comma-separated list with optional trailing comma
		let arg_list = single_arg
			.separated_by(just(',').padded_by(ws.clone()))
			.allow_trailing()
			.collect::<Vec<_>>();

		let var = id.map(|id| Expr::Ident(id));

		let if_expr = recursive(|if_parser| {
			text::keyword("if")
				.ignore_then(expr.clone().padded_by(ws))
				.then(block.clone().padded_by(ws))
				.then_ignore(text::keyword("else").padded_by(ws))
				.then(choice((
					block.clone().padded_by(ws),
					if_parser.map_with(|elif_expr, e| Spanned {
						inner: Block {
							statements: Vec::new(),
							tail_expression: Box::new(Spanned {
								inner: elif_expr,
								span: e.span(),
							}),
						},
						span: e.span(),
					}),
				)))
				.map(|((cond, then_branch), else_branch)| Expr::If {
					cond: Box::new(cond),
					then_branch,
					else_branch,
				})
		});

		let parameter = id.map_with(span!())
			.padded_by(ws.clone())
			.then_ignore(just(':').padded_by(ws.clone()))
			.then(ty.clone().map_with(span!()).padded_by(ws.clone()))
			.then(
				just('=')
					.padded_by(ws.clone())
					.ignore_then(expr.clone().padded_by(ws.clone()))
					.or_not(),
			)
			.map(|((name, ty), default)| Parameter { name, ty, default });

		let closure = text::keyword("fn")
			.ignore_then(
				parameter
					.padded_by(ws.clone())
					.separated_by(just(',').padded_by(ws.clone()))
					.allow_trailing()
					.collect::<Vec<_>>()
					.delimited_by(just('(').padded_by(ws.clone()), just(')').padded_by(ws.clone())),
			)
			.then(
				just("->")
					.padded_by(ws.clone())
					.ignore_then(ty.clone().map_with(span!()))
					.padded_by(ws.clone())
				//.or_not(),
			)
			.then(expr.clone().padded_by(ws.clone()))
			.map(|((parameters, return_type), body)| Expr::Closure {
				parameters,
				return_type,
				body: Box::new(body),
			});

		// Parenthesized sub-expressions: ( expr )
		let parenthesized = expr
			.clone()
			.padded_by(ws.clone())
			.delimited_by(just('('), just(')'))
			.map(|Spanned { inner, .. }| inner);

		#[derive(Debug, Clone)]
		enum PostfixOp<'t> {
			Call(Vec<CallArg<'t>>),
			Field(Spanned<&'t str>),
			Index(Spanned<Expr<'t>>),
		}

		let atom = choice((
			literal,
			record_expr,
			list_expr,
			closure,
			if_expr,
			var,
			parenthesized,
			block.map(|Spanned { inner, .. }| Expr::Block(inner)),
		))
		.map_with(span!())
		.boxed();

		// Postfix operators: function call ( ... ) OR dot field access .ident
		let call_args = arg_list.delimited_by(just('(').padded_by(ws), just(')').padded_by(ws));
		let index_arg = expr.clone().delimited_by(just('['), just(']'));

		let postfix_op = choice((
			call_args.map(PostfixOp::Call),
			just('.').padded_by(ws).ignore_then(id.map_with(span!())).map(PostfixOp::Field),
			index_arg.map(PostfixOp::Index),
		));

		// Fold chained calls and field accesses left-to-right: e.g. frame.origin.x or get_pt().x
		let primary = atom.foldl(
			postfix_op.map_with(span!()).repeated(),
			|base: Spanned<_>, Spanned { inner: op, span: rhs }| {
				let span = base.span.union(rhs); // adjust span combination as needed
				match op {
					PostfixOp::Call(args) => Spanned {
						inner: Expr::Call {
							callee: Box::new(base),
							args,
						},
						span,
					},
					PostfixOp::Field(field) => Spanned {
						inner: Expr::FieldAccess {
							base: Box::new(base),
							field,
						},
						span,
					},
					PostfixOp::Index(index) => Spanned {
						inner: Expr::Index {
							base: Box::new(base),
							index: Box::new(index),
						},
						span,
					},
				}
			},
		);

		// -------------------------------------------------------------
		// Level 1: Unary Prefix (-x, !flag)
		// -------------------------------------------------------------
		let unary_op = choice((just('-').to(UnaryOp::Neg), just('!').to(UnaryOp::Not)))
			.map_with(span!())
			.padded_by(ws);

		let unary = unary_op
			.repeated()
			.collect::<Vec<_>>()
			.then(primary)
			.map(|(ops, expr)| {
				ops.into_iter().rfold(expr, |operand, Spanned { inner: op, span: op_span }| Spanned {
					span: op_span.union(operand.span),
					inner: Expr::Unary {
						op,
						operand: Box::new(operand),
					},
				})
			})
			.boxed();

		// -------------------------------------------------------------
		// Level 2: Multiplicative (*, /, %)
		// -------------------------------------------------------------
		let mult_op = choice((
			just('*').to(BinaryOp::Mul),
			just('/').to(BinaryOp::Div),
			just('%').to(BinaryOp::Mod),
		));

		let product = unary
			.clone()
			.foldl(mult_op.padded_by(ws.clone()).then(unary).repeated(), |lhs, (op, rhs)| Spanned {
				span: lhs.span.union(rhs.span),
				inner: Expr::Binary {
					op,
					lhs: Box::new(lhs),
					rhs: Box::new(rhs),
				},
			})
			.boxed();

		// -------------------------------------------------------------
		// Level 3: Additive (+, -)
		// -------------------------------------------------------------
		let add_op = choice((
			just('+').to(BinaryOp::Add),
			// Reject trailing `->` arrows by ensuring `-` is not followed by `>`
			just('-').then_ignore(just('>').not()).to(BinaryOp::Sub),
		));

		let sum = product
			.clone()
			.foldl(add_op.padded_by(ws.clone()).then(product).repeated(), |lhs, (op, rhs)| Spanned {
				span: lhs.span.union(rhs.span),
				inner: Expr::Binary {
					op,
					lhs: Box::new(lhs),
					rhs: Box::new(rhs),
				},
			})
			.boxed();

		// -------------------------------------------------------------
		// Level 4: Relational (<, <=, >, >=)
		// -------------------------------------------------------------
		let rel_op = choice((
			just("<=").to(BinaryOp::Lte),
			just(">=").to(BinaryOp::Gte),
			just('<').to(BinaryOp::Lt),
			just('>').to(BinaryOp::Gt),
		));

		let relational = sum
			.clone()
			.foldl(rel_op.padded_by(ws.clone()).then(sum).repeated(), |lhs, (op, rhs)| Spanned {
				span: lhs.span.union(rhs.span),
				inner: Expr::Binary {
					op,
					lhs: Box::new(lhs),
					rhs: Box::new(rhs),
				},
			})
			.boxed();

		// -------------------------------------------------------------
		// Level 5: Equality (==, !=)
		// -------------------------------------------------------------
		let eq_op = choice((just("==").to(BinaryOp::Eq), just("!=").to(BinaryOp::NotEq)));

		let equality = relational
			.clone()
			.foldl(eq_op.padded_by(ws.clone()).then(relational).repeated(), |lhs, (op, rhs)| Spanned {
				span: lhs.span.union(rhs.span),
				inner: Expr::Binary {
					op,
					lhs: Box::new(lhs),
					rhs: Box::new(rhs),
				},
			})
			.boxed();

		// -------------------------------------------------------------
		// Level 6: Logical AND (&&)
		// -------------------------------------------------------------
		let logical_and = equality
			.clone()
			.foldl(
				just("&&").to(BinaryOp::And).padded_by(ws.clone()).then(equality).repeated(),
				|lhs, (op, rhs)| Spanned {
					span: lhs.span.union(rhs.span),
					inner: Expr::Binary {
						op,
						lhs: Box::new(lhs),
						rhs: Box::new(rhs),
					},
				},
			)
			.boxed();

		// -------------------------------------------------------------
		// Level 7: Logical OR (||)
		// -------------------------------------------------------------
		let logical_or = logical_and
			.clone()
			.foldl(
				just("||").to(BinaryOp::Or).padded_by(ws.clone()).then(logical_and).repeated(),
				|lhs, (op, rhs)| Spanned {
					span: lhs.span.union(rhs.span),
					inner: Expr::Binary {
						op,
						lhs: Box::new(lhs),
						rhs: Box::new(rhs),
					},
				},
			)
			.boxed();

		// -------------------------------------------------------------
		// Level 8: Pipeline Operators (|>, |>>)
		// -------------------------------------------------------------

		let pipe_op = choice((just("|>>").to(BinaryOp::PipeMap), just("|>").to(BinaryOp::Pipe))).padded_by(ws);

		logical_or
			.clone()
			.foldl(pipe_op.then(logical_or).repeated(), |lhs, (op, rhs)| Spanned {
				span: lhs.span.union(rhs.span),
				inner: Expr::Binary {
					op,
					lhs: Box::new(lhs),
					rhs: Box::new(rhs),
				},
			})
			.boxed()
	});

	let parameter = id.map_with(span!())
		.padded_by(ws.clone())
		.then_ignore(just(':'))
		.then(ty.clone().map_with(span!()).padded_by(ws.clone()))
		.then(
			just('=')
				.padded_by(ws.clone())
				.ignore_then(expr.clone().padded_by(ws.clone()))
				.or_not(),
		)
		.map(|((name, ty), default)| Parameter { name, ty, default });

	let parameters = parameter
		.padded_by(ws.clone())
		.separated_by(just(',').padded_by(ws.clone()))
		.allow_trailing()
		.collect::<Vec<_>>()
		.delimited_by(just('(').padded_by(ws.clone()), just(')').padded_by(ws.clone()))
		.padded_by(ws);

	let fn_header = text::keyword("fn")
		.padded_by(ws)
		.ignore_then(id.map_with(span!()))
		.then(parameters)
		.then(just("->").padded_by(ws).ignore_then(ty.clone().map_with(span!())))
		.padded_by(ws);

	let expr_body = just('=')
		.padded_by(ws)
		.ignore_then(expr.clone())
		.then_ignore(just(';').padded_by(ws).or_not());

	let binding_head = choice((
		text::keyword("var")
			.padded_by(ws.clone())
			.then(id.padded_by(ws.clone()))
			.map(|(_, name)| (true, name)),
		id.padded_by(ws.clone()).map(|name| (false, name)),
	));

	let binding = binding_head
		.then_ignore(just('=').padded_by(ws))
		.then(expr.clone())
		.then(semi_or_warn("binding"))
		.map_with(move |(((has_var, name), expr), _), extra: &mut chumsky::input::MapExtra<'_, '_, &'t str, ParserExtra<'t>>| {
			if has_var {
				let span = extra.span();
				let warnings = &mut extra.state().0;
				warnings.push(ParseWarning {
					span,
					message: "unnecessary `var` keyword in binding".to_string(),
				});
			}
			Statement::Binding { name, expr }
		});

	let expr_stmt = ws
		.ignore_then(expr.clone())
		.then(
			ws.ignore_then(just(';'))
				.padded_by(ws)
				.to(true)
				.or(ws
					.ignore_then(none_of("}"))
					.rewind()
					.to(false)
					.then_ignore(ws)),
		)
		.validate(|(expr, has_semi), extra: &mut chumsky::input::MapExtra<'_, '_, &'t str, ParserExtra<'t>>, emitter| {
			let is_trivial_standalone = matches!(
				expr.inner,
				Expr::Ident(_) | Expr::Bool(_) | Expr::Integer(_) | Expr::Float(_) | Expr::String(_)
			);
			if is_trivial_standalone {
				emitter.emit(Rich::custom(
					expr.span,
					"standalone expression statement is not allowed",
				));
			} else if !has_semi {
				let warnings = &mut extra.state().0;
				if warnings.last().map(|w| w.span) != Some(expr.span) {
					warnings.push(ParseWarning {
						span: expr.span,
						message: "missing semicolon after expression statement".to_string(),
					});
				}
			}
			Statement::Expr(expr)
		});

	let stmt = choice((binding, expr_stmt));

	let block = stmt
		.repeated()
		.collect::<Vec<_>>()
		.then(expr.clone().padded_by(ws))
		.delimited_by(just('{'), just('}'))
		.map(|(statements, tail_expression)| Block {
			statements,
			tail_expression: Box::new(tail_expression),
		})
		.map(|block| Expr::Block(block))
		.map_with(span!());

	let asset_attr = just('@')
		.ignore_then(text::keyword("asset"))
		.padded_by(ws)
		.or_not()
		.map(|opt| opt.is_some());

	let fn_item = asset_attr
		.then(fn_header)
		.then(choice((expr_body, block)))
		.map(|((is_asset, ((name, parameters), return_type)), body)| Item::FunctionDef {
			is_asset,
			name,
			parameters,
			return_type,
			body,
		});

	let const_item = text::keyword("let")
		.padded_by(ws)
		.ignore_then(id.map_with(span!()))
		.then(just(':').padded_by(ws).ignore_then(ty.clone().map_with(span!())).or_not())
		.then_ignore(just('=').padded_by(ws))
		.then(expr)
		.then_ignore(just(';').padded_by(ws).or_not())
		.map(|((name, ty), expr)| Item::Binding { name, ty, expr });

	let type_alias = text::keyword("type")
		.padded_by(ws)
		.ignore_then(id.map_with(span!()))
		.then_ignore(just('=').padded_by(ws))
		.then(ty.clone().map_with(span!()))
		.then(semi_or_warn("type alias"))
		.map(|((name, target), _)| Item::TypeAlias { name, target });

	choice((const_item, fn_item, type_alias))
		.map_with(span!())
		.repeated()
		.collect::<Vec<_>>()
		.padded_by(ws)
		.then_ignore(end())
		.map_with(|items, e| Program { items, span: e.span() })
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn valid_semicolons_emit_no_warnings() {
		let src = r#"
type Num = float;
fn main() -> float {
	a = 1.0;
	b = 2.0;
	a + b
}
"#;
		let (program, errors, warnings) = parse(src);
		assert!(program.is_some(), "expected program");
		assert!(errors.is_empty(), "unexpected errors: {errors:?}");
		assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
	}

	#[test]
	fn missing_semicolons_in_block_warn_and_recover() {
		let src = r#"
fn main() -> float {
	a = 1.0
	b = 2.0
	a + b
}
"#;
		let (program, errors, warnings) = parse(src);
		let program = program.expect("expected recovered program");
		assert!(errors.is_empty(), "unexpected errors: {errors:?}");
		assert_eq!(warnings.len(), 2, "expected 2 warnings, got: {warnings:?}");
		assert!(warnings.iter().all(|w| w.message.contains("missing semicolon")));
		assert_eq!(program.items.len(), 1);
	}

	#[test]
	fn missing_semicolon_on_expr_statement_warns_not_tail() {
		let src = r#"
fn side(x: int) -> int = x;
fn main() -> int {
	side(1)
	side(2)
	side(3)
}
"#;
		let (program, errors, warnings) = parse(src);
		assert!(program.is_some(), "expected recovered program");
		assert!(errors.is_empty(), "unexpected errors: {errors:?}");
		assert_eq!(warnings.len(), 2, "expected 2 warnings (not on tail), got: {warnings:?}");
	}

	#[test]
	fn missing_semicolon_on_type_alias_warns_and_recovers() {
		let src = r#"
type Num = float
fn main() -> Num = 1.0
"#;
		let (program, errors, warnings) = parse(src);
		let program = program.expect("expected recovered program");
		assert!(errors.is_empty(), "unexpected errors: {errors:?}");
		assert_eq!(warnings.len(), 1, "expected 1 warning, got: {warnings:?}");
		assert!(warnings[0].message.contains("type alias"));
		assert_eq!(program.items.len(), 2);
	}

	#[test]
	fn nested_block_missing_semicolons_recover() {
		let src = r#"
fn main() -> int {
	x = {
		a = 1
		b = 2
		a + b
	}
	y = x + 1
	y
}
"#;
		let (program, errors, warnings) = parse(src);
		assert!(program.is_some(), "expected recovered program");
		assert!(errors.is_empty(), "unexpected errors: {errors:?}");
		assert_eq!(warnings.len(), 4, "expected 4 warnings, got: {warnings:?}");
	}

	#[test]
	fn missing_tail_expression_still_errors() {
		let src = r#"
fn main() -> int {
	a = 1;
}
"#;
		let (program, errors, _warnings) = parse(src);
		assert!(program.is_none());
		assert!(!errors.is_empty(), "expected hard parse error for missing tail expression");
	}

	#[test]
	fn var_is_still_a_valid_binding_identifier() {
		let src = r#"
fn main() -> float {
	var = 2.0;
	var + 1.0
}
"#;
		let (program, errors, warnings) = parse(src);
		assert!(program.is_some(), "expected var to parse as an identifier");
		assert!(errors.is_empty(), "unexpected errors: {errors:?}");
		assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
	}

	#[test]
	fn optional_var_keyword_warns_when_followed_by_identifier() {
		let src = r#"
fn main() -> float {
	var x = 2.0;
	var var = 3.0;
	x + var
}
"#;
		let (program, errors, warnings) = parse(src);
		assert!(program.is_some(), "expected program");
		assert!(errors.is_empty(), "unexpected errors: {errors:?}");
		assert_eq!(warnings.len(), 2, "expected 2 warnings, got: {warnings:?}");
		assert!(warnings.iter().all(|w| w.message.contains("var")));
	}

	#[test]
	fn marienburg_example_parses_with_var_identifier() {
		let src = include_str!("../examples/marienburg.ulam");
		let (program, errors, warnings) = parse(src);
		assert!(program.is_some(), "expected marienburg.ulam to parse");
		assert!(errors.is_empty(), "unexpected errors: {errors:?}");
		assert!(
			warnings.iter().all(|w| !w.message.contains("var")),
			"`var = ...` must parse as an identifier binding, not the optional var keyword: {warnings:?}"
		);
}
}

#[cfg(test)]
mod diagnostic_tests {
	use super::conditional_assignment_hint;
	use chumsky::Parser as _;

	#[test]
	fn crocodile_conditional_assignment_gets_targeted_hint() {
		// Regression from the crocodile script in the device app.
		let source = "fn main(u: float) -> float = { r = 0.8; if (u < 0.2) { r = r * (u / 0.2); } r }";
		let errors = super::parser().parse(source).into_output_errors().1;
		assert!(!errors.is_empty(), "the crocodile-style conditional should fail to parse");
		assert!(errors.iter().any(|error| conditional_assignment_hint(source, error.span().end)), "parse errors should explain that the branch must yield a value: {errors:?}");
	}
}

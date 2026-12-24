use crate::ast::{Spanned, *};
use chumsky::{extra::Err, prelude::*};
pub use chumsky::Parser;

use crate::text::SourceMap;
use ariadne::{Color, Fmt, Label, Report, ReportKind, sources};
use chumsky::error::Rich;
use chumsky::span::SimpleSpan;

pub trait EmitParseError {
	fn emit(&self, source_map: &SourceMap);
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

		builder.finish().eprint(sources(source_map.sources())).unwrap();
	}
}

pub fn parser<'t>() -> impl Parser<'t, &'t str, Program<'t>, Err<Rich<'t, char>>> {
	let comment = just("--")
		.or(just("//"))
		.or(just("#"))
		.then(any().and_is(text::newline().not()).repeated())
		.ignored();

	let ws = choice((text::whitespace().at_least(1).ignored(), comment)).repeated().ignored();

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
		|ty: Recursive<chumsky::recursive::Direct<'t, '_, &'t str, Type, Err<Rich<'t, char>>>>| {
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
		let binding = id
			.padded_by(ws)
			.then_ignore(just('='))
			.then(expr.clone().padded_by(ws))
			.then_ignore(just(';'))
			.map(|(name, expr)| Statement::Binding { name, expr });

		let expr_stmt = expr.clone().padded_by(ws).then_ignore(just(';')).map(Statement::Expr);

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

	// FIXME: factorize
	let binding = id
		.padded_by(ws)
		.then_ignore(just('='))
		.then(expr.clone().padded_by(ws))
		.then_ignore(just(';'))
		.map(|(name, expr)| Statement::Binding { name, expr });

	let expr_stmt = expr.clone().padded_by(ws).then_ignore(just(';')).map(Statement::Expr);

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
		.then_ignore(just(';').padded_by(ws))
		.map(|(name, target)| Item::TypeAlias { name, target });

	choice((const_item, fn_item, type_alias))
		.map_with(span!())
		.repeated()
		.collect::<Vec<_>>()
		.padded_by(ws)
		.then_ignore(end())
		.map_with(|items, e| Program { items, span: e.span() })
}

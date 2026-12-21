pub mod span;
use std::fmt;
pub(crate) use span::{Span, Spanned};

#[derive(Debug, Clone, PartialEq)]
pub struct Type<'t> {
    pub kind: TypeKind<'t>,
    /// Preserves the user-facing alias or source name for Ariadne diagnostics
    pub alias: Option<&'t str>,
}

impl<'t> Type<'t> {
	pub const fn anonymous(kind: TypeKind<'t>) -> Self {
        Self { kind, alias: None }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypeKind<'t> {
	Unresolved,
	List(Box<Spanned<Type<'t>>>),
	Record(Vec<(&'t str, Spanned<Type<'t>>)>),
	Function {
		parameter_types: Vec<Spanned<Type<'t>>>,
		return_type: Box<Spanned<Type<'t>>>,
	},
	Bool,
	Integer,
	Float,
	String,
	CubicPath,
	Surface,
	Texture,
	Any,
	//Volume,
}

impl<'t> fmt::Display for Type<'t> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // If an alias name exists (e.g. "Vertex", "Point"), prefer it for primary display
        if let Some(alias) = self.alias {
            return write!(f, "{alias}");
        }

        write!(f, "{}", self.kind)
    }
}

impl<'t> fmt::Display for TypeKind<'t> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		use TypeKind::*;
		match self {
			Unresolved => { unreachable!(); /*write!(f, "<unresolved>")*/ },
			Integer => write!(f, "int"),
			Float => write!(f, "float"),
			Bool => write!(f, "bool"),
			String => write!(f, "string"),
			Function { .. } => write!(f, "fn"),
			Any => write!(f, "any"),
			List(ty) => write!(f, "[{}]", ty.inner),
			Record(fields) => {
				write!(f, "{{ ")?;
				for (i, (name, ty)) in fields.iter().enumerate() {
					if i > 0 {
						write!(f, ", ")?;
					}
					write!(f, "{}: {}", name, ty.inner)?;
				}
				write!(f, " }}")
			},
			CubicPath => write!(f, "CubicPath"),
			Surface => write!(f, "Surface"),
			Texture => write!(f, "Texture"),
		}
	}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
	// Pipeline
	Pipe,    // |>
	PipeMap, // |>>

	// Logical
	Or,  // ||
	And, // &&

	// Comparison
	Eq,    // ==
	NotEq, // !=
	Lt,    // <
	Lte,   // <=
	Gt,    // >
	Gte,   // >=

	// Arithmetic
	Add, // +
	Sub, // -
	Mul, // *
	Div, // /
	Mod, // %
}

impl BinaryOp {
	/// Returns the canonical source token representation of the operator.
	#[allow(dead_code)] pub const fn as_str(self) -> &'static str {
		match self {
			Self::Add => "+",
			Self::Sub => "-",
			Self::Mul => "*",
			Self::Div => "/",
			Self::Mod => "%",
			Self::Lt => "<",
			Self::Lte => "<=",
			Self::Gt => ">",
			Self::Gte => ">=",
			Self::Eq => "==",
			Self::NotEq => "!=",
			Self::And => "&&",
			Self::Or => "||",
			Self::Pipe => "|>",
			Self::PipeMap => "|>>",
		}
	}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
	Neg, // -
	Not, // !
}

impl UnaryOp {
	#[allow(dead_code)] pub const fn as_str(&self) -> &'static str {
		match self {
			Self::Neg => "-",
			Self::Not => "!",
		}
	}
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr<'t> {
	Bool(bool),
	Integer(i64),
	Float(f32),
	String(std::string::String),
	List(Vec<Spanned<Expr<'t>>>),
	Record(Vec<(&'t str, Spanned<Expr<'t>>)>),
	Ident(&'t str),
	Block(Block<'t>),
	Call {
		callee: Box<Spanned<Expr<'t>>>,
		args: Vec<CallArg<'t>>,
	},
	If {
		cond: Box<Spanned<Expr<'t>>>,
		then_branch: Spanned<Block<'t>>,
		else_branch: Spanned<Block<'t>>,
	},
	Closure {
		parameters: Vec<Parameter<'t>>,
		return_type: /*Option<*/Spanned<Type<'t>>/*>*/,
		body: Box<Spanned<Expr<'t>>>,
	},
	Unary {
		op: UnaryOp,
		operand: Box<Spanned<Expr<'t>>>,
	},
	Binary {
		op: BinaryOp,
		lhs: Box<Spanned<Expr<'t>>>,
		rhs: Box<Spanned<Expr<'t>>>,
	},
	FieldAccess {
		base: Box<Spanned<Expr<'t>>>,
		field: Spanned<&'t str>,
	},
	Index {
		base: Box<Spanned<Expr<'t>>>,
		index: Box<Spanned<Expr<'t>>>,
	},
}

#[derive(Debug, Clone, PartialEq)]
pub struct CallArg<'t> {
	pub name: Option<Spanned<&'t str>>,
	pub expr: Spanned<Expr<'t>>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Statement<'t> {
	Binding { name: &'t str, expr: Spanned<Expr<'t>> },
	Expr(Spanned<Expr<'t>>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Block<'t> {
	pub statements: Vec<Statement<'t>>,
	pub tail_expression: Box<Spanned<Expr<'t>>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Parameter<'t> {
	pub name: Spanned<&'t str>,
	pub ty: Spanned<Type<'t>>,
	pub default: Option<Spanned<Expr<'t>>>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Item<'t> {
	TypeAlias {
        name: Spanned<&'t str>,
        target: Spanned<Type<'t>>,
    },
	Binding {
		name: Spanned<&'t str>,
		ty: Option<Spanned<Type<'t>>>,
		expr: Spanned<Expr<'t>>,
	},
	FunctionDef {
		is_asset: bool,
		name: Spanned<&'t str>,
		parameters: Vec<Parameter<'t>>,
		return_type: Spanned<Type<'t>>,
		body: Spanned<Expr<'t>>,
	},
}

#[derive(Debug, Clone, PartialEq)]
pub struct Program<'t> {
	pub items: Vec<Spanned<Item<'t>>>,
	pub span: Span,
}

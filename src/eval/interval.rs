//! Conservative 3D affine-arithmetic evaluation and per-region AST pruning
//! for pure declarative SDF functions.
//!
//! For any axis-aligned 3D box, `Aff` tracks linear dependence on `(x, y, z)`
//! plus a non-negative rounding/nonlinearity error term `err`. Evaluating an
//! `Expr` over a box yields conservative `[lo, hi]` bounds and prunes provably
//! dead `if` branches and unused `let` bindings without any primitive-specific
//! special cases.

use std::{
	collections::{HashMap, HashSet},
	rc::Rc,
};

use crate::{
	ast::{span::Spanned, BinaryOp, Block, CallArg, Expr, Statement, UnaryOp},
	eval::{
		jit::{collect_fn_inner, compile_multi_module, excluded, FnInfo, JType, MultiCompiledFn, SVal},
		Value,
	},
	cubic_path::CubicPath,
};


mod affine;
mod pruner;
mod regions;

pub use affine::Aff;
use pruner::{AVal, Pruner};
pub use regions::{SdfRegionGrid, compile_sdf_regions};

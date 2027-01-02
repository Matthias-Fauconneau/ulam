mod checks;
mod strip;
#[cfg(test)]
mod tests;

pub use checks::{CallError, UnresolvedIdent, UnusedLocal, find_call_errors, find_unresolved_idents, find_unused_locals};
pub use strip::{RemovedItem, StripResult, find_used_items, strip_program};
use strip::skip_ws_and_comments;

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::ast::{BinaryOp, Block, Expr, Item, Parameter, Program, Statement, Type, TypeKind};
use crate::eval::{Environment, Value, error::find_similar};
use crate::signature::{format_function_type_signature, format_signature};
use crate::span::{Span, Spanned};
use crate::text::SourceMap;


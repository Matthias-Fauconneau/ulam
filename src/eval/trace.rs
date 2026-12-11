//! Opt-in interpreter tracing for performance analysis (set `ULAM_TRACE=1`).
//!
//! Collects per-`Expr`-variant evaluation counts and per-function inclusive
//! call counts/durations, printed to stderr at program exit. Used to decide
//! which functions are worth JIT-compiling (see `eval::jit`).

use std::{cell::RefCell, collections::HashMap, sync::OnceLock, time::Duration};

pub fn enabled() -> bool {
	static ENABLED: OnceLock<bool> = OnceLock::new();
	*ENABLED.get_or_init(|| std::env::var_os("ULAM_TRACE").is_some())
}

#[derive(Default)]
struct TraceData {
	expr_counts: [u64; 16],
	fn_counts: HashMap<String, u64>,
	fn_ns: HashMap<String, u128>,
}

thread_local! {
	static DATA: RefCell<TraceData> = RefCell::new(TraceData::default());
}

pub const EXPR_KINDS: [&str; 16] = [
	"Bool", "Integer", "Float", "String", "List", "Record", "Ident", "Block",
	"Call", "If", "Closure", "Unary", "Binary", "FieldAccess", "Index", "reserved",
];

#[inline]
pub fn record_expr(kind: usize) {
	if enabled() {
		DATA.with(|data| data.borrow_mut().expr_counts[kind] += 1);
	}
}

pub struct InvokeGuard {
	name: Option<String>,
}

impl InvokeGuard {
	pub fn start(name: Option<String>) -> Self {
		Self {
			name: if enabled() { name } else { None },
		}
	}

	pub fn finish(self, duration: Duration) {
		if let Some(name) = self.name {
			DATA.with(|data| {
				let mut data = data.borrow_mut();
				*data.fn_counts.entry(name.clone()).or_default() += 1;
				*data.fn_ns.entry(name).or_default() += duration.as_nanos();
			});
		}
	}
}

pub fn print_report() {
	if !enabled() {
		return;
	}
	DATA.with(|data| {
		let data = data.borrow();
		eprintln!("--- ulam trace (ULAM_TRACE) ---");
		eprintln!("Expr evaluations by kind:");
		let total: u64 = data.expr_counts.iter().sum();
		for (kind, count) in EXPR_KINDS.iter().zip(data.expr_counts.iter()) {
			if *count > 0 {
				eprintln!("  {kind:<12} {count:>12} ({:.1}%)", *count as f64 * 100.0 / total.max(1) as f64);
			}
		}
		let mut rows: Vec<(&String, &u64, &u128)> = data.fn_counts.iter().map(|(name, count)| (name, count, data.fn_ns.get(name).unwrap_or(&0))).collect();
		rows.sort_by_key(|(_, _, ns)| std::cmp::Reverse(**ns));
		eprintln!("Functions by inclusive time (top 30):");
		for (name, count, ns) in rows.iter().take(30) {
			eprintln!("  {name:<28} calls={count:>10} total={:.3}s avg={:.2}us", **ns as f64 / 1e9, **ns as f64 / (**count as f64) / 1e3);
		}
	});
}

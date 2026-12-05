use super::{Type, TypeError, span::{Span, Spanned}, Value, Result, TypeKind, nospan};

pub trait FromValue<'t>: Sized {
	// Expected static type representation for mismatch diagnostics.
    fn expected_type() -> Type<'t>;
	fn from_value(value: &Value<'t>, span: Span) -> Result<'t, Self>;
}

impl<'t> FromValue<'t> for f32 {
	fn expected_type() -> Type<'t> { Type{kind:TypeKind::Float, alias:Some("f32")} }
	fn from_value(value: &Value<'t>, span: Span) -> Result<'t, Self> { value.as_float(span) }
}

impl<'t> FromValue<'t> for u64 {
	fn expected_type() -> Type<'t> { Type{kind:TypeKind::Integer, alias:Some("u64")} }
	fn from_value(value: &Value<'t>, span: Span) -> Result<'t, Self> { value.as_int(span).map(|i| i as u64) }
}

impl<'t> FromValue<'t> for i64 {
	fn expected_type() -> Type<'t> { Type{kind:TypeKind::Integer, alias:Some("i64")} }
	fn from_value(value: &Value<'t>, span: Span) -> Result<'t, Self> { value.as_int(span) }
}

impl<'t> FromValue<'t> for usize {
	fn expected_type() -> Type<'t> { Type{kind:TypeKind::Integer, alias:Some("usize")} }
	fn from_value(value: &Value<'t>, span: Span) -> Result<'t, Self> {
		let i = value.as_int(span)?;
		if i < 0 {
			return Err(TypeError::Mismatch {
				expected: nospan(Self::expected_type()),
				actual: Spanned::new(value.type_of(), span),
			});
		}
		Ok(i as usize)
	}
}

impl<'t> FromValue<'t> for bool {
	fn expected_type() -> Type<'t> { Type{kind:TypeKind::Bool, alias:Some("bool")} }
	fn from_value(value: &Value<'t>, span: Span) -> Result<'t, Self> { value.as_bool(span) }
}

impl<'t> FromValue<'t> for String {
	fn expected_type() -> Type<'t> { Type{kind:TypeKind::String, alias:Some("string")} }
	fn from_value(value: &Value<'t>, span: Span) -> Result<'t, Self> { value.as_string(span) }
}

impl<'t> FromValue<'t> for Value<'t> {
	fn expected_type() -> Type<'t> { Type{kind:TypeKind::Unresolved, alias:Some("Value")} }
	fn from_value(value: &Value<'t>, _: Span) -> Result<'t, Self> { Ok(value.clone()) }
}

impl<'t, T: FromValue<'t>> FromValue<'t> for Vec<T> {
	fn expected_type() -> Type<'t> {
        Type {
            alias: None,
            kind: TypeKind::List(Box::new(nospan(T::expected_type()))),
        }
    }
	fn from_value(value: &Value<'t>, span: Span) -> Result<'t, Self> {
		match value {
			Value::List(list) => list.iter().map(|e| T::from_value(e, span)).collect(),
			other => Err(TypeError::Mismatch {
				expected: nospan(Self::expected_type()),
				actual: Spanned::new(other.type_of(), span),
			}),
		}
	}
}

pub fn get<'a, 't>(fields: &'a [(&'t str, Value<'t>)], field_name: &str) -> Option<&'a Value<'t>> {
	fields.iter().find(|(k, _)| *k == field_name).map(|(_, v)| v)
}
pub fn extract<'t, T: FromValue<'t>>(fields: &Vec<(&'t str, Value<'t>)>, field_name: &'t str, span: Span) -> Result<'t, T> {
	T::from_value(
		get(fields, field_name).ok_or_else(|| {
			let available = fields.iter().map(|(k, _)| k).copied().collect::<Vec<_>>();
			TypeError::MissingField {
				field_name,
				similar: super::error::find_similar(field_name, &available),
				available,
				base_span: span,
				field_span: span,
			}
		})?,
		span,
	)
}
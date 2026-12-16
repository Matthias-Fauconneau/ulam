; Comments
(comment) @comment

; Keywords
[
  "type"
  "let"
] @keyword

"fn" @keyword.function

[
  "if"
  "else"
] @keyword.conditional

; Types
(primitive_type) @type.builtin
(type_identifier) @type
(type_alias name: (type_identifier) @type.definition)

; Functions
(function_definition name: (identifier) @function)
(call_expression
  function: (identifier) @function.call)
((call_expression
  function: (identifier) @function.builtin)
 (#match? @function.builtin "^(sin|cos|tan|asin|acos|atan2|sqrt|abs|exp|ln|floor|ceil|round|fract|int|range|len|rand|noise|worley|place|spline|eval_frame|eval_tangent_frame|material|combine|gridmesh)$"))

; Parameters, fields, and bindings
(parameter name: (identifier) @variable.parameter)
(record_type_field name: (identifier) @variable.member)
(record_field name: (identifier) @variable.member)
(named_argument name: (identifier) @variable.member)
(field_expression field: (identifier) @variable.member)
(let_declaration name: (identifier) @constant)
(binding_statement name: (identifier) @variable)

; Literals
(boolean_literal) @boolean
(integer_literal) @number
(float_literal) @number.float

; Operators
[
  "|>"
  "|>>"
  "->"
  "||"
  "&&"
  "=="
  "!="
  "<"
  "<="
  ">"
  ">="
  "+"
  "-"
  "*"
  "/"
  "%"
  "!"
  "="
] @operator

; Punctuation
[
  "("
  ")"
  "["
  "]"
  "{"
  "}"
] @punctuation.bracket

[
  ","
  ":"
  ";"
  "."
] @punctuation.delimiter

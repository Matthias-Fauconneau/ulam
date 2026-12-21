/// <reference types="tree-sitter-cli/dsl" />
// @ts-check

const PREC = {
  PIPELINE: 1,
  OR: 2,
  AND: 3,
  EQUALITY: 4,
  RELATIONAL: 5,
  ADDITIVE: 6,
  MULTIPLICATIVE: 7,
  UNARY: 8,
  POSTFIX: 9,
};

module.exports = grammar({
  name: 'ulam',

  extras: $ => [
    /\s/,
    $.comment,
  ],

  word: $ => $.identifier,

  rules: {
    source_file: $ => repeat($._item),

    comment: $ => token(choice(
      seq('//', /[^\n]*/),
      seq('--', /[^\n]*/),
      seq('#', /[^\n]*/),
    )),

    _item: $ => choice(
      $.type_alias,
      $.let_declaration,
      $.function_definition,
    ),

    type_alias: $ => seq(
      'type',
      field('name', $.type_identifier),
      '=',
      field('type', $._type),
      ';',
    ),

    let_declaration: $ => seq(
      'let',
      field('name', $.identifier),
      optional(seq(':', field('type', $._type))),
      '=',
      field('value', $._expression),
      optional(';'),
    ),

    function_definition: $ => seq(
      'fn',
      field('name', $.identifier),
      field('parameters', $.parameter_list),
      '->',
      field('return_type', $._type),
      choice(
        seq('=', field('body', $._expression), optional(';')),
        field('body', $.block),
      ),
    ),

    parameter_list: $ => seq(
      '(',
      optional(seq(
        $.parameter,
        repeat(seq(',', $.parameter)),
        optional(','),
      )),
      ')',
    ),

    parameter: $ => seq(
      field('name', $.identifier),
      ':',
      field('type', $._type),
      optional(seq('=', field('default', $._expression))),
    ),

    _type: $ => choice(
      $.primitive_type,
      $.function_type,
      $.list_type,
      $.record_type,
      $.type_identifier,
    ),

    primitive_type: $ => choice(
      'bool',
      'int',
      'float',
      'CubicPath',
      'Surface',
    ),

    type_identifier: $ => $.identifier,

    list_type: $ => seq('[', $._type, ']'),

    record_type: $ => seq(
      '(',
      optional(seq(
        $.record_type_field,
        repeat(seq(',', $.record_type_field)),
        optional(','),
      )),
      ')',
    ),

    record_type_field: $ => seq(
      field('name', $.identifier),
      ':',
      field('type', $._type),
    ),

    function_type: $ => seq(
      'fn',
      '(',
      optional(seq(
        $._type,
        repeat(seq(',', $._type)),
        optional(','),
      )),
      ')',
      '->',
      field('return_type', $._type),
    ),

    block: $ => seq(
      '{',
      repeat($._statement),
      field('tail', $._expression),
      '}',
    ),

    _statement: $ => choice(
      $.binding_statement,
      $.expression_statement,
    ),

    binding_statement: $ => seq(
      field('name', $.identifier),
      '=',
      field('value', $._expression),
      ';',
    ),

    expression_statement: $ => seq(
      $._expression,
      ';',
    ),

    _expression: $ => choice(
      $.binary_expression,
      $.unary_expression,
      $.call_expression,
      $.field_expression,
      $.index_expression,
      $.if_expression,
      $.closure_expression,
      $.block,
      $.record_literal,
      $.list_literal,
      $.parenthesized_expression,
      $.boolean_literal,
      $.float_literal,
      $.integer_literal,
      $.identifier,
    ),

    binary_expression: $ => {
      const table = [
        [PREC.PIPELINE, choice('|>', '|>>')],
        [PREC.OR, '||'],
        [PREC.AND, '&&'],
        [PREC.EQUALITY, choice('==', '!=')],
        [PREC.RELATIONAL, choice('<', '<=', '>', '>=')],
        [PREC.ADDITIVE, choice('+', '-')],
        [PREC.MULTIPLICATIVE, choice('*', '/', '%')],
      ];

      return choice(...table.map(([precedence, operator]) =>
        prec.left(precedence, seq(
          field('left', $._expression),
          field('operator', operator),
          field('right', $._expression),
        ))
      ));
    },

    unary_expression: $ => prec.right(PREC.UNARY, seq(
      field('operator', choice('-', '!')),
      field('operand', $._expression),
    )),

    call_expression: $ => prec(PREC.POSTFIX, seq(
      field('function', $._expression),
      field('arguments', $.argument_list),
    )),

    argument_list: $ => seq(
      '(',
      optional(seq(
        $._argument,
        repeat(seq(',', $._argument)),
        optional(','),
      )),
      ')',
    ),

    _argument: $ => choice(
      $.named_argument,
      $._expression,
    ),

    named_argument: $ => seq(
      field('name', $.identifier),
      ':',
      field('value', $._expression),
    ),

    field_expression: $ => prec(PREC.POSTFIX, seq(
      field('value', $._expression),
      '.',
      field('field', $.identifier),
    )),

    index_expression: $ => prec(PREC.POSTFIX, seq(
      field('value', $._expression),
      '[',
      field('index', $._expression),
      ']',
    )),

    if_expression: $ => seq(
      'if',
      field('condition', $._expression),
      field('consequence', $.block),
      'else',
      field('alternative', choice($.block, $.if_expression)),
    ),

    closure_expression: $ => seq(
      'fn',
      field('parameters', $.parameter_list),
      '->',
      field('return_type', $._type),
      field('body', $._expression),
    ),

    record_literal: $ => seq(
      '(',
      optional(seq(
        $.record_field,
        repeat(seq(',', $.record_field)),
        optional(','),
      )),
      ')',
    ),

    record_field: $ => seq(
      field('name', $.identifier),
      ':',
      field('value', $._expression),
    ),

    list_literal: $ => seq(
      '[',
      optional(seq(
        $._expression,
        repeat(seq(',', $._expression)),
        optional(','),
      )),
      ']',
    ),

    parenthesized_expression: $ => seq(
      '(',
      $._expression,
      ')',
    ),

    boolean_literal: $ => choice('true', 'false'),

    float_literal: $ => token(/[0-9]+\.[0-9]*/),

    integer_literal: $ => token(/[0-9]+/),

    identifier: $ => /[a-zA-Z_][a-zA-Z0-9_]*/,
  },
});

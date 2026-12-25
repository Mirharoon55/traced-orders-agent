"""A tool for exact arithmetic: a small model gets the last digit of a division wrong."""

import ast
import operator

TOOL = {"type": "function", "function": {
    "name": "calculate",
    "description": "Work out a calculation exactly. Only numbers and + - * / ( ) are allowed, for example (120.50 + 80) / 3.",
    "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}}

_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
              ast.USub: operator.neg, ast.UAdd: operator.pos}


def calculate(expression: str) -> str:
    """Never uses eval(): the text comes from a model."""
    if len(expression) > 200:
        raise ValueError("The expression is too long.")
    try:
        value = _value(ast.parse(expression.replace(",", "").strip(), mode="eval").body)
    except SyntaxError:
        raise ValueError("That is not a calculation. Use only numbers and + - * / ( ).") from None
    except ZeroDivisionError:
        raise ValueError("Division by zero.") from None
    return f"{value:.12g}"


def _value(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_value(node.left), _value(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_value(node.operand))
    raise ValueError("Use only numbers and + - * / ( ).")

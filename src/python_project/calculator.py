"""Safe arithmetic expression evaluator for the web calculator."""

from __future__ import annotations

import ast
import operator
from typing import Callable

Number = int | float


class CalculationError(ValueError):
    """Raised when an expression cannot be safely evaluated."""


_BINARY_OPS: dict[type[ast.operator], Callable[[Number, Number], Number]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Number], Number]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MAX_EXPONENT = 1000
_MAX_EXPRESSION_LENGTH = 256


def _eval_node(node: ast.AST) -> Number:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalculationError("Only numeric values are allowed.")
        return node.value

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise CalculationError("Unsupported unary operator.")
        return op_fn(_eval_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise CalculationError("Unsupported operator.")

        left = _eval_node(node.left)
        right = _eval_node(node.right)

        if isinstance(node.op, (ast.Div, ast.Mod)) and right == 0:
            raise CalculationError("Cannot divide by zero.")

        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_EXPONENT:
                raise CalculationError("Exponent is too large.")
            if left == 0 and right < 0:
                raise CalculationError("Cannot raise zero to a negative power.")

        result = op_fn(left, right)
        if isinstance(result, complex):
            raise CalculationError("Complex results are not supported.")
        return result

    raise CalculationError("Unsupported expression syntax.")


def evaluate_expression(expression: str) -> Number:
    """Safely evaluate a standard arithmetic expression string."""
    if not isinstance(expression, str):
        raise CalculationError("Expression must be a string.")

    cleaned = expression.strip()
    if not cleaned:
        raise CalculationError("Expression cannot be empty.")
    if len(cleaned) > _MAX_EXPRESSION_LENGTH:
        raise CalculationError("Expression is too long.")

    normalized = (
        cleaned.replace("^", "**")
        .replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
    )

    try:
        tree = ast.parse(normalized, mode="eval")
        return _eval_node(tree)
    except CalculationError:
        raise
    except ZeroDivisionError as exc:
        raise CalculationError("Cannot divide by zero.") from exc
    except OverflowError as exc:
        raise CalculationError("Result is too large.") from exc
    except SyntaxError as exc:
        raise CalculationError("Invalid mathematical expression.") from exc


def format_result(value: Number) -> str:
    """Format a numeric result cleanly for display."""
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return f"{value:.12g}"
    return str(value)

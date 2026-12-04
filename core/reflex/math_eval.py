"""VICTOR — Strict AST Math Evaluator & Spoken Math Normalizer.

Stage 2A: Deterministic, sub-millisecond mathematical evaluation.
NEVER uses eval(), exec(), or compile(). Enforces strict AST node
allowlists, expression complexity limits, and exponent/magnitude bounds.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any, Callable

MAX_EXPR_LENGTH = 256
MAX_AST_NODES = 64
MAX_AST_DEPTH = 16
MAX_EXPONENT = 100
MAX_POWER_BASE = 1_000_000.0
MAX_RESULT_MAGNITUDE = 1e100
MAX_ROUND_DIGITS = 12

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_ALLOWED_FUNCTIONS: dict[str, tuple[Callable[..., Any], int, int]] = {
    "sqrt": (math.sqrt, 1, 1),
    "abs": (abs, 1, 1),
    "round": (round, 1, 2),
    "floor": (math.floor, 1, 1),
    "ceil": (math.ceil, 1, 1),
    "min": (min, 1, 8),
    "max": (max, 1, 8),
    "pow": (pow, 2, 2),
}

_UNSAFE_TOKENS = (
    "__import__",
    "__class__",
    "__subclasses__",
    "__builtins__",
    "__globals__",
    "lambda",
    "exec",
    "eval",
    "open(",
    "import ",
)

_NUMBER_OR_GROUP = r"(\([^()]+\)|-?\d+(?:\.\d+)?)"
_SPOKEN_PERCENT_RE = re.compile(
    rf"\b(\d+(?:\.\d+)?)\s*(?:percent|%)\s+of\s+{_NUMBER_OR_GROUP}"
    r"(?:\s*(?:percent|%)(?!\s*(?:\d|\(|pi\b|e\b|(?:sqrt|abs|round|floor|ceil|min|max|pow)\s*\()))?",
    re.IGNORECASE,
)
_SPOKEN_SQRT_RE = re.compile(
    rf"\b(?:the\s+)?square\s+root\s+of\s+{_NUMBER_OR_GROUP}",
    re.IGNORECASE,
)
_SPOKEN_POWER_RE = re.compile(r"\bto\s+the\s+power\s+of\b", re.IGNORECASE)
_SPOKEN_WORD_X_RE = re.compile(r"(?<=\d|\))\s+x\s+(?=\d|\()", re.IGNORECASE)
_QUESTION_WRAPPER_RE = re.compile(
    r"^(?:what(?:'s|\s+is)?|calculate|compute|evaluate|solve)\s+",
    re.IGNORECASE,
)


def has_unsafe_code_tokens(text: str) -> bool:
    """Return True if raw input contains obvious Python code-injection tokens."""
    lowered = text.lower()
    return any(tok in lowered for tok in _UNSAFE_TOKENS)


def normalize_math_expression(text: str) -> str:
    """Convert symbolic and common spoken STT math phrases into AST-parseable Python math."""
    expr = text.strip()
    expr = _QUESTION_WRAPPER_RE.sub("", expr).strip()
    expr = expr.rstrip("?.!,").strip()

    # Convert "X percent of Y" / "X% of Y" before arithmetic word substitutions
    while True:
        updated = _SPOKEN_PERCENT_RE.sub(r"((\1 / 100.0) * \2)", expr)
        if updated == expr:
            break
        expr = updated

    # Convert "square root of X"
    while True:
        updated = _SPOKEN_SQRT_RE.sub(r"sqrt(\1)", expr)
        if updated == expr:
            break
        expr = updated

    expr = _SPOKEN_POWER_RE.sub(" ** ", expr)
    expr = re.sub(r"\bmultiplied\s+by\b", " * ", expr, flags=re.IGNORECASE)
    expr = re.sub(r"\bdivided\s+by\b", " / ", expr, flags=re.IGNORECASE)
    expr = re.sub(r"\btimes\b", " * ", expr, flags=re.IGNORECASE)
    expr = re.sub(r"\bplus\b", " + ", expr, flags=re.IGNORECASE)
    expr = re.sub(r"\bminus\b", " - ", expr, flags=re.IGNORECASE)
    expr = _SPOKEN_WORD_X_RE.sub(" * ", expr)
    expr = expr.replace("^", "**")
    expr = re.sub(r"\s+", " ", expr).strip()
    return expr


def _safe_power(base: float, exponent: float) -> float:
    """Compute base ** exponent with strict exponent and magnitude bounds."""
    if not (math.isfinite(base) and math.isfinite(exponent)):
        raise ValueError("Non-finite operand in exponentiation.")
    if abs(exponent) > MAX_EXPONENT:
        raise ValueError(f"Exponent {exponent} exceeds safe bound (+/-{MAX_EXPONENT}).")
    if abs(base) > MAX_POWER_BASE and abs(exponent) > 10:
        raise ValueError("Base and exponent magnitude exceed safe computational bounds.")
    if base == 0 and exponent < 0:
        raise ValueError("Zero cannot be raised to a negative power.")
    if base < 0 and not float(exponent).is_integer():
        raise ValueError("Negative base with fractional exponent is not supported.")

    result = base**exponent
    if isinstance(result, complex) or not math.isfinite(result) or abs(result) > MAX_RESULT_MAGNITUDE:
        raise ValueError("Exponentiation result exceeds safe numerical bounds.")
    return float(result)


class SafeMathEvaluator:
    """Strict AST-only mathematical expression evaluator."""

    def evaluate(self, raw_expression: str) -> int | float:
        """Normalize and safely evaluate a mathematical expression.

        Raises:
            ValueError: If syntax is invalid, disallowed AST nodes are present,
                bounds are exceeded, or a math domain/zero-division error occurs.
        """
        if not isinstance(raw_expression, str):
            raise ValueError("Expression must be a string.")
        if has_unsafe_code_tokens(raw_expression):
            raise ValueError("Disallowed expression token detected.")

        expr = normalize_math_expression(raw_expression)
        if not expr:
            raise ValueError("Empty math expression.")
        if len(expr) > MAX_EXPR_LENGTH:
            raise ValueError(f"Expression exceeds max length ({MAX_EXPR_LENGTH} chars).")

        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"Invalid mathematical expression: {exc.msg}") from exc

        node_count = sum(1 for _ in ast.walk(tree))
        if node_count > MAX_AST_NODES:
            raise ValueError(f"Expression AST exceeds node limit ({MAX_AST_NODES}).")

        value = self._eval_node(tree.body, depth=1)
        if not math.isfinite(value) or abs(value) > MAX_RESULT_MAGNITUDE:
            raise ValueError("Result is non-finite or exceeds numerical bounds.")

        if isinstance(value, float) and value.is_integer() and abs(value) <= 1e15:
            return int(value)
        return value

    def _eval_node(self, node: ast.AST, depth: int) -> float:
        if depth > MAX_AST_DEPTH:
            raise ValueError(f"Expression nesting exceeds max depth ({MAX_AST_DEPTH}).")

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"Disallowed constant type: {type(node.value).__name__}")
            val = float(node.value)
            if not math.isfinite(val):
                raise ValueError("Non-finite constant.")
            return val

        if isinstance(node, ast.Name):
            key = node.id.lower()
            if key not in _ALLOWED_CONSTANTS:
                raise ValueError(f"Disallowed identifier: '{node.id}'")
            return float(_ALLOWED_CONSTANTS[key])

        if isinstance(node, ast.UnaryOp):
            op_fn = _UNARY_OPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")
            return float(op_fn(self._eval_node(node.operand, depth + 1)))

        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left, depth + 1)
            right = self._eval_node(node.right, depth + 1)

            if isinstance(node.op, ast.Pow):
                return _safe_power(left, right)

            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ValueError("Division by zero is undefined.")

            bin_fn = _BINARY_OPS.get(type(node.op))
            if bin_fn is None:
                raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}")
            result = float(bin_fn(left, right))
            if not math.isfinite(result) or abs(result) > MAX_RESULT_MAGNITUDE:
                raise ValueError("Arithmetic result exceeds numerical bounds.")
            return result

        if isinstance(node, ast.Call):
            if node.keywords:
                raise ValueError("Keyword arguments are not permitted in math functions.")
            if not isinstance(node.func, ast.Name):
                raise ValueError("Dynamic or attribute function calls are not permitted.")

            fn_name = node.func.id.lower()
            spec = _ALLOWED_FUNCTIONS.get(fn_name)
            if spec is None:
                raise ValueError(f"Disallowed function call: '{node.func.id}'")

            fn, min_args, max_args = spec
            if not (min_args <= len(node.args) <= max_args):
                raise ValueError(
                    f"Function '{fn_name}' expects {min_args}..{max_args} args, got {len(node.args)}."
                )

            args = [self._eval_node(arg, depth + 1) for arg in node.args]
            if fn_name == "sqrt" and args[0] < 0:
                raise ValueError("Square root of a negative number is not supported.")
            if fn_name == "pow":
                return _safe_power(args[0], args[1])
            if fn_name == "round":
                if len(args) == 2:
                    if not float(args[1]).is_integer() or abs(int(args[1])) > MAX_ROUND_DIGITS:
                        raise ValueError("round() digits must be an integer within [-12, 12].")
                    return float(round(args[0], int(args[1])))
                return float(round(args[0]))

            return float(fn(*args))

        raise ValueError(f"Disallowed syntax element: {type(node).__name__}")

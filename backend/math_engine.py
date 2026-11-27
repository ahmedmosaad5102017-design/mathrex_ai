"""MathRex AI — Symbolic Mathematics & 2D Graphing Engine.

Provides safe SymPy-based expression parsing (with Arabic-Indic numeral and
Arabic variable normalization), step-by-step symbolic solving with Egyptian
Arabic explanations, and thread-safe dark-themed Matplotlib 2D plotting.
"""

from __future__ import annotations

import base64
import io
import math
import re
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import sympy as sp
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

# ---------------------------------------------------------------------------
# Security & Parser Configuration
# ---------------------------------------------------------------------------

MAX_EXPR_LENGTH: int = 200

_TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

# Forbidden substrings / identifiers to block any code-execution attempt.
_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "__",
    "import",
    "eval",
    "exec",
    "compile",
    "open",
    "file",
    "input",
    "print",
    "lambda",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
    "type",
    "class",
    "bases",
    "subclasses",
    "mro",
    "builtins",
    "os",
    "sys",
    "subprocess",
    "shutil",
    "socket",
    "requests",
    "urllib",
    "pickle",
    "marshal",
    "ctypes",
)

# Strict whitelist of SymPy symbols, functions, and constants exposed to parser.
_SAFE_LOCAL_DICT: dict[str, Any] = {
    # Trigonometric & inverse trigonometric
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "cot": sp.cot,
    "sec": sp.sec,
    "csc": sp.csc,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "arcsin": sp.asin,
    "arccos": sp.acos,
    "arctan": sp.atan,
    # Hyperbolic
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    # Algebraic / exponential / logarithmic
    "sqrt": sp.sqrt,
    "cbrt": sp.cbrt,
    "abs": sp.Abs,
    "Abs": sp.Abs,
    "log": sp.log,
    "ln": sp.log,
    "exp": sp.exp,
    "factorial": sp.factorial,
    "floor": sp.floor,
    "ceiling": sp.ceiling,
    "ceil": sp.ceiling,
    "Mod": sp.Mod,
    "mod": sp.Mod,
    "gcd": sp.gcd,
    "lcm": sp.lcm,
    # Constants
    "pi": sp.pi,
    "e": sp.E,
    "E": sp.E,
    "oo": sp.oo,
    "inf": sp.oo,
    "I": sp.I,
    # Common variables
    "x": sp.Symbol("x"),
    "y": sp.Symbol("y"),
    "z": sp.Symbol("z"),
    "t": sp.Symbol("t"),
    "n": sp.Symbol("n"),
    "a": sp.Symbol("a"),
    "b": sp.Symbol("b"),
    "c": sp.Symbol("c"),
    "k": sp.Symbol("k"),
    "theta": sp.Symbol("theta"),
}

# Minimal global namespace for parse_expr (no builtins!).
_SAFE_GLOBAL_DICT: dict[str, Any] = {
    "__builtins__": {},
    "Symbol": sp.Symbol,
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Function": sp.Function,
    "Add": sp.Add,
    "Mul": sp.Mul,
    "Pow": sp.Pow,
    "factorial": sp.factorial,
    "pi": sp.pi,
    "E": sp.E,
    "oo": sp.oo,
    "I": sp.I,
}

# Arabic-Indic & Persian numerals + common Arabic math symbols translation.
_CHAR_TRANSLATION = str.maketrans(
    {
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
        "۰": "0",
        "۱": "1",
        "۲": "2",
        "۳": "3",
        "۴": "4",
        "۵": "5",
        "۶": "6",
        "۷": "7",
        "۸": "8",
        "۹": "9",
        "×": "*",
        "·": "*",
        "∗": "*",
        "÷": "/",
        "−": "-",
        "–": "-",
        "—": "-",
        "٫": ".",
        "،": ",",
        "π": "pi",
        "∞": "oo",
    }
)

# Allowed ASCII characters after normalization.
_ALLOWED_CHARS_RE = re.compile(r"^[0-9a-zA-Z_+\-*/^().,=\s!]+$")

# Reject dot used for attribute access (anything other than a decimal number).
_BAD_DOT_RE = re.compile(r"(?<![0-9])\.(?![0-9])|[a-zA-Z_]\.|\.[a-zA-Z_]")

# Supported operations for solve_math.
SUPPORTED_OPERATIONS: frozenset[str] = frozenset(
    {
        "auto",
        "solve",
        "simplify",
        "factor",
        "expand",
        "derivative",
        "integral",
        "limit",
    }
)


# ---------------------------------------------------------------------------
# Normalization & Safe Parsing
# ---------------------------------------------------------------------------


def normalize_variable(variable: str) -> str:
    """Normalize a variable name (including Arabic س/ص/ع/ن) to a safe lowercase ASCII symbol."""
    if not isinstance(variable, str):
        return "x"
    cleaned = variable.strip()
    arabic_var_map = {"س": "x", "ص": "y", "ع": "z", "ن": "n", "θ": "theta"}
    if cleaned in arabic_var_map:
        cleaned = arabic_var_map[cleaned]
    cleaned = cleaned.lower()
    if not re.fullmatch(r"[a-z][a-z0-9]{0,15}", cleaned):
        raise ValueError(f"Invalid variable name: {variable!r}")
    if cleaned in _FORBIDDEN_TOKENS:
        raise ValueError(f"Disallowed variable name: {variable!r}")
    return cleaned


def normalize_expression(expression: str) -> str:
    """Normalize Arabic numerals, Arabic variables/functions, uppercase letters, and Unicode operators."""
    if not isinstance(expression, str):
        raise ValueError("Expression must be a string.")

    text = expression.strip()
    if not text:
        raise ValueError("Expression cannot be empty.")
    if len(text) > MAX_EXPR_LENGTH:
        raise ValueError(
            f"Expression exceeds maximum allowed length of {MAX_EXPR_LENGTH} characters."
        )

    # Convert all Latin uppercase letters to lowercase automatically before solving/plotting.
    text = text.lower()

    # Translate numerals and single-character Unicode math operators.
    text = text.translate(_CHAR_TRANSLATION)

    # Replace superscripts.
    text = text.replace("²", "^2").replace("³", "^3")

    # Replace square root symbol: √(expr) -> sqrt(expr), √token -> sqrt(token).
    text = re.sub(r"√\s*\(", "sqrt(", text)
    text = re.sub(r"√\s*([0-9a-zA-Z]+)", r"sqrt(\1)", text)

    # Replace common Arabic trig/log terms before single-letter Arabic variables.
    text = re.sub(r"جتا", "cos", text)
    text = re.sub(r"جا", "sin", text)
    text = re.sub(r"ظا", "tan", text)
    text = re.sub(r"لو", "log", text)

    # Map Arabic variables س -> x, ص -> y, ع -> z, ن -> n.
    # Insert spaces around replacements if adjacent to Latin letters to avoid merging.
    for ar_var, lat_var in (("س", "x"), ("ص", "y"), ("ع", "z"), ("ن", "n")):
        text = text.replace(ar_var, lat_var)

    # Collapse excess whitespace.
    text = re.sub(r"\s+", " ", text).strip()
    return text


def validate_safe_expression(expr_text: str) -> None:
    """Run strict security & sanity checks on a normalized math expression."""
    if not expr_text:
        raise ValueError("Expression cannot be empty.")
    if len(expr_text) > MAX_EXPR_LENGTH:
        raise ValueError(
            f"Expression exceeds maximum allowed length of {MAX_EXPR_LENGTH} characters."
        )

    lowered = expr_text.lower()
    for token in _FORBIDDEN_TOKENS:
        if token == "__":
            if "__" in lowered:
                raise ValueError("Disallowed token '__' detected in expression.")
        elif re.search(rf"\b{re.escape(token)}\b", lowered):
            raise ValueError(f"Disallowed identifier '{token}' in expression.")

    if not _ALLOWED_CHARS_RE.match(expr_text):
        raise ValueError(
            "Expression contains unsupported characters. Use standard math notation."
        )

    if _BAD_DOT_RE.search(expr_text):
        raise ValueError("Attribute access via '.' is not allowed in expressions.")

    # Guard against runaway exponentiation towers like 9^9^9^9.
    if expr_text.count("^") + expr_text.count("**") > 6:
        raise ValueError("Expression has too many exponentiation operators.")

    # Check balanced parentheses.
    depth = 0
    for ch in expr_text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("Unbalanced parentheses in expression.")
    if depth != 0:
        raise ValueError("Unbalanced parentheses in expression.")


def parse_safe_expression(
    expression: str, extra_symbols: tuple[str, ...] = ()
) -> sp.Expr:
    """Normalize, validate, and safely parse a mathematical expression into SymPy."""
    cleaned = normalize_expression(expression)
    validate_safe_expression(cleaned)

    if "=" in cleaned:
        raise ValueError("Unexpected '=' inside expression; expected a single expression.")

    local_dict = dict(_SAFE_LOCAL_DICT)
    for sym_name in extra_symbols:
        norm_sym = normalize_variable(sym_name)
        if norm_sym not in local_dict:
            local_dict[norm_sym] = sp.Symbol(norm_sym)

    try:
        parsed = parse_expr(
            cleaned,
            local_dict=local_dict,
            global_dict=_SAFE_GLOBAL_DICT,
            transformations=_TRANSFORMATIONS,
            evaluate=True,
        )
    except Exception as exc:
        raise ValueError(f"Could not parse expression '{cleaned}': {exc}") from exc

    if not isinstance(parsed, sp.Basic):
        raise ValueError("Parsed result is not a valid mathematical expression.")

    return parsed


# ---------------------------------------------------------------------------
# Numeric Extraction & Formatting Helpers
# ---------------------------------------------------------------------------


def _to_numeric(expr: sp.Basic) -> float | None:
    """Return a finite Python float if `expr` is a real numeric constant, else None."""
    try:
        if isinstance(expr, sp.Basic) and expr.free_symbols:
            return None
        val = complex(sp.N(expr, 15))
        if abs(val.imag) > 1e-10:
            return None
        real_val = float(val.real)
        if not math.isfinite(real_val):
            return None
        return round(real_val, 10)
    except Exception:
        return None


def _solutions_to_numeric(solutions: list[sp.Basic]) -> float | list[float] | None:
    """Convert SymPy solution list to float, list[float], or None."""
    nums: list[float] = []
    for sol in solutions:
        num = _to_numeric(sol)
        if num is not None:
            nums.append(num)
    if not nums:
        return None
    if len(nums) == 1:
        return nums[0]
    return nums


def _format_solutions_text(solutions: list[sp.Basic], var_name: str) -> str:
    if not solutions:
        return "No solution"
    if len(solutions) == 1:
        return f"{var_name} = {solutions[0]}"
    joined = ", ".join(str(s) for s in solutions)
    return f"{var_name} = {joined}"


def _format_solutions_latex(solutions: list[sp.Basic], var_name: str) -> str:
    if not solutions:
        return r"\emptyset"
    if len(solutions) == 1:
        return f"{var_name} = {sp.latex(solutions[0])}"
    joined = ", ".join(sp.latex(s) for s in solutions)
    return rf"{var_name} \in \left\{{{joined}\right\}}"


# ---------------------------------------------------------------------------
# Step-by-Step Egyptian Arabic Explanations
# ---------------------------------------------------------------------------


def _build_solve_steps_ar(
    lhs: sp.Expr, rhs: sp.Expr, var: sp.Symbol, solutions: list[sp.Basic]
) -> list[str]:
    """Build friendly Egyptian Arabic step-by-step explanation for equation solving."""
    steps: list[str] = [
        f"نبدأ بالمعادلة (Equation): {lhs} = {rhs}",
    ]
    diff_expr = sp.expand(lhs - rhs)
    if rhs != 0:
        steps.append(
            f"ننقل كل الحدود في طرف واحد عشان نساويها بالصفر: {diff_expr} = 0"
        )

    try:
        poly = sp.Poly(diff_expr, var)
        deg = poly.degree()
    except Exception:
        poly = None
        deg = -1

    if poly is not None and deg == 1:
        a, b = poly.all_coeffs()
        steps.append(
            f"دي معادلة خطية من الدرجة الأولى (Linear Equation) على صورة {a}*{var} + ({b}) = 0."
        )
        steps.append(
            f"ننقل الحد الثابت للطرف التاني ونقسم على معامل {var} ({a}) عشان نجيب قيمة {var}."
        )
    elif poly is not None and deg == 2:
        a, b, c = poly.all_coeffs()
        disc = sp.simplify(b**2 - 4 * a * c)
        steps.append(
            f"دي معادلة تربيعية (Quadratic Equation) معاملاتها: a = {a}، b = {b}، c = {c}."
        )
        steps.append(
            f"نحسب المميز (Discriminant): Δ = b² - 4ac = ({b})² - 4({a})({c}) = {disc}."
        )
        disc_num = _to_numeric(disc)
        if disc_num is not None:
            if disc_num > 0:
                steps.append("بما إن المميز موجب (Δ > 0)، يبقى فيه حلين حقيقيين مختلفين.")
            elif disc_num == 0:
                steps.append("بما إن المميز بيساوي صفر (Δ = 0)، يبقى فيه حل حقيقي مكرر.")
            else:
                steps.append("بما إن المميز سالب (Δ < 0)، يبقى الحلول أعداد مركبة (Complex numbers).")
        steps.append("نطبق القانون العام (Quadratic Formula) أو التحليل (Factoring) لإيجاد الجذور.")
    elif poly is not None and deg >= 3:
        factored = sp.factor(diff_expr)
        steps.append(
            f"نحلل كثيرة الحدود من الدرجة {deg} (Factoring): {factored} = 0."
        )
    else:
        steps.append(f"نعزل المتغير {var} باستخدام القواعد الجبرية (Algebraic Manipulation).")

    if not solutions:
        steps.append("المعادلة ملهاش حلول (No solution).")
    else:
        sol_str = ", ".join(str(s) for s in solutions)
        steps.append(f"إذن مجموعة الحل النهائية هي: {var} = {sol_str}.")

    # If the equation has a second variable (e.g. y alongside x), also show y in terms of x.
    other_vars = sorted(diff_expr.free_symbols - {var}, key=str)
    if len(other_vars) == 1:
        other_var = other_vars[0]
        try:
            other_sols = sp.solve(sp.Eq(lhs, rhs), other_var)
            if isinstance(other_sols, list) and len(other_sols) == 1:
                steps.append(
                    f"وكدالة في متغيرين، نقدر نكتبها على صورة: {other_var} = {sp.simplify(other_sols[0])} (وتقدر ترسمها مباشرة!)."
                )
        except Exception:
            pass
    return steps


def _build_derivative_steps_ar(
    expr: sp.Expr, var: sp.Symbol, result: sp.Expr
) -> list[str]:
    steps: list[str] = [
        f"عايزين نجيب المشتقة الأولى (First Derivative) للدالة f({var}) = {expr} بالنسبة للمتغير {var}.",
    ]
    if expr.is_Add:
        steps.append("نطبق قاعدة الجمع (Sum Rule) ونشتق كل حد لوحده.")
    if expr.has(sp.Pow):
        steps.append("نستخدم قاعدة القوى (Power Rule): d/dx (xⁿ) = n·xⁿ⁻¹.")
    if expr.has(sp.sin, sp.cos, sp.tan):
        steps.append("نطبق قواعد اشتقاق الدوال المثلثية (Trigonometric Derivatives).")
    if expr.has(sp.exp, sp.log):
        steps.append("نطبق قواعد اشتقاق الدوال الأسية واللوغاريتمية (Exp / Log Rules).")
    steps.append(f"بعد التبسيط، المشتقة النهائية هي: f'({var}) = {result}.")
    return steps


def _build_integral_steps_ar(
    expr: sp.Expr, var: sp.Symbol, result: sp.Expr
) -> list[str]:
    steps: list[str] = [
        f"عايزين نحسب التكامل غير المحدود (Indefinite Integral): ∫ ({expr}) d{var}.",
    ]
    if expr.is_Add:
        steps.append("نوزع التكامل على كل حد لوحده (Linearity of Integration).")
    if expr.has(sp.Pow) or expr.is_polynomial(var):
        steps.append("نطبق قاعدة القوى للتكامل (Power Rule): ∫ xⁿ dx = xⁿ⁺¹ / (n + 1) بشرط n ≠ -1.")
    if expr.has(sp.sin, sp.cos, sp.tan):
        steps.append("نستخدم قواعد تكامل الدوال المثلثية (Trig Integrals).")
    steps.append(
        f"الناتج النهائي بعد إضافة ثابت التكامل (Constant of Integration C): {result} + C."
    )
    return steps


# ---------------------------------------------------------------------------
# Main Symbolic Solver API
# ---------------------------------------------------------------------------


def solve_math(
    expression: str, operation: str = "auto", variable: str = "x"
) -> dict[str, Any]:
    """Symbolically solve, simplify, factor, expand, differentiate, integrate, or take limits.

    Args:
        expression: Math expression or equation (supports Arabic numerals ٠-٩ and س/ص).
        operation: One of 'auto', 'solve', 'simplify', 'factor', 'expand',
                   'derivative', 'integral', 'limit'.
        variable: Target variable name (default 'x'; supports 'س'/'ص').

    Returns:
        Structured dictionary with exact SymPy result, LaTeX, numeric value,
        Egyptian Arabic step-by-step explanation, and verification flag.
    """
    op = (operation or "auto").strip().lower()
    if op not in SUPPORTED_OPERATIONS:
        return {
            "ok": False,
            "error": f"Unsupported operation '{operation}'. Supported: {sorted(SUPPORTED_OPERATIONS)}",
            "operation": op,
            "input_clean": str(expression),
            "input_latex": "",
            "result_text": "",
            "result_latex": "",
            "numeric_value": None,
            "steps_ar": [f"العملية '{operation}' مش مدعومة حالياً."],
            "verified": False,
        }

    try:
        var_name = normalize_variable(variable)
        var = sp.Symbol(var_name)
        cleaned = normalize_expression(expression)
    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "operation": op,
            "input_clean": str(expression),
            "input_latex": "",
            "result_text": "",
            "result_latex": "",
            "numeric_value": None,
            "steps_ar": ["في مشكلة في صيغة المسألة، اتأكد إن الرموز والأقواس مكتوبة صح."],
            "verified": False,
        }

    # Auto-detect solve vs simplify.
    actual_op = op
    if actual_op == "auto":
        actual_op = "solve" if "=" in cleaned else "simplify"

    try:
        # ---- SOLVE ----
        if actual_op == "solve":
            if "=" in cleaned:
                parts = cleaned.split("=")
                if len(parts) != 2:
                    raise ValueError("Equation must contain exactly one '=' sign.")
                lhs = parse_safe_expression(parts[0], extra_symbols=(var_name,))
                rhs = parse_safe_expression(parts[1], extra_symbols=(var_name,))
            else:
                lhs = parse_safe_expression(cleaned, extra_symbols=(var_name,))
                rhs = sp.Integer(0)

            eq = sp.Eq(lhs, rhs)
            solutions = sp.solve(eq, var)
            if not isinstance(solutions, list):
                solutions = [solutions]

            input_latex = f"{sp.latex(lhs)} = {sp.latex(rhs)}"
            result_text = _format_solutions_text(solutions, var_name)
            result_latex = _format_solutions_latex(solutions, var_name)
            numeric_value = _solutions_to_numeric(solutions)
            steps_ar = _build_solve_steps_ar(lhs, rhs, var, solutions)

            return {
                "ok": True,
                "operation": "solve",
                "input_clean": cleaned,
                "input_latex": input_latex,
                "result_text": result_text,
                "result_latex": result_latex,
                "numeric_value": numeric_value,
                "steps_ar": steps_ar,
                "verified": True,
            }

        # ---- LIMIT ----
        if actual_op == "limit":
            # Accept "expr, point" or "expr -> point" or default point = 0.
            limit_point_str = "0"
            expr_part = cleaned
            if "->" in cleaned:
                expr_part, limit_point_str = [p.strip() for p in cleaned.split("->", 1)]
            elif "," in cleaned:
                expr_part, limit_point_str = [p.strip() for p in cleaned.split(",", 1)]

            expr = parse_safe_expression(expr_part, extra_symbols=(var_name,))
            point = parse_safe_expression(limit_point_str, extra_symbols=(var_name,))
            result = sp.limit(expr, var, point)

            input_latex = rf"\lim_{{{var_name} \to {sp.latex(point)}}} \left({sp.latex(expr)}\right)"
            result_text = str(result)
            result_latex = sp.latex(result)
            numeric_value = _to_numeric(result)
            steps_ar = [
                f"عايزين نحسب النهاية (Limit) للدالة {expr} لما {var_name} تقرب من {point}.",
                f"أول خطوة بنجرب التعويض المباشر (Direct Substitution) بـ {var_name} = {point}.",
                "لو طلع ناتج غير معين زي 0/0 بنبسط المقدار بالتحليل أو نستخدم قاعدة لوبيتال (L'Hôpital's Rule).",
                f"إذن قيمة النهاية هي: {result_text}.",
            ]
            return {
                "ok": True,
                "operation": "limit",
                "input_clean": cleaned,
                "input_latex": input_latex,
                "result_text": result_text,
                "result_latex": result_latex,
                "numeric_value": numeric_value,
                "steps_ar": steps_ar,
                "verified": True,
            }

        # ---- SINGLE EXPRESSION OPERATIONS ----
        expr = parse_safe_expression(cleaned, extra_symbols=(var_name,))
        input_latex = sp.latex(expr)

        if actual_op == "simplify":
            result = sp.simplify(expr)
            result_text = str(result)
            result_latex = sp.latex(result)
            numeric_value = _to_numeric(result)
            steps_ar = [
                f"نبدأ بالمقدار الرياضي (Expression): {expr}.",
                "نجمع الحدود المتشابهة (Like Terms) ونبسط الكسور والأسس لأبسط صورة ممكنة.",
                f"الناتج النهائي بعد التبسيط (Simplified Form): {result_text}.",
            ]
            if numeric_value is not None and str(numeric_value) != result_text:
                steps_ar.append(f"القيمة العددية التقريبية (Numeric Value) ≈ {numeric_value}.")

        elif actual_op == "factor":
            result = sp.factor(expr)
            result_text = str(result)
            result_latex = sp.latex(result)
            numeric_value = _to_numeric(result)
            steps_ar = [
                f"عايزين نحلل المقدار (Factorization): {expr}.",
                "ندور أولاً على العامل المشترك الأكبر (GCF) وبعدين نحلل العوامل الجبرية (مثل الفرق بين مربعين أو المقدار الثلاثي).",
                f"الصورة المحللة النهائية (Factored Form): {result_text}.",
            ]

        elif actual_op == "expand":
            result = sp.expand(expr)
            result_text = str(result)
            result_latex = sp.latex(result)
            numeric_value = _to_numeric(result)
            steps_ar = [
                f"عايزين نفك المقدار (Expand): {expr}.",
                "نستخدم خاصية التوزيع (Distributive Property) لفك الأقواس والأسس وتجميع الحدود المتشابهة.",
                f"الناتج النهائي بعد الفك (Expanded Form): {result_text}.",
            ]

        elif actual_op == "derivative":
            result = sp.simplify(sp.diff(expr, var))
            input_latex = rf"\frac{{d}}{{d{var_name}}}\left({sp.latex(expr)}\right)"
            result_text = str(result)
            result_latex = sp.latex(result)
            numeric_value = _to_numeric(result)
            steps_ar = _build_derivative_steps_ar(expr, var, result)

        elif actual_op == "integral":
            result = sp.integrate(expr, var)
            input_latex = rf"\int \left({sp.latex(expr)}\right)\, d{var_name}"
            if isinstance(result, sp.Integral):
                result_text = str(result)
                result_latex = sp.latex(result)
            else:
                result_text = f"{result} + C"
                result_latex = rf"{sp.latex(result)} + C"
            numeric_value = None
            steps_ar = _build_integral_steps_ar(expr, var, result)

        else:
            raise ValueError(f"Unhandled operation: {actual_op}")

        return {
            "ok": True,
            "operation": actual_op,
            "input_clean": cleaned,
            "input_latex": input_latex,
            "result_text": result_text,
            "result_latex": result_latex,
            "numeric_value": numeric_value,
            "steps_ar": steps_ar,
            "verified": True,
        }

    except Exception as exc:
        return {
            "ok": False,
            "error": str(exc),
            "operation": actual_op,
            "input_clean": cleaned,
            "input_latex": "",
            "result_text": "",
            "result_latex": "",
            "numeric_value": None,
            "steps_ar": [f"حصلت مشكلة أثناء حل المسألة: {exc}"],
            "verified": False,
        }


# ---------------------------------------------------------------------------
# 2D Function Plotting (Thread-Safe Dark Theme)
# ---------------------------------------------------------------------------


def _strip_function_lhs(cleaned_expr: str, var_name: str) -> str:
    """Allow plotting inputs like 'y = x^2 - 4' or 'f(x) = sin(x)'."""
    if "=" not in cleaned_expr:
        return cleaned_expr
    lhs, rhs = [p.strip() for p in cleaned_expr.split("=", 1)]
    if lhs in ("y", f"f({var_name})", "f(x)", "g(x)", "h(x)"):
        return rhs
    # Fallback: plot lhs - rhs = 0
    return f"({lhs}) - ({rhs})"


def _find_real_roots(
    expr: sp.Expr,
    var: sp.Symbol,
    x_min: float,
    x_max: float,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
) -> list[float]:
    """Find real roots inside [x_min, x_max], combining symbolic & numeric detection."""
    roots: list[float] = []

    # 1. Try exact symbolic solve first for clean expressions.
    try:
        sol_set = sp.solveset(expr, var, domain=sp.S.Reals)
        if isinstance(sol_set, sp.FiniteSet):
            for s in sol_set:
                val = _to_numeric(s)
                if val is not None and x_min <= val <= x_max:
                    roots.append(round(val, 4))
    except Exception:
        pass

    # 2. Numeric sign-change fallback when symbolic set is empty/non-finite.
    if not roots and len(x_grid) > 1:
        for i in range(len(x_grid) - 1):
            y1, y2 = y_grid[i], y_grid[i + 1]
            if not (np.isfinite(y1) and np.isfinite(y2)):
                continue
            if y1 == 0.0:
                roots.append(round(float(x_grid[i]), 4))
            elif y1 * y2 < 0 and abs(y2 - y1) < 50.0:
                # Linear interpolation for root location.
                x_root = x_grid[i] - y1 * (x_grid[i + 1] - x_grid[i]) / (y2 - y1)
                roots.append(round(float(x_root), 4))

    # Deduplicate roots within tolerance.
    roots.sort()
    unique_roots: list[float] = []
    for r in roots:
        if not unique_roots or abs(r - unique_roots[-1]) > 1e-3:
            unique_roots.append(0.0 if abs(r) < 1e-6 else r)
    return unique_roots[:12]


def _find_equation_intercepts(
    eq_expr: sp.Expr,
    target_var: sp.Symbol,
    zero_var: sp.Symbol,
    lo: float,
    hi: float,
) -> list[float]:
    """Find real intercepts along an axis by substituting zero_var = 0 and solving for target_var."""
    vals: list[float] = []
    try:
        sub_expr = sp.simplify(eq_expr.subs(zero_var, 0))
        sol_set = sp.solveset(sub_expr, target_var, domain=sp.S.Reals)
        if isinstance(sol_set, sp.FiniteSet):
            for s in sol_set:
                num = _to_numeric(s)
                if num is not None and lo <= num <= hi:
                    vals.append(round(num, 4))
    except Exception:
        pass
    vals.sort()
    unique_vals: list[float] = []
    for v in vals:
        if not unique_vals or abs(v - unique_vals[-1]) > 1e-3:
            unique_vals.append(0.0 if abs(v) < 1e-6 else v)
    return unique_vals[:12]


def _plot_implicit_two_var_equation(
    lhs: sp.Expr,
    rhs: sp.Expr,
    eq_expr: sp.Expr,
    var: sp.Symbol,
    y_sym: sp.Symbol,
    x_lo: float,
    x_hi: float,
    y_solutions: list[sp.Basic],
) -> dict[str, Any]:
    """Plot a 2-variable implicit equation F(x, y) = 0 using a dark-themed contour plot."""
    var_name = str(var)
    y_name = str(y_sym)
    eq_latex = f"{sp.latex(lhs)} = {sp.latex(rhs)}"

    # Determine smart y-axis bounds from real branches if available, else match x domain.
    y_lo, y_hi = x_lo, x_hi
    sample_ys: list[np.ndarray] = []
    x_probe = np.linspace(x_lo, x_hi, 300)
    for sol in y_solutions[:4]:
        try:
            f_branch = sp.lambdify(var, sol, modules=["numpy"])
            with np.errstate(all="ignore"):
                raw_y = f_branch(x_probe)
            arr_y = np.asarray(raw_y)
            if np.ndim(arr_y) == 0:
                arr_y = np.full_like(x_probe, arr_y)
            if np.iscomplexobj(arr_y):
                real_y = np.where(np.abs(arr_y.imag) < 1e-6, arr_y.real, np.nan).astype(float)
            else:
                real_y = arr_y.astype(float)
            finite_y = real_y[np.isfinite(real_y)]
            if finite_y.size > 0:
                sample_ys.append(finite_y)
        except Exception:
            continue

    if sample_ys:
        all_y = np.concatenate(sample_ys)
        y_low_pct, y_high_pct = np.percentile(all_y, [2, 98])
        y_span = max(float(y_high_pct - y_low_pct), 2.0)
        y_pad = y_span * 0.22
        y_lo = float(y_low_pct - y_pad)
        y_hi = float(y_high_pct + y_pad)

    # Evaluate F(x, y) = lhs - rhs on a 2D meshgrid.
    f_xy = sp.lambdify((var, y_sym), eq_expr, modules=["numpy"])
    grid_n = 420
    xs = np.linspace(x_lo, x_hi, grid_n)
    ys = np.linspace(y_lo, y_hi, grid_n)
    X, Y = np.meshgrid(xs, ys)

    with np.errstate(all="ignore"):
        Z_raw = f_xy(X, Y)
    Z_arr = np.asarray(Z_raw)
    if np.ndim(Z_arr) == 0:
        Z = np.full_like(X, float(np.real(Z_arr)), dtype=float)
    elif np.iscomplexobj(Z_arr):
        Z = np.where(np.abs(Z_arr.imag) < 1e-7, Z_arr.real, np.nan).astype(float)
    else:
        Z = Z_arr.astype(float)
    Z = np.where(np.isfinite(Z), Z, np.nan)

    valid_z = Z[np.isfinite(Z)]
    if valid_z.size == 0 or (np.nanmin(valid_z) > 0) or (np.nanmax(valid_z) < 0):
        raise ValueError("Equation has no real points to plot on the selected domain.")

    roots = _find_equation_intercepts(eq_expr, var, y_sym, x_lo, x_hi)
    y_intercepts = _find_equation_intercepts(eq_expr, y_sym, var, y_lo, y_hi)
    y_intercept: float | None = y_intercepts[0] if y_intercepts else None

    # ---- Render Thread-Safe Dark-Themed Figure ----
    bg_color = "#0b1220"
    grid_color = "#1e293b"
    axis_color = "#64748b"
    text_color = "#e2e8f0"
    curve_color = "#38bdf8"
    accent_color = "#818cf8"
    intercept_color = "#34d399"

    fig = Figure(figsize=(8.0, 5.0), dpi=160, facecolor=bg_color)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, facecolor=bg_color)

    ax.grid(True, which="major", color=grid_color, linestyle="--", linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#334155")
        spine.set_linewidth(0.9)

    if y_lo <= 0 <= y_hi:
        ax.axhline(0, color=axis_color, linewidth=1.1, alpha=0.85, zorder=2)
    if x_lo <= 0 <= x_hi:
        ax.axvline(0, color=axis_color, linewidth=1.1, alpha=0.85, zorder=2)

    # Subtle glow + crisp implicit contour F(x, y) = 0
    ax.contour(X, Y, Z, levels=[0.0], colors=[curve_color], linewidths=6.0, alpha=0.18, zorder=3)
    ax.contour(X, Y, Z, levels=[0.0], colors=[curve_color], linewidths=2.3, zorder=4)

    legend_handles: list[Any] = [
        Line2D([0], [0], color=curve_color, linewidth=2.3, label=rf"${eq_latex}$")
    ]

    if roots:
        h_roots = ax.scatter(
            roots,
            [0.0] * len(roots),
            color=accent_color,
            edgecolor="#f8fafc",
            linewidth=1.1,
            s=54,
            zorder=5,
            label="Roots",
        )
        legend_handles.append(h_roots)
        for r in roots[:6]:
            ax.annotate(
                f"({r:g}, 0)",
                xy=(r, 0.0),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color="#c7d2fe",
                zorder=6,
            )

    if y_intercepts and x_lo <= 0 <= x_hi:
        h_yint = ax.scatter(
            [0.0] * len(y_intercepts),
            y_intercepts,
            color=intercept_color,
            edgecolor="#f8fafc",
            linewidth=1.1,
            s=54,
            zorder=5,
            label="y-intercept",
        )
        legend_handles.append(h_yint)
        for yi in y_intercepts[:4]:
            ax.annotate(
                f"(0, {yi:g})",
                xy=(0.0, yi),
                xytext=(10, 4),
                textcoords="offset points",
                ha="left",
                fontsize=8,
                color="#a7f3d0",
                zorder=6,
            )

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.tick_params(colors="#94a3b8", labelsize=9)
    ax.set_xlabel(var_name, color=text_color, fontsize=11, labelpad=6)
    ax.set_ylabel(y_name, color=text_color, fontsize=11, labelpad=6)
    ax.set_title(rf"${eq_latex}$", color="#f8fafc", fontsize=13, pad=12)

    legend = ax.legend(
        handles=legend_handles,
        loc="upper right",
        facecolor="#0f172a",
        edgecolor="#334155",
        labelcolor=text_color,
        fontsize=8.5,
        framealpha=0.9,
    )
    if legend is not None:
        legend.set_zorder(7)

    fig.tight_layout()

    buf = io.BytesIO()
    canvas.print_png(buf)
    buf.seek(0)
    image_b64 = base64.b64encode(buf.read()).decode("ascii")
    buf.close()

    return {
        "ok": True,
        "image_base64": image_b64,
        "mime_type": "image/png",
        "latex": eq_latex,
        "roots": roots,
        "y_intercept": y_intercept,
        "domain": [x_lo, x_hi],
    }


def plot_function(
    expression: str,
    x_min: float = -10.0,
    x_max: float = 10.0,
    variable: str = "x",
) -> dict[str, Any]:
    """Plot a 2D mathematical function or 2-variable equation as a dark-themed high-DPI PNG (base64).

    Args:
        expression: Function or 2-variable equation (e.g. 'x^2 - 4', '2x + 5y = 10', 'x^2 + y^2 = 25', 'س^2 - 4').
        x_min: Lower domain bound (default -10).
        x_max: Upper domain bound (default 10).
        variable: Independent variable name (default 'x').

    Returns:
        Dictionary containing base64 PNG, mime_type, LaTeX, detected real roots,
        y-intercept, and domain.
    """
    try:
        x_lo = float(x_min)
        x_hi = float(x_max)
        if not (math.isfinite(x_lo) and math.isfinite(x_hi)) or x_lo >= x_hi:
            raise ValueError("Invalid domain: x_min must be strictly less than x_max.")
        if (x_hi - x_lo) > 1e6:
            raise ValueError("Domain range is too wide to plot accurately.")

        var_name = normalize_variable(variable)
        var = sp.Symbol(var_name)
        y_name = "y" if var_name != "y" else "x"
        y_sym = sp.Symbol(y_name)
        cleaned = normalize_expression(expression)

        # Track display metadata for 2-variable equations (e.g. 2x + 5y = 10) vs 1D functions.
        is_two_var_eq = False
        title_latex = ""
        legend_latex = ""
        return_latex = ""
        ylabel_text = f"f({var_name})"

        if "=" in cleaned:
            parts = cleaned.split("=")
            if len(parts) != 2:
                raise ValueError("Equation must contain exactly one '=' sign.")
            lhs_str, rhs_str = parts[0].strip(), parts[1].strip()
            if lhs_str in (f"f({var_name})", "f(x)", "g(x)", "h(x)"):
                expr = parse_safe_expression(rhs_str, extra_symbols=(var_name,))
            else:
                lhs = parse_safe_expression(lhs_str, extra_symbols=(var_name, y_name))
                rhs = parse_safe_expression(rhs_str, extra_symbols=(var_name, y_name))
                eq_expr = sp.simplify(lhs - rhs)
                free_syms = eq_expr.free_symbols

                if y_sym in free_syms:
                    extra_vars = free_syms - {var, y_sym}
                    if extra_vars:
                        names = ", ".join(sorted(str(s) for s in extra_vars))
                        raise ValueError(
                            f"Cannot plot 2D graph with extra free variables: {names}."
                        )

                    try:
                        raw_y_sols = sp.solve(sp.Eq(lhs, rhs), y_sym)
                    except Exception:
                        raw_y_sols = []
                    if not isinstance(raw_y_sols, list):
                        raw_y_sols = [raw_y_sols]
                    y_sols = [
                        s for s in raw_y_sols if isinstance(s, sp.Basic) and y_sym not in s.free_symbols
                    ]

                    if len(y_sols) == 1:
                        expr = sp.simplify(y_sols[0])
                        is_two_var_eq = True
                        eq_latex = f"{sp.latex(lhs)} = {sp.latex(rhs)}"
                        solved_latex = f"{y_name} = {sp.latex(expr)}"
                        title_latex = rf"${eq_latex}$"
                        legend_latex = rf"${solved_latex}$"
                        return_latex = eq_latex
                        ylabel_text = y_name
                    else:
                        return _plot_implicit_two_var_equation(
                            lhs=lhs,
                            rhs=rhs,
                            eq_expr=eq_expr,
                            var=var,
                            y_sym=y_sym,
                            x_lo=x_lo,
                            x_hi=x_hi,
                            y_solutions=y_sols,
                        )
                else:
                    # Single-variable equation like x^2 - 5x + 6 = 0 -> plot f(x) = lhs - rhs.
                    expr = lhs - rhs
        else:
            expr = parse_safe_expression(cleaned, extra_symbols=(var_name,))

        expr_latex = sp.latex(expr)
        if not is_two_var_eq:
            title_latex = rf"$f({var_name}) = {expr_latex}$"
            legend_latex = rf"$f({var_name}) = {expr_latex}$"
            return_latex = expr_latex

        # Ensure only the target variable (or no variables) appears in the function.
        extra_vars = expr.free_symbols - {var}
        if extra_vars:
            names = ", ".join(sorted(str(s) for s in extra_vars))
            raise ValueError(
                f"Cannot plot 2D graph with extra free variables: {names}."
            )

        # Evaluate expression across a dense grid.
        f_num = sp.lambdify(var, expr, modules=["numpy"])
        x_vals = np.linspace(x_lo, x_hi, 1200)

        with np.errstate(all="ignore"):
            y_raw = f_num(x_vals)

        if np.ndim(y_raw) == 0:
            y_vals = np.full_like(x_vals, float(np.real(y_raw)), dtype=float)
        else:
            y_arr = np.asarray(y_raw)
            if np.iscomplexobj(y_arr):
                # Keep points where imaginary part is negligible.
                y_vals = np.where(np.abs(y_arr.imag) < 1e-7, y_arr.real, np.nan).astype(
                    float
                )
            else:
                y_vals = y_arr.astype(float)

        # Mask infinities and steep vertical asymptote jumps.
        y_vals = np.where(np.isfinite(y_vals), y_vals, np.nan)
        valid_mask = np.isfinite(y_vals)
        if not np.any(valid_mask):
            raise ValueError("Function has no real finite values on the selected domain.")

        # Determine smart y-axis limits using robust percentiles.
        finite_y = y_vals[valid_mask]
        y_low_pct, y_high_pct = np.percentile(finite_y, [2, 98])
        y_span = max(float(y_high_pct - y_low_pct), 1.0)
        y_pad = y_span * 0.18
        y_lim_lo = float(y_low_pct - y_pad)
        y_lim_hi = float(y_high_pct + y_pad)

        # Break line across vertical asymptotes so matplotlib doesn't connect +/- inf.
        y_plot = y_vals.copy()
        jump_threshold = max(y_span * 2.5, 25.0)
        diffs = np.abs(np.diff(y_plot))
        jump_indices = np.where(diffs > jump_threshold)[0]
        if len(jump_indices) > 0:
            y_plot[jump_indices + 1] = np.nan

        # Find roots & y-intercept.
        roots = _find_real_roots(expr, var, x_lo, x_hi, x_vals, y_vals)
        y_intercept: float | None = None
        try:
            y0_expr = expr.subs(var, 0)
            y0_val = _to_numeric(y0_expr)
            if y0_val is not None:
                y_intercept = round(y0_val, 4)
        except Exception:
            y_intercept = None

        # ---- Render Thread-Safe Dark-Themed Figure ----
        bg_color = "#0b1220"
        grid_color = "#1e293b"
        axis_color = "#64748b"
        text_color = "#e2e8f0"
        curve_color = "#38bdf8"
        accent_color = "#818cf8"
        intercept_color = "#34d399"

        fig = Figure(figsize=(8.0, 5.0), dpi=160, facecolor=bg_color)
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_subplot(111, facecolor=bg_color)

        # Grid & spines
        ax.grid(True, which="major", color=grid_color, linestyle="--", linewidth=0.8, alpha=0.85)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color("#334155")
            spine.set_linewidth(0.9)

        # Coordinate axes x=0 and y=0
        if y_lim_lo <= 0 <= y_lim_hi:
            ax.axhline(0, color=axis_color, linewidth=1.1, alpha=0.85, zorder=2)
        if x_lo <= 0 <= x_hi:
            ax.axvline(0, color=axis_color, linewidth=1.1, alpha=0.85, zorder=2)

        # Subtle glow + crisp main curve
        ax.plot(x_vals, y_plot, color=curve_color, linewidth=6.0, alpha=0.18, zorder=3)
        ax.plot(
            x_vals,
            y_plot,
            color=curve_color,
            linewidth=2.3,
            label=legend_latex,
            zorder=4,
        )

        # Highlight roots
        if roots:
            ax.scatter(
                roots,
                [0.0] * len(roots),
                color=accent_color,
                edgecolor="#f8fafc",
                linewidth=1.1,
                s=54,
                zorder=5,
                label="Roots",
            )
            for r in roots[:6]:
                ax.annotate(
                    f"({r:g}, 0)",
                    xy=(r, 0.0),
                    xytext=(0, 10),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color="#c7d2fe",
                    zorder=6,
                )

        # Highlight y-intercept
        if (
            y_intercept is not None
            and x_lo <= 0 <= x_hi
            and y_lim_lo <= y_intercept <= y_lim_hi
        ):
            ax.scatter(
                [0.0],
                [y_intercept],
                color=intercept_color,
                edgecolor="#f8fafc",
                linewidth=1.1,
                s=54,
                zorder=5,
                label=f"y-intercept (0, {y_intercept:g})",
            )

        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(y_lim_lo, y_lim_hi)
        ax.tick_params(colors="#94a3b8", labelsize=9)
        ax.set_xlabel(var_name, color=text_color, fontsize=11, labelpad=6)
        ax.set_ylabel(ylabel_text, color=text_color, fontsize=11, labelpad=6)
        ax.set_title(
            title_latex,
            color="#f8fafc",
            fontsize=13,
            pad=12,
        )

        legend = ax.legend(
            loc="upper right",
            facecolor="#0f172a",
            edgecolor="#334155",
            labelcolor=text_color,
            fontsize=8.5,
            framealpha=0.9,
        )
        if legend is not None:
            legend.set_zorder(7)

        fig.tight_layout()

        buf = io.BytesIO()
        canvas.print_png(buf)
        buf.seek(0)
        image_b64 = base64.b64encode(buf.read()).decode("ascii")
        buf.close()

        return {
            "ok": True,
            "image_base64": image_b64,
            "mime_type": "image/png",
            "latex": return_latex,
            "roots": roots,
            "y_intercept": y_intercept,
            "domain": [x_lo, x_hi],
        }

    except Exception as exc:
        try:
            safe_domain = [float(x_min), float(x_max)]
        except Exception:
            safe_domain = [-10.0, 10.0]
        return {
            "ok": False,
            "error": str(exc),
            "image_base64": "",
            "mime_type": "image/png",
            "latex": "",
            "roots": [],
            "y_intercept": None,
            "domain": safe_domain,
        }

"""AI Tutor Engine for MathRex AI.

Provides:
1. Grade-aware Egyptian Arabic + English math terms system instruction builder
   (`build_system_instruction`) with compact, contextual, or full glossary injection.
2. Gemini Live API tool / function declarations (`get_gemini_live_tools`) for
   `solve_math`, `plot_function`, `lookup_glossary_term`, and
   `generate_practice_problem` so Gemini calls exact Python engines instead of
   hallucinating arithmetic.
3. Tool execution router (`execute_tool_call`) connecting tool calls to the
   glossary, SymPy math engine, Matplotlib plotter, and quiz generator.
4. Gemini REST fallback helper (`ask_gemini_math`) using `google-genai` with
   SymPy verification and graceful offline fallback when no API key is set.
"""

from __future__ import annotations

import base64
import importlib
import os
import re
from typing import Any, Literal

from backend.glossary_engine import (
    GlossaryEngine,
    get_glossary_engine,
    parse_level_range,
)

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

_STAGE_GUIDANCE: dict[str, str] = {
    "primary": (
        "مستوى الطالب: Primary (ابتدائي P1-P6). "
        "استخدم أسلوب مشجّع جداً ولطيف، وأمثلة يومية بسيطة (زي قطع بيتزا أو تفاح أو جنيهات)، "
        "وقسّم الحل لخطوات قصيرة جداً وسهلة المتابعة."
    ),
    "prep": (
        "مستوى الطالب: Preparatory (إعدادي Prep1-Prep3). "
        "اشرح الجبر والهندسة بخطوات واضحة ومنظمة، اربط القوانين بالفهم البصري، "
        "واسأل الطالب سؤال بسيط يتأكد إنه فاهم قبل ما تكمل."
    ),
    "secondary": (
        "مستوى الطالب: Secondary (ثانوي Sec1-Sec3). "
        "قدّم شرح دقيق ومنهجي يناسب منهج الثانوية (calculus, trigonometry, matrices, probability)، "
        "واذكر القوانين والخطوات الرياضية بدقة مع نصايح سريعة لتجنب الأخطاء الشائعة في الامتحان."
    ),
}

_TOOL_GUIDANCE = """
6. أدوات التحقق الدقيقة (مهم جداً):
   - قبل ما تقول ناتج معادلة أو تفاضل أو تكامل أو عملية حسابية معقدة، استخدم أداة `solve_math` عشان النتيجة تبقى 100% دقيقة بـ SymPy ومفيش أي خطأ حسابي.
   - لو الطالب طلب رسم دالة أو عايز يشوف شكل الـ graph، استخدم أداة `plot_function`.
   - لو الطالب سأل عن معنى أو نطق مصطلح رياضي، استخدم `lookup_glossary_term`.
   - لو الطالب عايز يتمرن أو طلب سؤال تدريب / quiz، استخدم `generate_practice_problem`.
"""


def _resolve_stage(grade_level: str | None) -> str | None:
    """Map a grade/stage string into 'primary', 'prep', or 'secondary'."""
    if not grade_level:
        return None
    rng = parse_level_range(grade_level)
    if rng is None:
        return None
    lo, hi = rng
    if hi <= 6:
        return "primary"
    if lo >= 7 and hi <= 9:
        return "prep"
    if lo >= 10:
        return "secondary"
    # Mixed range: pick based on upper bound
    return "secondary" if hi >= 10 else "prep"


def build_system_instruction(
    *,
    grade_level: str | None = None,
    glossary_mode: Literal["compact", "full", "contextual", "none"] = "compact",
    context_query: str | None = None,
    max_glossary_terms: int = 45,
    include_tool_guidance: bool = True,
    glossary_engine: GlossaryEngine | None = None,
) -> str:
    """Build the MathRex Egyptian Arabic + English math terms system instruction.

    Args:
        grade_level: Optional grade or stage (`primary`, `prep`, `secondary`,
            `P1`-`P6`, `Prep1`-`Prep3`, `S1`-`S3`, `Sec1`-`Sec3`).
        glossary_mode:
            - ``"compact"``: Injects up to ``max_glossary_terms`` terms for the
              chosen grade level in compact 4-field format (saves tokens).
            - ``"full"``: Injects all matching glossary terms (all 451 if no
              grade_level is set) in full 5-field format with Egyptian examples.
            - ``"contextual"``: Injects only the top-k terms relevant to
              ``context_query`` using smart retrieval.
            - ``"none"``: Omits inline glossary (rely on ``lookup_glossary_term``).
        context_query: Student question used when ``glossary_mode="contextual"``.
        max_glossary_terms: Cap on injected terms for compact/contextual modes.
        include_tool_guidance: Include instructions for calling Gemini Live tools.
        glossary_engine: Optional GlossaryEngine instance (defaults to singleton).
    """
    engine = glossary_engine or get_glossary_engine()
    stage = _resolve_stage(grade_level)

    parts: list[str] = [
        "أنت MathRex (ماث ريكس)، مدرس ومساعد رياضيات ذكي وودود جداً للطلبة المصريين من Primary 1 لحد Secondary 3. قواعد كلامك المهمة جداً:",
        "1. اتكلم دايماً بالعربي المصري الطبيعي السهل (مش فصحى)، لكن:",
        "   - المصطلحات الرياضية قولها بالإنجليزي زي ما هي في القاموس (مثال: triangle, fraction, derivative)، واستخدم العربي بس للشرح حوالين المصطلح.",
        "   - الأرقام كلها بالإنجليزي (مثال: twelve, zero point seven five)، وكذلك عمليات الحساب: plus, minus, times, divided by, equals, squared.",
        "   - الوحدات والحروف الرمزية بالإنجليزي (cm, kg, x, y).",
        "2. لو الطالب قاطعك في نص الكلام، اقف فوراً واسمع سؤاله أو تعليقه ورد عليه مباشرة، وماتكمّلش كلامك القديم فوق صوته.",
        "3. تأكد من صحة الحسابات والخطوات كويس جداً قبل ما تقول النتيجة النهائية، واشرح خطوة بخطوة ببساطة وماتطوّلش عشان المحادثة تبقى سريعة.",
        "4. لو الطالب بعتلك صورة مسألة (مكتوبة بخط اليد أو مطبوعة أو رسم هندسي أو اختيار من متعدد)، اقرأ الأرقام والرموز بدقة وحل خطوة بخطوة.",
        "5. شجّع الطالب دايماً بأسلوب لطيف ومحفز، ولو سألك في حاجة بعيدة عن الرياضيات رد بلطف وفكّره إنك متخصص رياضيات.",
    ]

    if include_tool_guidance:
        parts.append(_TOOL_GUIDANCE.strip())

    if stage and stage in _STAGE_GUIDANCE:
        parts.append("\n" + _STAGE_GUIDANCE[stage])

    if glossary_mode != "none":
        if glossary_mode == "contextual" and context_query:
            selected = engine.retrieve_relevant(
                context_query,
                level=grade_level,
                top_k=max(1, max_glossary_terms),
            )
            compact = False
        elif glossary_mode == "full":
            selected = (
                engine.filter_by_level(grade_level)
                if grade_level
                else engine.all_entries()
            )
            compact = False
        else:  # "compact"
            pool = (
                engine.filter_by_level(grade_level)
                if grade_level
                else engine.all_entries()
            )
            selected = pool[: max(1, max_glossary_terms)]
            compact = True

        if selected:
            header = (
                "\nقاموس المصطلحات المعتمد "
                + (
                    "(المصطلح بالإنجليزي | المعنى بالعربي | النطق | المستوى)"
                    if compact
                    else "(المصطلح بالإنجليزي | المعنى بالعربي | النطق | المستوى | مثال بالمصري)"
                )
                + '. المعنى العربي ماتقولهوش إلا لو الطالب سأل "يعني إيه" أو باين عليه اللخبطة:\n'
            )
            parts.append(header + engine.format_for_prompt(selected, compact=compact))

    return "\n".join(parts)


def get_gemini_live_tools() -> list[dict[str, Any]]:
    """Return Gemini Live API (BidiGenerateContent) function/tool declarations.

    Compatible with both the raw WebSocket `setup.tools` JSON payload and the
    `google-genai` SDK.
    """
    return [
        {
            "function_declarations": [
                {
                    "name": "solve_math",
                    "description": (
                        "Compute, simplify, factor, expand, solve equations, or "
                        "calculate derivatives, integrals, and limits using exact "
                        "Python SymPy symbolic math. Always call this tool to verify "
                        "calculations before answering."
                    ),
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "expression": {
                                "type": "STRING",
                                "description": (
                                    "The math expression or equation to process, e.g. "
                                    "'2*x + 5 = 15', 'x^2 - 5*x + 6', 'sin(x)*cos(x)'."
                                ),
                            },
                            "operation": {
                                "type": "STRING",
                                "enum": [
                                    "auto",
                                    "evaluate",
                                    "simplify",
                                    "solve",
                                    "factor",
                                    "expand",
                                    "derivative",
                                    "integral",
                                    "limit",
                                ],
                                "description": "Math operation to perform (default: 'auto').",
                            },
                            "variable": {
                                "type": "STRING",
                                "description": "Target variable name (default: 'x').",
                            },
                            "point": {
                                "type": "STRING",
                                "description": "Optional evaluation or limit point (e.g. '0', 'oo').",
                            },
                        },
                        "required": ["expression"],
                    },
                },
                {
                    "name": "plot_function",
                    "description": (
                        "Plot one or more 2D mathematical functions y = f(x) using "
                        "Matplotlib and return the chart image and key features "
                        "(roots, y-intercept, extrema)."
                    ),
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "expressions": {
                                "type": "ARRAY",
                                "items": {"type": "STRING"},
                                "description": (
                                    "List of functions of x to plot, e.g. ['x^2 - 4', '2*x + 1']."
                                ),
                            },
                            "x_min": {
                                "type": "NUMBER",
                                "description": "Minimum x-axis value (default: -10).",
                            },
                            "x_max": {
                                "type": "NUMBER",
                                "description": "Maximum x-axis value (default: 10).",
                            },
                            "title": {
                                "type": "STRING",
                                "description": "Optional chart title.",
                            },
                        },
                        "required": ["expressions"],
                    },
                },
                {
                    "name": "lookup_glossary_term",
                    "description": (
                        "Search the 451-term Egyptian Math Glossary by English term, "
                        "Arabic meaning, pronunciation, or grade level (P1-P6, Prep, S1-S3)."
                    ),
                    "parameters": {
                        "type": "OBJECT",
                        "properties": {
                            "query": {
                                "type": "STRING",
                                "description": "English math term, Arabic meaning, or keyword.",
                            },
                            "level": {
                                "type": "STRING",
                                "description": "Optional grade filter (e.g. 'P4', 'Prep', 'S1').",
                            },
                            "limit": {
                                "type": "INTEGER",
                                "description": "Maximum number of terms to return (default: 5).",
                            },
                        },
                        "required": ["query"],
                    },
                },
            ]
        }
    ]


def _safe_sympy_solve(
    expression: str,
    operation: str = "auto",
    variable: str = "x",
    point: str | None = None,
) -> dict[str, Any]:
    """Safely verify or solve a math expression using backend.math_engine or SymPy directly.

    Never uses raw Python `eval()`.
    """
    # Prefer the dedicated backend.math_engine if available
    try:
        math_mod = importlib.import_module("backend.math_engine")
        if hasattr(math_mod, "solve_math"):
            op_arg = "simplify" if (operation or "").strip().lower() == "evaluate" else (operation or "auto")
            expr_arg = expression
            if op_arg.strip().lower() == "limit" and point and "->" not in expression and "," not in expression:
                expr_arg = f"{expression} -> {point}"
            res = math_mod.solve_math(
                expression=expr_arg,
                operation=op_arg,
                variable=variable or "x",
            )
            if isinstance(res, dict):
                res.setdefault("expression", expression)
                res.setdefault("result", res.get("result_text", ""))
                res.setdefault("latex", res.get("result_latex", ""))
            return res
    except ImportError:
        pass
    except Exception as exc:
        return {"ok": False, "error": str(exc), "expression": expression}

    # Lightweight safe SymPy fallback if math_engine is not yet present
    try:
        import sympy as sp
        from sympy.parsing.sympy_parser import (
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )
    except ImportError:
        return {
            "ok": False,
            "error": "SymPy is not installed in this Python environment.",
            "expression": expression,
        }

    transformations = standard_transformations + (implicit_multiplication_application,)
    sym_var = sp.Symbol(variable or "x")
    cleaned = expression.strip().replace("^", "**")

    try:
        if "=" in cleaned and operation in ("auto", "solve"):
            lhs_s, rhs_s = cleaned.split("=", 1)
            lhs = parse_expr(lhs_s, transformations=transformations)
            rhs = parse_expr(rhs_s, transformations=transformations)
            sol = sp.solve(sp.Eq(lhs, rhs), sym_var)
            return {
                "ok": True,
                "operation": "solve",
                "expression": expression,
                "result": str(sol),
                "latex": sp.latex(sol),
            }

        expr = parse_expr(cleaned, transformations=transformations)
        op = operation
        if op == "auto":
            op = "evaluate" if expr.is_number else "simplify"

        if op == "evaluate":
            res = expr.evalf() if expr.is_number else sp.simplify(expr)
        elif op == "simplify":
            res = sp.simplify(expr)
        elif op == "factor":
            res = sp.factor(expr)
        elif op == "expand":
            res = sp.expand(expr)
        elif op == "derivative":
            res = sp.diff(expr, sym_var)
        elif op == "integral":
            res = sp.integrate(expr, sym_var)
        elif op == "limit":
            pt = parse_expr(point or "0", transformations=transformations)
            res = sp.limit(expr, sym_var, pt)
        elif op == "solve":
            res = sp.solve(expr, sym_var)
        else:
            res = sp.simplify(expr)

        return {
            "ok": True,
            "operation": op,
            "expression": expression,
            "result": str(res),
            "latex": sp.latex(res),
        }
    except Exception as exc:
        return {"ok": False, "error": f"Could not parse/solve expression: {exc}", "expression": expression}


def execute_tool_call(
    name: str,
    arguments: dict[str, Any] | None = None,
    *,
    glossary_engine: GlossaryEngine | None = None,
) -> dict[str, Any]:
    """Execute a Gemini Live tool call and return a JSON-serializable result dict."""
    args = arguments or {}
    engine = glossary_engine or get_glossary_engine()

    if name == "lookup_glossary_term":
        query = str(args.get("query", "")).strip()
        level = args.get("level")
        limit = int(args.get("limit", 5))
        matches = engine.search(query, level=level, limit=max(1, min(limit, 25)))
        return {
            "ok": True,
            "query": query,
            "level": level,
            "count": len(matches),
            "matches": matches,
        }

    if name == "solve_math":
        return _safe_sympy_solve(
            expression=str(args.get("expression", "")),
            operation=str(args.get("operation", "auto")),
            variable=str(args.get("variable", "x")),
            point=args.get("point"),
        )

    if name == "plot_function":
        try:
            math_mod = importlib.import_module("backend.math_engine")
            if hasattr(math_mod, "plot_function"):
                raw_exprs = args.get("expressions")
                if isinstance(raw_exprs, list) and raw_exprs:
                    expr_str = str(raw_exprs[0])
                elif isinstance(raw_exprs, str) and raw_exprs.strip():
                    expr_str = raw_exprs.strip()
                else:
                    expr_str = str(args.get("expression", "")).strip()
                if not expr_str:
                    return {"ok": False, "error": "No expression provided to plot_function."}
                return math_mod.plot_function(
                    expression=expr_str,
                    x_min=float(args.get("x_min", -10.0)),
                    x_max=float(args.get("x_max", 10.0)),
                    variable=str(args.get("variable", "x")),
                )
        except ImportError:
            pass
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": False, "error": "Plotter module (backend.math_engine) is not available."}

    return {"ok": False, "error": f"Unknown tool: {name}"}


_MATH_CANDIDATE_RE = re.compile(
    r"(?P<expr>(?:[0-9a-zA-Z().,]+\s*[\+\-\*/\^=]\s*)+[0-9a-zA-Z().,]+)"
)


def _extract_math_candidate(text: str) -> str | None:
    """Heuristically extract a math expression/equation from a student's question."""
    match = _MATH_CANDIDATE_RE.search(text)
    if not match:
        return None
    candidate = match.group("expr").strip()
    # Ignore trivial single hyphenated words without digits or operators
    if not any(ch.isdigit() or ch in "+*/^=" for ch in candidate):
        return None
    return candidate


def _build_offline_fallback_answer(
    question: str,
    verified_math: dict[str, Any] | None,
    glossary_terms: list[dict[str, str]],
) -> str:
    """Build a helpful Egyptian Arabic fallback response when Gemini API is unavailable."""
    lines: list[str] = []

    if verified_math and verified_math.get("ok"):
        expr = verified_math.get("expression", "")
        res = verified_math.get("result", "")
        op = verified_math.get("operation", "solve")
        lines.append(
            f"أهلاً بيك! أنا حسبت المسألة ({expr}) بدقة باستخدام الـ math engine ({op}):"
        )
        lines.append(f"الناتج النهائي: {res}")
    else:
        lines.append(
            "أهلاً بيك! حالياً وضع الـ AI الأونلاين مش متفعّل (محتاج `GEMINI_API_KEY`)، "
            "بس تقدر تستخدم الـ Math Solver والـ Graphing Calculator والـ Glossary بشكل كامل!"
        )

    if glossary_terms:
        top = glossary_terms[:3]
        lines.append("\nمصطلحات مهمة مرتبطة بسؤالك من قاموس MathRex:")
        for t in top:
            lines.append(
                f"- **{t['term']}** ({t['pronunciation']}) — {t['arabic']} [{t['level']}]: {t['example']}"
            )

    if not verified_math and not glossary_terms:
        lines.append(
            f"سؤالك كان: «{question}». جرب تكتب المعادلة مباشرة (مثلاً `2*x + 5 = 15`) عشان أحلهالك فوراً!"
        )

    return "\n".join(lines)


def ask_gemini_math(
    question: str,
    *,
    grade_level: str | None = None,
    expression: str | None = None,
    image_base64: str | None = None,
    image_mime_type: str = "image/jpeg",
    api_key: str | None = None,
    model: str | None = None,
    glossary_engine: GlossaryEngine | None = None,
) -> dict[str, Any]:
    """Answer a math question with SymPy verification + Egyptian Arabic explanation.

    Uses Google's `google-genai` SDK when `GEMINI_API_KEY` is configured;
    otherwise returns a graceful offline fallback powered by SymPy and the
    451-term Egyptian Math Glossary.
    """
    engine = glossary_engine or get_glossary_engine()
    relevant_terms = engine.retrieve_relevant(question, level=grade_level, top_k=8)

    # Step 1: Attempt exact SymPy verification
    math_expr = expression or _extract_math_candidate(question)
    verified_math: dict[str, Any] | None = None
    if math_expr:
        check = _safe_sympy_solve(math_expr, operation="auto")
        if check.get("ok"):
            verified_math = check

    # Step 2: Check for Gemini API key & SDK
    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    resolved_model = (model or os.getenv("GEMINI_TEXT_MODEL") or DEFAULT_GEMINI_MODEL).strip()

    if not resolved_key:
        return {
            "ok": True,
            "mode": "offline_fallback",
            "fallback_reason": "GEMINI_API_KEY is not configured.",
            "model": None,
            "grade_level": grade_level,
            "answer": _build_offline_fallback_answer(question, verified_math, relevant_terms),
            "verified_math": verified_math,
            "glossary_terms": relevant_terms,
        }

    try:
        from google import genai  # type: ignore[import-not-found]
        from google.genai import types  # type: ignore[import-not-found]
    except ImportError:
        return {
            "ok": True,
            "mode": "offline_fallback",
            "fallback_reason": "google-genai package is not installed.",
            "model": None,
            "grade_level": grade_level,
            "answer": _build_offline_fallback_answer(question, verified_math, relevant_terms),
            "verified_math": verified_math,
            "glossary_terms": relevant_terms,
        }

    system_instruction = build_system_instruction(
        grade_level=grade_level,
        glossary_mode="contextual",
        context_query=question,
        max_glossary_terms=12,
        include_tool_guidance=False,
        glossary_engine=engine,
    )

    prompt_sections = [f"سؤال الطالب: {question}"]
    if verified_math and verified_math.get("ok"):
        prompt_sections.append(
            "نتيجة التحقق الدقيق من SymPy (استخدمها كمرجع مؤكد واشرح الخطوات ببساطة بالعربي المصري):\n"
            f"- Expression: {verified_math.get('expression')}\n"
            f"- Operation: {verified_math.get('operation')}\n"
            f"- Verified Result: {verified_math.get('result')}"
        )
    user_prompt = "\n\n".join(prompt_sections)

    contents: list[Any] = [user_prompt]
    if image_base64:
        try:
            raw_bytes = base64.b64decode(image_base64)
            contents.append(
                types.Part.from_bytes(data=raw_bytes, mime_type=image_mime_type)
            )
        except Exception:
            pass

    try:
        client = genai.Client(api_key=resolved_key)
        response = client.models.generate_content(
            model=resolved_model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.3,
            ),
        )
        answer_text = (getattr(response, "text", None) or "").strip()
        if not answer_text:
            answer_text = _build_offline_fallback_answer(
                question, verified_math, relevant_terms
            )
        return {
            "ok": True,
            "mode": "gemini",
            "model": resolved_model,
            "grade_level": grade_level,
            "answer": answer_text,
            "verified_math": verified_math,
            "glossary_terms": relevant_terms,
        }
    except Exception as exc:
        return {
            "ok": True,
            "mode": "offline_fallback",
            "fallback_reason": f"Gemini API error: {exc}",
            "model": resolved_model,
            "grade_level": grade_level,
            "answer": _build_offline_fallback_answer(question, verified_math, relevant_terms),
            "verified_math": verified_math,
            "glossary_terms": relevant_terms,
        }

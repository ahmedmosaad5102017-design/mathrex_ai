"""Comprehensive FastAPI backend test suite for MathRex AI."""

from __future__ import annotations

import base64
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.ai_tutor import execute_tool_call
from backend.app import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# Health & Static Routes
# ---------------------------------------------------------------------------


def test_health_endpoint() -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["version"] == "2.0.0"
    features = data["features"]
    assert features["sympy"] is True
    assert features["matplotlib"] is True
    assert isinstance(features["genai"], bool)
    assert features["glossary_terms"] >= 450


def test_static_index_and_data() -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers.get("content-type", "")

    g_res = client.get("/data/glossary.json")
    assert g_res.status_code == 200
    assert isinstance(g_res.json(), list)
    assert len(g_res.json()) >= 450


# ---------------------------------------------------------------------------
# /api/config & /api/config.js Compatibility
# ---------------------------------------------------------------------------


def test_config_dev_mode_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ACCESS_CODE", raising=False)
    monkeypatch.delenv("REQUIRE_ACCESS_CODE", raising=False)

    for path in ("/api/config", "/api/config.js"):
        res = client.get(path)
        assert res.status_code == 200
        assert "no-store" in res.headers.get("cache-control", "")
        data = res.json()
        assert data["token"] == ""
        assert data["devMode"] is True
        assert data["localBackend"] is True
        assert "model" in data


def test_config_local_ws_proxy_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-server-key-for-test")
    monkeypatch.delenv("ACCESS_CODE", raising=False)
    monkeypatch.delenv("REQUIRE_ACCESS_CODE", raising=False)

    res = client.get("/api/config")
    assert res.status_code == 200
    data = res.json()
    assert data["token"] == ""
    assert data["devMode"] is False
    assert data["useLocalWsProxy"] is True


def test_config_fail_closed_when_require_access_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-server-key-for-test")
    monkeypatch.delenv("ACCESS_CODE", raising=False)
    monkeypatch.setenv("REQUIRE_ACCESS_CODE", "true")

    res = client.get("/api/config")
    assert res.status_code == 403
    assert res.json()["error"] == "access-not-configured"


def test_config_rejects_wrong_access_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-server-key-for-test")
    monkeypatch.setenv("ACCESS_CODE", "secret-123")

    res = client.get("/api/config?code=wrong")
    assert res.status_code == 401
    assert res.json()["error"] == "invalid-access-code"


# ---------------------------------------------------------------------------
# /api/math/solve
# ---------------------------------------------------------------------------


def test_math_solve_quadratic() -> None:
    res = client.post("/api/math/solve", json={"expression": "x^2 - 5x + 6 = 0"})
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert data["operation"] == "solve"
    assert data["verified"] is True
    assert sorted(data["numeric_value"]) == [2.0, 3.0]
    assert len(data["steps_ar"]) >= 2


def test_math_solve_arabic_input() -> None:
    res = client.post("/api/math/solve", json={"expression": "س^٢ - ٥س + ٦ = ٠"})
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert data["operation"] == "solve"
    assert sorted(data["numeric_value"]) == [2.0, 3.0]


def test_math_solve_derivative() -> None:
    res = client.post(
        "/api/math/solve",
        json={"expression": "x^3 + 2x^2 - 5x + 7", "operation": "derivative", "variable": "x"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert data["operation"] == "derivative"
    assert "3*x**2 + 4*x - 5" == data["result_text"]


def test_math_solve_integral() -> None:
    res = client.post(
        "/api/math/solve",
        json={"expression": "3x^2 + 2x", "operation": "integral", "variable": "x"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert data["operation"] == "integral"
    assert "x**3 + x**2" in data["result_text"]
    assert "+ C" in data["result_text"]


def test_math_solve_simplify() -> None:
    res = client.post(
        "/api/math/solve",
        json={"expression": "(x^2 - 1)/(x - 1)", "operation": "simplify"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert data["operation"] == "simplify"
    assert data["result_text"] == "x + 1"


def test_math_solve_security_blocks_code_injection() -> None:
    res = client.post(
        "/api/math/solve",
        json={"expression": "__import__('os').system('dir')"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is False
    assert data["verified"] is False
    assert data.get("error")


# ---------------------------------------------------------------------------
# /api/math/plot
# ---------------------------------------------------------------------------


def test_math_plot_quadratic_returns_png_and_roots() -> None:
    res = client.post(
        "/api/math/plot",
        json={"expression": "x^2 - 4", "x_min": -10, "x_max": 10, "variable": "x"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert data["mime_type"] == "image/png"
    assert data["roots"] == [-2.0, 2.0]
    assert data["y_intercept"] == -4.0

    # Verify valid PNG header from base64 payload
    raw_png = base64.b64decode(data["image_base64"])
    assert raw_png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw_png) > 5000


def test_math_plot_two_variable_linear_equation() -> None:
    for expr in ("2x + 5y = 10", "2X + 5Y = 10", "2س + 5ص = 10"):
        res = client.post(
            "/api/math/plot",
            json={"expression": expr, "x_min": -10, "x_max": 10, "variable": "x"},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["ok"] is True
        assert data["roots"] == [5.0]
        assert data["y_intercept"] == 2.0
        assert "=" in data["latex"]
        raw_png = base64.b64decode(data["image_base64"])
        assert raw_png[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(raw_png) > 5000


def test_math_plot_two_variable_implicit_circle() -> None:
    res = client.post(
        "/api/math/plot",
        json={"expression": "X^2 + Y^2 = 25", "x_min": -10, "x_max": 10, "variable": "x"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert data["roots"] == [-5.0, 5.0]
    assert data["y_intercept"] in (-5.0, 5.0)
    raw_png = base64.b64decode(data["image_base64"])
    assert raw_png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(raw_png) > 5000


def test_math_solve_uppercase_and_two_variables() -> None:
    res = client.post(
        "/api/math/solve",
        json={"expression": "2X + 5Y = 10", "operation": "auto", "variable": "X"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert data["input_clean"] == "2x + 5y = 10"
    assert "x = " in data["result_text"]
    assert any("y =" in step for step in data["steps_ar"])


# ---------------------------------------------------------------------------
# /api/glossary/search
# ---------------------------------------------------------------------------


def test_glossary_search_english() -> None:
    res = client.get("/api/glossary/search", params={"q": "quadratic", "limit": 10})
    assert res.status_code == 200
    data = res.json()
    assert data["total"] >= 1
    assert len(data["items"]) == data["total"]
    assert any("quadratic" in item["term"].lower() for item in data["items"])
    assert data["stats"]["total_terms"] >= 450


def test_glossary_search_arabic() -> None:
    res = client.get("/api/glossary/search", params={"q": "مثلث", "limit": 10})
    assert res.status_code == 200
    data = res.json()
    assert data["total"] >= 1
    assert any("مثلث" in item["arabic"] or "triangle" in item["term"].lower() for item in data["items"])


def test_glossary_search_grade_filter() -> None:
    res = client.get("/api/glossary/search", params={"level": "Primary", "limit": 20})
    assert res.status_code == 200
    data = res.json()
    assert data["total"] == 20
    assert len(data["items"]) == 20


# ---------------------------------------------------------------------------
# /api/ai/ask (Offline SymPy Fallback)
# ---------------------------------------------------------------------------


def test_ai_ask_offline_sympy_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    res = client.post(
        "/api/ai/ask",
        json={
            "question": "حل المعادلة x^2 - 5x + 6 = 0",
            "grade_level": "Prep",
            "expression": "x^2 - 5x + 6 = 0",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert data["mode"] == "offline_fallback"
    assert data["verified_math"] is not None
    assert data["verified_math"]["ok"] is True
    assert "2" in data["answer"] and "3" in data["answer"]


# ---------------------------------------------------------------------------
# WebSocket /ws/live Graceful Missing Key + Tool Execution Router
# ---------------------------------------------------------------------------


def test_ws_live_graceful_error_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with client.websocket_connect("/ws/live?voice=Puck&grade=Prep") as ws:
        msg: dict[str, Any] = ws.receive_json()
        assert msg["type"] == "error"
        assert msg["error"] == "missing_api_key"


def test_ai_tutor_execute_tool_call_integrations() -> None:
    # solve_math
    s_res = execute_tool_call("solve_math", {"expression": "2*x + 4 = 10"})
    assert s_res["ok"] is True
    assert s_res["numeric_value"] == 3.0

    # plot_function via math_engine
    p_res = execute_tool_call("plot_function", {"expressions": ["x^2 - 4"], "x_min": -5, "x_max": 5})
    assert p_res["ok"] is True
    assert p_res["roots"] == [-2.0, 2.0]
    assert len(p_res["image_base64"]) > 1000

    # lookup_glossary_term
    g_res = execute_tool_call("lookup_glossary_term", {"query": "derivative", "limit": 3})
    assert g_res["ok"] is True
    assert g_res["count"] >= 1

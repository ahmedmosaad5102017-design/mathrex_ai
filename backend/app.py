"""MathRex AI — FastAPI Backend Server.

Serves:
- REST APIs for exact SymPy symbolic math, Matplotlib 2D graphing,
  451-term Egyptian Math Glossary search, SymPy-verified quizzes, and
  Gemini-powered AI tutoring with offline fallback.
- `/api/config` (and `/api/config.js` alias) 100% compatible with the
  Vercel serverless endpoint (`api/config.js`).
- `/ws/live` WebSocket proxy to Gemini Live API with automatic Egyptian
  Arabic + English math system prompt injection and server-side tool
  execution (`solve_math`, `plot_function`, `lookup_glossary_term`,
  `generate_practice_problem`).
- Static files (`/`, `/assets`, `/data`).
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import websockets
from dotenv import load_dotenv
from fastapi import FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.ai_tutor import (
    ask_gemini_math,
    build_system_instruction,
    execute_tool_call,
    get_gemini_live_tools,
)
from backend.glossary_engine import get_glossary_engine
from backend.math_engine import plot_function, solve_math

# ---------------------------------------------------------------------------
# Paths & Environment
# ---------------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

APP_VERSION = "2.0.0"
DEFAULT_LIVE_MODEL = "models/gemini-3.8-live"
GEMINI_AUTH_TOKENS_URL = "https://generativelanguage.googleapis.com/v1beta/auth_tokens"
GEMINI_LIVE_WS_URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)

logger = logging.getLogger("mathrex.backend")

# ---------------------------------------------------------------------------
# FastAPI Application & Middleware
# ---------------------------------------------------------------------------

app = FastAPI(
    title="MathRex AI",
    version=APP_VERSION,
    description=(
        "Egyptian Math AI Tutor backend with SymPy symbolic solving, "
        "Matplotlib graphing, 451-term bilingual glossary, and Gemini Live proxy."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic v2 Request Schemas
# ---------------------------------------------------------------------------


class MathSolveRequest(BaseModel):
    expression: str = Field(..., min_length=1, max_length=200)
    operation: str = Field(default="auto")
    variable: str = Field(default="x", max_length=16)


class MathPlotRequest(BaseModel):
    expression: str = Field(..., min_length=1, max_length=200)
    x_min: float = Field(default=-10.0)
    x_max: float = Field(default=10.0)
    variable: str = Field(default="x", max_length=16)


class AiAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    grade_level: str | None = Field(default="Prep")
    expression: str | None = Field(default=None, max_length=200)
    image_base64: str | None = Field(default=None)
    image_mime_type: str = Field(default="image/jpeg")


# ---------------------------------------------------------------------------
# Health & Config Endpoints
# ---------------------------------------------------------------------------


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


@app.get("/api/health")
async def api_health() -> dict[str, Any]:
    """Service health check and feature availability."""
    glossary_terms = 0
    try:
        glossary_terms = get_glossary_engine().count
    except Exception:
        glossary_terms = 0

    return {
        "status": "ok",
        "version": APP_VERSION,
        "features": {
            "sympy": _has_module("sympy"),
            "matplotlib": _has_module("matplotlib"),
            "genai": _has_module("google.genai"),
            "glossary_terms": glossary_terms,
        },
    }


async def _handle_config(request: Request, code: str = "") -> JSONResponse:
    """Shared handler for `/api/config` and `/api/config.js` (Vercel parity)."""
    headers = {"Cache-Control": "no-store, max-age=0"}
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    model = (os.getenv("GEMINI_MODEL") or DEFAULT_LIVE_MODEL).strip()
    access_code = (os.getenv("ACCESS_CODE") or "").strip()
    require_access_code = (os.getenv("REQUIRE_ACCESS_CODE") or "").strip().lower() in (
        "1",
        "true",
        "yes",
    )

    # 1. No server API key -> local/dev mode
    if not api_key:
        return JSONResponse(
            status_code=200,
            headers=headers,
            content={
                "token": "",
                "model": model,
                "devMode": True,
                "localBackend": True,
            },
        )

    # 2. API key set, ACCESS_CODE NOT set
    if not access_code:
        if require_access_code:
            return JSONResponse(
                status_code=403,
                headers=headers,
                content={"error": "access-not-configured"},
            )
        return JSONResponse(
            status_code=200,
            headers=headers,
            content={
                "token": "",
                "model": model,
                "devMode": False,
                "useLocalWsProxy": True,
                "localBackend": True,
            },
        )

    # 3. API key set AND ACCESS_CODE set -> validate ?code=... and mint ephemeral token
    provided = code or request.query_params.get("code", "")
    if not secrets.compare_digest(provided, access_code):
        return JSONResponse(
            status_code=401,
            headers=headers,
            content={"error": "invalid-access-code"},
        )

    now = datetime.now(timezone.utc)
    payload = {
        "uses": 1,
        "expireTime": (now + timedelta(minutes=30)).isoformat().replace("+00:00", "Z"),
        "newSessionExpireTime": (now + timedelta(minutes=2)).isoformat().replace("+00:00", "Z"),
        "liveConnectConstraints": {
            "model": model,
            "config": {
                "sessionResumption": {},
                "responseModalities": ["AUDIO"],
            },
        },
    }

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            token_res = await client.post(
                GEMINI_AUTH_TOKENS_URL,
                headers={
                    "x-goog-api-key": api_key,
                    "Content-Type": "application/json",
                },
                json=payload,
            )

        if token_res.status_code >= 400:
            detail = token_res.text[:300].replace(api_key, "[redacted]")
            return JSONResponse(
                status_code=502,
                headers=headers,
                content={
                    "error": "token-creation-failed",
                    "status": token_res.status_code,
                    "detail": detail,
                },
            )

        data = token_res.json()
        return JSONResponse(
            status_code=200,
            headers=headers,
            content={
                "token": data.get("name", ""),
                "model": model,
            },
        )
    except Exception:
        return JSONResponse(
            status_code=502,
            headers=headers,
            content={"error": "token-creation-failed"},
        )


@app.get("/api/config")
async def api_config(request: Request, code: str = "") -> JSONResponse:
    """Secure runtime configuration endpoint (100% compatible with api/config.js)."""
    return await _handle_config(request, code=code)


@app.get("/api/config.js")
async def api_config_js_alias(request: Request, code: str = "") -> JSONResponse:
    """Compatibility alias for `/api/config.js`."""
    return await _handle_config(request, code=code)


# ---------------------------------------------------------------------------
# Math, Plotting, Glossary, Quiz & AI Endpoints
# ---------------------------------------------------------------------------


@app.post("/api/math/solve")
async def api_math_solve(req: MathSolveRequest) -> dict[str, Any]:
    """Symbolically solve, simplify, factor, expand, differentiate, integrate, or take limits."""
    return await asyncio.to_thread(
        solve_math,
        expression=req.expression,
        operation=req.operation,
        variable=req.variable,
    )


@app.post("/api/math/plot")
async def api_math_plot(req: MathPlotRequest) -> dict[str, Any]:
    """Render a dark-themed 2D Matplotlib graph (base64 PNG) with roots and y-intercept."""
    return await asyncio.to_thread(
        plot_function,
        expression=req.expression,
        x_min=req.x_min,
        x_max=req.x_max,
        variable=req.variable,
    )


@app.post("/api/ai/ask")
async def api_ai_ask(req: AiAskRequest) -> dict[str, Any]:
    """Ask the MathRex AI Tutor (with SymPy verification & graceful offline fallback)."""
    return await asyncio.to_thread(
        ask_gemini_math,
        req.question,
        grade_level=req.grade_level,
        expression=req.expression,
        image_base64=req.image_base64,
        image_mime_type=req.image_mime_type,
    )


@app.get("/api/glossary/search")
async def api_glossary_search(
    q: str = Query(default=""),
    level: str | None = Query(default=None),
    limit: int = Query(default=40, ge=1, le=500),
) -> dict[str, Any]:
    """Search the 451-term Egyptian Math Glossary by English, Arabic, pronunciation, or grade."""
    engine = get_glossary_engine()
    level_clean = level.strip() if isinstance(level, str) and level.strip() else None
    items = engine.search(q, level=level_clean, limit=limit)
    stats = engine.get_stats()
    return {
        "total": len(items),
        "items": items,
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# Gemini Live WebSocket Proxy with Server-Side Tool Execution
# ---------------------------------------------------------------------------


def _build_live_setup_message(voice: str, grade: str, model: str) -> dict[str, Any]:
    """Construct the Gemini Live BidiGenerateContent setup payload."""
    system_text = build_system_instruction(
        grade_level=grade,
        glossary_mode="compact",
        include_tool_guidance=True,
    )
    return {
        "setup": {
            "model": model,
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {
                            "voiceName": voice or "Puck",
                        }
                    }
                },
            },
            "realtimeInputConfig": {
                "activityHandling": "START_OF_ACTIVITY_INTERRUPTS",
            },
            "inputAudioTranscription": {},
            "outputAudioTranscription": {},
            "systemInstruction": {
                "parts": [{"text": system_text}],
            },
            "tools": get_gemini_live_tools(),
        }
    }


def _trim_tool_result_for_llm(result: dict[str, Any]) -> dict[str, Any]:
    """Strip large base64 images before sending tool output back to Gemini Live."""
    if not isinstance(result, dict):
        return {"result": result}
    trimmed = dict(result)
    if "image_base64" in trimmed and trimmed["image_base64"]:
        trimmed["image_base64"] = "[rendered_on_student_screen]"
    return trimmed


@app.websocket("/ws/live")
async def ws_live_proxy(
    websocket: WebSocket,
    voice: str = Query(default="Puck"),
    grade: str = Query(default="Prep"),
) -> None:
    """Bi-directional WebSocket proxy between browser and Gemini Live API."""
    await websocket.accept()

    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        await websocket.send_json(
            {
                "type": "error",
                "error": "missing_api_key",
                "message": (
                    "GEMINI_API_KEY is not configured on the server. "
                    "Set GEMINI_API_KEY in .env to enable the local Live WebSocket proxy."
                ),
            }
        )
        await websocket.close(code=1008, reason="GEMINI_API_KEY not configured")
        return

    model = (os.getenv("GEMINI_MODEL") or DEFAULT_LIVE_MODEL).strip()
    upstream_url = f"{GEMINI_LIVE_WS_URL}?key={api_key}"

    try:
        async with websockets.connect(
            upstream_url,
            max_size=16 * 1024 * 1024,
            ping_interval=20,
            ping_timeout=20,
        ) as gemini_ws:
            # Send initial Gemini Live setup payload automatically
            setup_payload = _build_live_setup_message(voice=voice, grade=grade, model=model)
            await gemini_ws.send(json.dumps(setup_payload))

            async def browser_to_gemini() -> None:
                try:
                    while True:
                        msg = await websocket.receive()
                        if msg.get("type") == "websocket.disconnect":
                            break
                        text_data = msg.get("text")
                        bytes_data = msg.get("bytes")
                        if text_data is not None:
                            # Ignore duplicate client setup frames since proxy already sent setup
                            try:
                                parsed = json.loads(text_data)
                                if isinstance(parsed, dict) and "setup" in parsed and len(parsed) == 1:
                                    continue
                            except Exception:
                                pass
                            await gemini_ws.send(text_data)
                        elif bytes_data is not None:
                            await gemini_ws.send(bytes_data)
                except WebSocketDisconnect:
                    pass

            async def gemini_to_browser() -> None:
                try:
                    async for raw_msg in gemini_ws:
                        if isinstance(raw_msg, bytes):
                            try:
                                text_msg = raw_msg.decode("utf-8")
                            except UnicodeDecodeError:
                                await websocket.send_bytes(raw_msg)
                                continue
                        else:
                            text_msg = raw_msg

                        # Intercept toolCall frames and execute them in Python
                        try:
                            data = json.loads(text_msg)
                        except Exception:
                            await websocket.send_text(text_msg)
                            continue

                        if isinstance(data, dict) and "toolCall" in data:
                            tool_call = data.get("toolCall") or {}
                            function_calls = tool_call.get("functionCalls") or []
                            function_responses: list[dict[str, Any]] = []

                            for fc in function_calls:
                                fc_id = fc.get("id", "")
                                fc_name = fc.get("name", "")
                                fc_args = fc.get("args") or {}

                                result = await asyncio.to_thread(
                                    execute_tool_call,
                                    fc_name,
                                    fc_args,
                                )

                                # Forward visual/math tool artifacts to the browser UI
                                try:
                                    await websocket.send_json(
                                        {
                                            "type": "tool_artifact",
                                            "tool": fc_name,
                                            "args": fc_args,
                                            "result": result,
                                        }
                                    )
                                except Exception:
                                    pass

                                function_responses.append(
                                    {
                                        "id": fc_id,
                                        "name": fc_name,
                                        "response": _trim_tool_result_for_llm(result),
                                    }
                                )

                            if function_responses:
                                await gemini_ws.send(
                                    json.dumps(
                                        {
                                            "toolResponse": {
                                                "functionResponses": function_responses
                                            }
                                        }
                                    )
                                )
                            continue

                        await websocket.send_text(text_msg)
                except websockets.ConnectionClosed:
                    pass

            t_in = asyncio.create_task(browser_to_gemini())
            t_out = asyncio.create_task(gemini_to_browser())
            done, pending = await asyncio.wait(
                {t_in, t_out}, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
            for task in done:
                exc = task.exception()
                if exc and not isinstance(exc, (WebSocketDisconnect, asyncio.CancelledError)):
                    logger.warning("WS proxy task error: %s", exc)

    except Exception as exc:
        logger.warning("Gemini Live upstream connection error: %s", exc)
        try:
            await websocket.send_json(
                {
                    "type": "error",
                    "error": "upstream_connection_failed",
                    "message": "Could not connect to Gemini Live API.",
                }
            )
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Static Routes (index.html, /assets, /data)
# ---------------------------------------------------------------------------

ASSETS_DIR = ROOT_DIR / "assets"
DATA_DIR = ROOT_DIR / "data"
INDEX_HTML = ROOT_DIR / "index.html"

if ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")

if DATA_DIR.is_dir():
    app.mount("/data", StaticFiles(directory=str(DATA_DIR)), name="data")


@app.get("/", include_in_schema=False)
async def serve_index() -> Any:
    """Serve the MathRex AI frontend (`index.html`)."""
    if INDEX_HTML.is_file():
        return FileResponse(str(INDEX_HTML))
    return JSONResponse(
        status_code=404,
        content={"error": "index.html not found"},
    )

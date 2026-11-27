"""MathRex AI — Local & Production Python Server Entrypoint.

Usage:
    python server.py
"""

from __future__ import annotations

import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv


def main() -> None:
    root_dir = Path(__file__).resolve().parent
    load_dotenv(root_dir / ".env")

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    has_key = bool((os.getenv("GEMINI_API_KEY") or "").strip())
    has_code = bool((os.getenv("ACCESS_CODE") or "").strip())
    model = os.getenv("GEMINI_MODEL", "models/gemini-3.8-live")

    banner = f"""
============================================================
  MathRex AI — Python Backend Server (v2.0.0)
------------------------------------------------------------
  URL        : http://localhost:{port}
  API Docs   : http://localhost:{port}/docs
  Health     : http://localhost:{port}/api/health
  Live WS    : ws://localhost:{port}/ws/live
  Model      : {model}
  Gemini Key : {"Configured" if has_key else "Not set (Dev / Offline SymPy mode)"}
  Access Code: {"Configured" if has_code else "Not set (Local WS proxy mode)"}
============================================================
"""
    print(banner.strip(), flush=True)

    uvicorn.run(
        "backend.app:app",
        host=host,
        port=port,
        reload=False,
    )


if __name__ == "__main__":
    main()

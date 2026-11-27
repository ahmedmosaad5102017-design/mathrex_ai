"""MathRex AI — Python Backend Package.

Provides the Egyptian Math Glossary engine, AI Tutor prompt & Gemini Live tool
declarations, and symbolic/computational math services.
"""

from backend.glossary_engine import GlossaryEngine, get_glossary_engine
from backend.ai_tutor import (
    ask_gemini_math,
    build_system_instruction,
    execute_tool_call,
    get_gemini_live_tools,
)

__all__ = [
    "GlossaryEngine",
    "get_glossary_engine",
    "build_system_instruction",
    "get_gemini_live_tools",
    "execute_tool_call",
    "ask_gemini_math",
]

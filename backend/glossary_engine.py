"""Egyptian Math Glossary Engine for MathRex AI.

Loads the 451-term Egyptian curriculum math glossary (`data/glossary.json`)
covering Primary (P1-P6), Preparatory (Prep1-Prep3), and Secondary (Sec1-Sec3),
and provides fast multilingual search, grade-level filtering, statistics, and
smart contextual retrieval for lean, high-accuracy AI tutor prompts.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_GLOSSARY_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "glossary.json"
)

# Ordered Egyptian curriculum grade scale (1 = Primary 1 .. 12 = Secondary 3)
GRADE_ORDER: dict[str, int] = {
    "p1": 1,
    "p2": 2,
    "p3": 3,
    "p4": 4,
    "p5": 5,
    "p6": 6,
    "prep1": 7,
    "prep2": 8,
    "prep3": 9,
    "sec1": 10,
    "sec2": 11,
    "sec3": 12,
    # Common shorthand aliases
    "s1": 10,
    "s2": 11,
    "s3": 12,
}

CANONICAL_GRADES: tuple[str, ...] = (
    "P1",
    "P2",
    "P3",
    "P4",
    "P5",
    "P6",
    "Prep1",
    "Prep2",
    "Prep3",
    "Sec1",
    "Sec2",
    "Sec3",
)

STAGE_RANGES: dict[str, tuple[int, int]] = {
    "primary": (1, 6),
    "p": (1, 6),
    "prep": (7, 9),
    "preparatory": (7, 9),
    "secondary": (10, 12),
    "sec": (10, 12),
    "s": (10, 12),
}

# Arabic diacritics & normalization map
_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_ARABIC_TRANSLATION = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ة": "ه",
        "ى": "ي",
        "ؤ": "و",
        "ئ": "ي",
    }
)
_NON_WORD_RE = re.compile(r"[^\w\u0600-\u06FF]+", re.UNICODE)

# Math symbols and shorthand hints mapped to glossary keywords for contextual retrieval
_SYMBOL_HINTS: dict[str, tuple[str, ...]] = {
    "+": ("addition", "sum"),
    "-": ("subtraction", "difference"),
    "×": ("multiplication", "product"),
    "*": ("multiplication", "product"),
    "÷": ("division", "quotient"),
    "/": ("fraction", "division"),
    "=": ("equation", "equal to"),
    ">": ("greater than", "inequality"),
    "<": ("less than", "inequality"),
    "≥": ("inequality",),
    "≤": ("inequality",),
    "^": ("exponent", "power"),
    "²": ("square", "quadratic"),
    "³": ("cube",),
    "√": ("square root", "radical"),
    "%": ("percentage",),
    "π": ("pi", "circle", "circumference"),
    "∫": ("integral", "integration"),
    "∑": ("sigma notation", "series"),
    "!": ("factorial",),
}

_STOPWORDS: frozenset[str] = frozenset(
    {
        # English
        "the", "a", "an", "is", "are", "was", "were", "what", "how", "why",
        "to", "of", "in", "on", "for", "and", "or", "with", "find", "calculate",
        "solve", "help", "me", "please", "can", "you", "explain", "this", "that",
        # Arabic (normalized)
        "في", "من", "علي", "الي", "عن", "مع", "هو", "هي", "هم", "ده", "دي",
        "ايه", "ازاي", "يعني", "ممكن", "لو", "سمحت", "عايز", "احسب", "حل",
        "اشرح", "لي", "ال", "و", "او", "ما", "هل", "كم", "بتاع", "بتاعه",
    }
)


def normalize_arabic(text: str) -> str:
    """Normalize Arabic text for forgiving search (strip diacritics, unify letters)."""
    cleaned = _ARABIC_DIACRITICS_RE.sub("", text)
    return cleaned.translate(_ARABIC_TRANSLATION).strip()


def normalize_text(text: str) -> str:
    """Lowercase, normalize Arabic, and collapse punctuation/whitespace."""
    norm = normalize_arabic(text.lower())
    norm = _NON_WORD_RE.sub(" ", norm)
    return " ".join(norm.split())


def tokenize(text: str) -> list[str]:
    """Split normalized text into meaningful tokens."""
    norm = normalize_text(text)
    if not norm:
        return []
    return [tok for tok in norm.split() if len(tok) > 1 or tok.isdigit()]


def parse_level_range(level_str: str) -> tuple[int, int] | None:
    """Parse a grade level or range string into (min_grade, max_grade) in 1..12.

    Supports single grades (`P1`, `Prep2`, `Sec1`, `S3`), ranges (`P1-P6`,
    `Prep3-Sec1`, `P4-S1`), and stage names (`Primary`, `Prep`, `Secondary`).
    """
    if not level_str:
        return None
    cleaned = level_str.strip().lower().replace(" ", "")
    if cleaned in STAGE_RANGES:
        return STAGE_RANGES[cleaned]
    if cleaned in GRADE_ORDER:
        g = GRADE_ORDER[cleaned]
        return (g, g)
    if "-" in cleaned:
        parts = [p for p in cleaned.split("-") if p]
        if len(parts) == 2:
            start = GRADE_ORDER.get(parts[0])
            end = GRADE_ORDER.get(parts[1])
            if start is not None and end is not None:
                return (min(start, end), max(start, end))
    return None


def stages_for_range(grade_range: tuple[int, int]) -> list[str]:
    """Return curriculum stage labels overlapped by a (min_grade, max_grade) range."""
    lo, hi = grade_range
    stages: list[str] = []
    if lo <= 6 and hi >= 1:
        stages.append("Primary")
    if lo <= 9 and hi >= 7:
        stages.append("Prep")
    if lo <= 12 and hi >= 10:
        stages.append("Secondary")
    return stages


class _IndexedEntry:
    """Internal pre-indexed representation of a glossary entry for fast retrieval."""

    __slots__ = (
        "entry",
        "term_norm",
        "term_base",
        "arabic_norm",
        "pron_norm",
        "example_norm",
        "term_tokens",
        "arabic_tokens",
        "all_tokens",
        "grade_range",
        "stages",
    )

    def __init__(self, entry: dict[str, str]) -> None:
        self.entry = entry
        self.term_norm = normalize_text(entry.get("term", ""))
        # Strip parenthetical notes, e.g. "GCF (greatest common factor)" -> "gcf"
        base_raw = re.sub(r"\([^)]*\)", "", entry.get("term", "")).strip()
        self.term_base = normalize_text(base_raw)
        self.arabic_norm = normalize_text(entry.get("arabic", ""))
        self.pron_norm = normalize_text(entry.get("pronunciation", ""))
        self.example_norm = normalize_text(entry.get("example", ""))

        self.term_tokens = frozenset(tokenize(entry.get("term", "")))
        self.arabic_tokens = frozenset(tokenize(entry.get("arabic", "")))
        self.all_tokens = (
            self.term_tokens
            | self.arabic_tokens
            | frozenset(tokenize(entry.get("pronunciation", "")))
        )
        self.grade_range = parse_level_range(entry.get("level", "")) or (1, 12)
        self.stages = tuple(stages_for_range(self.grade_range))


class GlossaryEngine:
    """Fast search, filtering, stats, and contextual retrieval over the MathRex glossary."""

    def __init__(self, glossary_path: str | Path | None = None) -> None:
        self.path = Path(glossary_path) if glossary_path else DEFAULT_GLOSSARY_PATH
        self._items: list[_IndexedEntry] = []
        self._by_term: dict[str, _IndexedEntry] = {}
        self._token_index: dict[str, list[int]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            raise FileNotFoundError(f"Glossary file not found: {self.path}")
        raw_data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw_data, list):
            raise ValueError("Glossary JSON must be a list of term objects.")

        self._items = []
        self._by_term = {}
        self._token_index = {}

        for idx, item in enumerate(raw_data):
            entry = {
                "term": str(item.get("term", "")).strip(),
                "arabic": str(item.get("arabic", "")).strip(),
                "pronunciation": str(item.get("pronunciation", "")).strip(),
                "level": str(item.get("level", "")).strip(),
                "example": str(item.get("example", "")).strip(),
            }
            indexed = _IndexedEntry(entry)
            self._items.append(indexed)

            if indexed.term_norm:
                self._by_term[indexed.term_norm] = indexed
            if indexed.term_base and indexed.term_base not in self._by_term:
                self._by_term[indexed.term_base] = indexed

            for tok in indexed.all_tokens:
                self._token_index.setdefault(tok, []).append(idx)

    @property
    def count(self) -> int:
        """Total number of glossary terms loaded."""
        return len(self._items)

    def all_entries(self) -> list[dict[str, str]]:
        """Return copies of all glossary entries."""
        return [dict(item.entry) for item in self._items]

    def get_by_term(self, term: str) -> dict[str, str] | None:
        """Look up a single entry by English term (case-insensitive, supports shorthand)."""
        key = normalize_text(term)
        if not key:
            return None
        hit = self._by_term.get(key)
        return dict(hit.entry) if hit else None

    @staticmethod
    def _matches_level(item: _IndexedEntry, target_range: tuple[int, int]) -> bool:
        lo, hi = item.grade_range
        t_lo, t_hi = target_range
        return lo <= t_hi and hi >= t_lo

    def filter_by_level(self, level: str) -> list[dict[str, str]]:
        """Return all glossary entries relevant to a grade level or stage.

        Examples: ``P1``, ``P6``, ``Prep``, ``Prep2``, ``S1``, ``Sec3``, ``Primary``.
        """
        target = parse_level_range(level)
        if target is None:
            return []
        return [
            dict(item.entry)
            for item in self._items
            if self._matches_level(item, target)
        ]

    def search(
        self,
        query: str = "",
        *,
        level: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Search glossary by English term, Arabic meaning, pronunciation, or level.

        Args:
            query: Search string in English, Arabic, or pronunciation phonetic form.
            level: Optional grade/stage filter (e.g. ``P4``, ``Prep``, ``S2``).
            limit: Maximum number of results to return.

        Returns:
            List of matching glossary entry dicts ordered by relevance.
        """
        target_range = parse_level_range(level) if level else None
        if level and target_range is None:
            return []

        q_norm = normalize_text(query)
        if not q_norm:
            results = [
                dict(item.entry)
                for item in self._items
                if target_range is None or self._matches_level(item, target_range)
            ]
            return results[: max(1, limit)]

        q_tokens = [t for t in tokenize(query) if t not in _STOPWORDS] or tokenize(query)
        q_token_set = set(q_tokens)

        scored: list[tuple[float, int, _IndexedEntry]] = []
        for idx, item in enumerate(self._items):
            if target_range is not None and not self._matches_level(item, target_range):
                continue

            score = 0.0
            # Exact / base term match
            if q_norm == item.term_norm or q_norm == item.term_base:
                score += 120.0
            elif q_norm == item.arabic_norm:
                score += 115.0
            elif item.term_norm.startswith(q_norm) or item.term_base.startswith(q_norm):
                score += 85.0
            elif q_norm in item.term_norm:
                score += 70.0
            elif q_norm in item.arabic_norm:
                score += 65.0
            elif q_norm in item.pron_norm:
                score += 45.0
            elif q_norm in item.example_norm:
                score += 20.0

            # Token overlap scoring
            if q_token_set:
                term_overlap = len(q_token_set & item.term_tokens)
                arabic_overlap = len(q_token_set & item.arabic_tokens)
                if term_overlap:
                    score += 35.0 * (term_overlap / len(q_token_set))
                if arabic_overlap:
                    score += 30.0 * (arabic_overlap / len(q_token_set))

            # Fuzzy similarity fallback for typos (e.g., "pythagorus", "quadratik")
            if score < 40.0 and len(q_norm) >= 3:
                term_ratio = SequenceMatcher(None, q_norm, item.term_base or item.term_norm).ratio()
                best_tok_ratio = 0.0
                if len(q_tokens) == 1 and item.term_tokens:
                    best_tok_ratio = max(
                        SequenceMatcher(None, q_norm, tok).ratio()
                        for tok in item.term_tokens
                        if len(tok) >= 3
                    ) if any(len(tok) >= 3 for tok in item.term_tokens) else 0.0
                best_en = max(term_ratio, best_tok_ratio)
                if best_en >= 0.72:
                    score += best_en * 55.0
                else:
                    arabic_ratio = SequenceMatcher(None, q_norm, item.arabic_norm).ratio()
                    if arabic_ratio >= 0.72:
                        score += arabic_ratio * 50.0

            if score > 0.0:
                scored.append((score, -idx, item))

        scored.sort(key=lambda tup: (tup[0], tup[1]), reverse=True)
        return [dict(item.entry) for _, _, item in scored[: max(1, limit)]]

    def retrieve_relevant(
        self,
        question: str,
        *,
        level: str | None = None,
        top_k: int = 12,
    ) -> list[dict[str, str]]:
        """Smart contextual retrieval of the top-k glossary terms for a student question.

        Keeps LLM prompts lean and accurate by selecting only the terms relevant to
        the student's question (English, Arabic, or math symbols), with optional
        grade-level boosting.
        """
        if not question or not question.strip():
            if level:
                return self.filter_by_level(level)[: max(1, top_k)]
            return self.all_entries()[: max(1, top_k)]

        q_norm = normalize_text(question)
        raw_tokens = tokenize(question)
        q_tokens = [t for t in raw_tokens if t not in _STOPWORDS]

        # Extract symbolic hints (e.g., '^', '√', '%', 'π', '∫')
        hint_keywords: set[str] = set()
        for sym, words in _SYMBOL_HINTS.items():
            if sym in question:
                for w in words:
                    hint_keywords.update(tokenize(w))

        # Common trig/calculus abbreviations inside questions
        abbrev_map = {
            "sin": "sine",
            "cos": "cosine",
            "tan": "tangent",
            "csc": "cosecant",
            "sec": "secant",
            "cot": "cotangent",
            "log": "logarithm",
            "ln": "natural logarithm",
            "diff": "derivative",
            "dy": "derivative",
            "dx": "derivative",
            "lim": "limit",
            "gcf": "gcf",
            "hcf": "hcf",
            "lcm": "lcm",
            "iqr": "iqr",
        }
        for tok in raw_tokens:
            if tok in abbrev_map:
                hint_keywords.update(tokenize(abbrev_map[tok]))

        target_range = parse_level_range(level) if level else None
        candidate_scores: dict[int, float] = {}

        # 1. Exact phrase containment (highest signal for multi-word math terms)
        for idx, item in enumerate(self._items):
            if item.term_base and len(item.term_base) >= 3 and f" {item.term_base} " in f" {q_norm} ":
                candidate_scores[idx] = candidate_scores.get(idx, 0.0) + 95.0
            elif item.arabic_norm and len(item.arabic_norm) >= 3 and item.arabic_norm in q_norm:
                candidate_scores[idx] = candidate_scores.get(idx, 0.0) + 90.0

        # 2. Inverted token index lookup for question tokens
        for tok in set(q_tokens):
            for idx in self._token_index.get(tok, ()):
                item = self._items[idx]
                weight = 32.0 if tok in item.term_tokens else 28.0 if tok in item.arabic_tokens else 14.0
                candidate_scores[idx] = candidate_scores.get(idx, 0.0) + weight

        # 3. Symbol / abbreviation hints
        for kw in hint_keywords:
            for idx in self._token_index.get(kw, ()):
                candidate_scores[idx] = candidate_scores.get(idx, 0.0) + 18.0

        # 4. Grade-level relevance boost (soft boost so cross-grade terms still surface)
        if target_range is not None:
            for idx in list(candidate_scores.keys()):
                if self._matches_level(self._items[idx], target_range):
                    candidate_scores[idx] += 12.0

        ranked = sorted(
            candidate_scores.items(),
            key=lambda kv: (kv[1], -kv[0]),
            reverse=True,
        )
        return [dict(self._items[idx].entry) for idx, _ in ranked[: max(1, top_k)]]

    def get_stats(self) -> dict[str, Any]:
        """Return category, stage, and grade-level statistics for the glossary."""
        stage_counts: Counter[str] = Counter()
        grade_counts: Counter[str] = Counter()
        level_range_counts: Counter[str] = Counter()

        for item in self._items:
            level_range_counts[item.entry["level"]] += 1
            for stage in item.stages:
                stage_counts[stage] += 1
            lo, hi = item.grade_range
            for g in range(lo, hi + 1):
                grade_counts[CANONICAL_GRADES[g - 1]] += 1

        return {
            "total_terms": self.count,
            "by_stage": {
                "Primary": stage_counts["Primary"],
                "Prep": stage_counts["Prep"],
                "Secondary": stage_counts["Secondary"],
            },
            "by_grade": {grade: grade_counts[grade] for grade in CANONICAL_GRADES},
            "unique_level_ranges": len(level_range_counts),
            "top_level_ranges": level_range_counts.most_common(10),
        }

    def format_for_prompt(
        self,
        entries: list[dict[str, str]] | None = None,
        *,
        compact: bool = False,
    ) -> str:
        """Format glossary entries into pipe-delimited lines for LLM system prompts."""
        source = entries if entries is not None else self.all_entries()
        lines: list[str] = []
        for e in source:
            if compact:
                lines.append(
                    f"{e['term']}|{e['arabic']}|{e['pronunciation']}|{e['level']}"
                )
            else:
                lines.append(
                    f"{e['term']}|{e['arabic']}|{e['pronunciation']}|{e['level']}|{e['example']}"
                )
        return "\n".join(lines)


@lru_cache(maxsize=1)
def get_glossary_engine() -> GlossaryEngine:
    """Return a cached singleton instance of GlossaryEngine."""
    return GlossaryEngine()

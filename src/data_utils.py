import hashlib
import json
import os
import re
import sqlite3
from collections.abc import Iterable
from typing import Any

import pandas as pd

__all__ = [
    "TURKMEDNLI_COLUMNS",
    "TURKMEDNLI_PARSED_COLUMNS",
    "clean_de_identification_marker",
    "needs_unit_conversion",
    "format_abbr_values",
    "make_cache_key",
    "SqliteCheckpoint",
    "write_jsonl",
    "read_jsonl_nullable",
]

# Exact 16-column schema and order of the released PhysioNet TurkMedNLI dataset
TURKMEDNLI_COLUMNS = [
    "sentence1",
    "sentence1_tr",
    "sentence1_abbreviations",
    "sentence1_abbreviations_expanded",
    "sentence1_abbreviations_expanded_tr",
    "sentence1_normalized",
    "sentence1_normalized_tr",
    "pairID",
    "gold_label",
    "sentence2",
    "sentence2_tr",
    "sentence2_abbreviations",
    "sentence2_abbreviations_expanded",
    "sentence2_abbreviations_expanded_tr",
    "sentence2_normalized",
    "sentence2_normalized_tr",
]

# 20-column schema extending TURKMEDNLI_COLUMNS with Stanza UD dependency parses
TURKMEDNLI_PARSED_COLUMNS = [
    "sentence1",
    "sentence1_tr",
    "sentence1_tr_parse",
    "sentence1_abbreviations",
    "sentence1_abbreviations_expanded",
    "sentence1_abbreviations_expanded_tr",
    "sentence1_normalized",
    "sentence1_normalized_tr",
    "sentence1_normalized_tr_parse",
    "pairID",
    "gold_label",
    "sentence2",
    "sentence2_tr",
    "sentence2_tr_parse",
    "sentence2_abbreviations",
    "sentence2_abbreviations_expanded",
    "sentence2_abbreviations_expanded_tr",
    "sentence2_normalized",
    "sentence2_normalized_tr",
    "sentence2_normalized_tr_parse",
]

_DEID_PAREN = re.compile(
    r"\(\s*(?:[0-9]+(?:[/-][0-9]+)*[/-])?\[\*\*.*?\*\*\](?:[/-][0-9]+(?:[/-][0-9]+)*)?\s*\)",
    re.DOTALL,
)
_DEID_MARKER = re.compile(
    r"(?:[0-9]+(?:[/-][0-9]+)*[/-])?\[\*\*.*?\*\*\](?:[/-][0-9]+(?:[/-][0-9]+)*)?",
    re.DOTALL,
)
_DEID_CLEANUP_RULES = (
    (_DEID_PAREN, " "),
    (_DEID_MARKER, " "),
    (re.compile(r"\(\s*[,;:]+\s*"), "("),
    (re.compile(r"\s*[,;:]+\s*\)"), ")"),
    (re.compile(r"\(\s*\)"), ""),
    (re.compile(r"\[\s*\]"), ""),
    (re.compile(r"\s+([,.;:!?%])"), r"\1"),
    (re.compile(r"([(\[])\s+"), r"\1"),
    (re.compile(r"\s+([)\]])"), r"\1"),
    (re.compile(r",\s*,+"), ","),
    (re.compile(r",\s*\."), "."),
    (re.compile(r"(?<!\.)\.{2}(?!\.)"), "."),
)

_IMPERIAL_OR_TIME_UNIT_PATTERN = re.compile(
    r"(?:"
    r"°\s*F\b|\bdegrees?\s+F\b|\bfahrenheit\b|\d+(?:\.\d+)?\s*F\b"
    r"|\blbs?\b|\bpounds?\b|\d+(?:\.\d+)?\s*#"
    r"|\bft\b|\bfeet\b|\bfoot\b|\binch(?:es)?\b|\d+(?:\.\d+)?\s*in\b|\d+'\s*\d*\"?"
    r"|\bmiles?\b|\d+(?:\.\d+)?\s*mi\b"
    r"|\bfl\.?\s*oz\b|\boz\b|\bounces?\b"
    r"|\b\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)\b"
    r")",
    re.IGNORECASE,
)


def clean_de_identification_marker(text: str) -> str:
    """Removes MIMIC/MedNLI de-identification markers and cleans surrounding spacing.

    Strips ``[**...**]`` placeholders (including parenthesized wrappers and glued
    numeric/date fragments like ``5/[**3492**]``) while preserving clinical
    punctuation, ellipses, and non-empty parentheses.

    Args:
        text (str): Raw clinical sentence that may contain de-identification markers.

    Returns:
        str: Cleaned sentence with normalized single-space whitespace.

    Example:
        >>> clean_de_identification_marker("Dr. ([**Name**]) seen [**Date**].")
        'Dr. seen.'
    """
    cleaned = str(text)
    if "[**" not in cleaned:
        return " ".join(cleaned.split())
    for pattern, repl in _DEID_CLEANUP_RULES:
        cleaned = pattern.sub(repl, cleaned)
    return " ".join(cleaned.split())


def needs_unit_conversion(text: str) -> bool:
    """Checks whether text may contain imperial units or 12-hour timestamps.

    Used as a fast-path filter in normalization to skip LLM calls when a sentence
    has no detected abbreviations and no convertible Fahrenheit, pound, foot/inch,
    mile, ounce, or AM/PM expressions.

    Args:
        text (str): Clinical sentence to inspect.

    Returns:
        bool: ``True`` if an imperial unit or 12-hour timestamp pattern matches,
        otherwise ``False``.

    Example:
        >>> needs_unit_conversion("Temp 99.2°F at 3:00 PM.")
        True
        >>> needs_unit_conversion("Weight 74 kg, BP 120/80 mmHg.")
        False
    """
    return bool(_IMPERIAL_OR_TIME_UNIT_PATTERN.search(str(text)))


def _to_json_null(value: Any) -> Any:
    if value is None or isinstance(value, (str, bytes)):
        return value
    if isinstance(value, (list, tuple)):
        return [_to_json_null(v) for v in value]
    if isinstance(value, dict):
        return {k: _to_json_null(v) for k, v in value.items()}
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None
    return value


def format_abbr_values(values: Any) -> str | None:
    """Formats abbreviation or expansion lists as ``'[v1|v2|...]'`` strings.

    Handles ``None``, ``NaN``, empty sequences, and already-formatted strings
    idempotently so values can be safely re-formatted across pipeline stages.

    Args:
        values (Any): Sequence of strings, an already-formatted string, or null.

    Returns:
        str | None: Pipe-delimited bracketed string, or ``None`` when empty/null.

    Example:
        >>> format_abbr_values(["HTN", "DM"])
        '[HTN|DM]'
        >>> format_abbr_values([]) is None
        True
    """
    values = _to_json_null(values)
    if values is None:
        return None
    if isinstance(values, str):
        stripped = values.strip()
        return stripped or None
    if isinstance(values, (list, tuple)):
        cleaned = [str(v).strip() for v in values if str(v).strip()]
        return "[" + "|".join(cleaned) + "]" if cleaned else None
    return None


def make_cache_key(*parts: Any) -> str:
    """Computes a deterministic SHA-256 cache key from arbitrary JSON-serializable parts.

    Hashes inputs so disk checkpoints never store raw clinical sentences as keys.

    Args:
        *parts (Any): Sequence of strings, lists, or null values identifying a job.

    Returns:
        str: 64-character lowercase hexadecimal SHA-256 digest.
    """
    payload = json.dumps(_to_json_null(list(parts)), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SqliteCheckpoint:
    """ACID key-value resume cache backed by Python's standard-library ``sqlite3``.

    Stores JSON-encoded values keyed by opaque hashes (e.g., from
    ``make_cache_key``) using WAL journaling for crash-safe persistence across
    long LLM or translation runs. Supports the context-manager protocol.

    Args:
        path (str | os.PathLike): Filesystem path for the SQLite checkpoint file.
            Parent directories are created automatically.

    Example:
        >>> with SqliteCheckpoint("run.sqlite") as cache:
        ...     cache.set("k1", "translated text")
        ...     assert cache.get("k1") == "translated text"
    """

    def __init__(self, path: str | os.PathLike):
        self.path = os.fspath(path)
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self._conn.commit()

    def __enter__(self) -> "SqliteCheckpoint":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        """Closes the underlying SQLite database connection."""
        self._conn.close()

    def __contains__(self, key: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM cache WHERE key = ?", (key,)
        ).fetchone()
        return row is not None

    def __len__(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieves and JSON-decodes the cached value for ``key``.

        Args:
            key (str): Cache key to look up.
            default (Any): Value returned when ``key`` is not present.

        Returns:
            Any: Decoded Python object, or ``default`` if missing.
        """
        row = self._conn.execute(
            "SELECT value FROM cache WHERE key = ?", (key,)
        ).fetchone()
        return json.loads(row[0]) if row is not None else default

    def set(self, key: str, value: Any) -> None:
        """Persists a single key-value entry in an immediate ACID transaction.

        Args:
            key (str): Cache key.
            value (Any): JSON-serializable value (``NaN`` scalars become ``null``).
        """
        payload = json.dumps(_to_json_null(value), ensure_ascii=False, allow_nan=False)
        self._conn.execute(
            "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)",
            (key, payload),
        )
        self._conn.commit()

    def set_many(self, items: Iterable[tuple[str, Any]]) -> None:
        """Persists multiple ``(key, value)`` entries in a single atomic transaction.

        Args:
            items (Iterable[tuple[str, Any]]): Pairs of ``(key, value)`` to upsert.
        """
        rows = [
            (key, json.dumps(_to_json_null(value), ensure_ascii=False, allow_nan=False))
            for key, value in items
        ]
        if not rows:
            return
        self._conn.executemany(
            "INSERT OR REPLACE INTO cache (key, value) VALUES (?, ?)", rows
        )
        self._conn.commit()


def write_jsonl(df: pd.DataFrame, path: str | os.PathLike) -> None:
    """Writes a DataFrame to UTF-8 JSONL with nulls strictly serialized as JSON ``null``.

    Prevents ``NaN`` tokens from leaking into JSONL files (``allow_nan=False``) and
    preserves UTF-8 Turkish characters without ASCII escaping.

    Args:
        df (pandas.DataFrame): Table of records to write.
        path (str | os.PathLike): Destination ``.jsonl`` file path. Parent
            directories are created automatically.
    """
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in df.to_dict(orient="records"):
            clean = {k: _to_json_null(v) for k, v in record.items()}
            f.write(json.dumps(clean, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl_nullable(path: str | os.PathLike) -> pd.DataFrame:
    """Reads a UTF-8 JSONL file into a DataFrame preserving JSON ``null`` as Python ``None``.

    Avoids ``pandas.read_json``'s coercion of ``null`` string columns into
    ``float('nan')``, ensuring truthiness and ``pd.notna`` checks remain reliable
    across pipeline stages.

    Args:
        path (str | os.PathLike): Path to the input ``.jsonl`` file.

    Returns:
        pandas.DataFrame: Object-typed DataFrame where missing values are ``None``.
    """
    with open(path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    return df.astype(object).where(pd.notna(df), None)

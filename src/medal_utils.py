import json
import os
from typing import Iterator

import pandas as pd

__all__ = [
    "extend_text",
    "abbreviation_extraction",
    "remove_abbreviations_from_extended",
    "iter_examples_abbreviation_finder",
    "write_examples_abbreviation_finder_jsonl",
]


def extend_text(row: pd.Series) -> str:
    """Replaces abbreviated words in a MeDAL row with their full ``LABEL`` expansions.

    Uses zero-based word indices from ``row["LOCATION"]`` and corresponding
    pipe-separated expansions from ``row["LABEL"]``.

    Args:
        row (pandas.Series): Row containing ``"TEXT"``, ``"LOCATION"``, and
            ``"LABEL"`` string fields.

    Returns:
        str: Sentence with each located abbreviation replaced by its expansion.

    Example:
        >>> row = pd.Series({"TEXT": "Patient has HTN today.", "LOCATION": "2", "LABEL": "hypertension"})
        >>> extend_text(row)
        'Patient has hypertension today.'
    """
    words = str(row["TEXT"]).split()
    locations = str(row["LOCATION"]).split("|")
    labels = str(row["LABEL"]).split("|")
    for loc, label in zip(locations, labels):
        words[int(loc)] = label
    return " ".join(words)


def abbreviation_extraction(row: pd.Series) -> str:
    """Extracts pipe-separated abbreviations from a MeDAL row using ``LOCATION`` indices.

    Args:
        row (pandas.Series): Row containing ``"TEXT"`` and pipe-separated
            zero-based word positions in ``"LOCATION"``.

    Returns:
        str: Extracted abbreviations joined by ``"|"``.

    Example:
        >>> row = pd.Series({"TEXT": "Patient has HTN and DM.", "LOCATION": "2|4"})
        >>> abbreviation_extraction(row)
        'HTN|DM.'
    """
    words = str(row["TEXT"]).split()
    locations = map(int, str(row["LOCATION"]).split("|"))
    return "|".join(words[loc] for loc in locations)


def remove_abbreviations_from_extended(row: pd.Series) -> str:
    """Removes residual standalone abbreviation tokens from an expanded MeDAL text.

    Matches tokens case-insensitively against pipe-separated entries in
    ``row["ABBREVIATIONS"]`` without mutating ``row``.

    Args:
        row (pandas.Series): Row containing ``"TEXT_EXTENDED"`` and
            ``"ABBREVIATIONS"`` string fields.

    Returns:
        str: Expanded text with matching abbreviation tokens removed.

    Example:
        >>> row = pd.Series({"TEXT_EXTENDED": "had hypertension htn today", "ABBREVIATIONS": "HTN"})
        >>> remove_abbreviations_from_extended(row)
        'had hypertension today'
    """
    abbreviations = {abbr.lower() for abbr in row["ABBREVIATIONS"].split("|")}
    filtered = [w for w in row["TEXT_EXTENDED"].split() if w.lower() not in abbreviations]
    return " ".join(filtered)


def iter_examples_abbreviation_finder(
    df: pd.DataFrame,
    system_prompts: dict,
    dev_instruction: str,
    positive: bool = True,
) -> Iterator[dict]:
    """Yields chat-formatted SFT examples one by one for MeDAL abbreviation detection.

    Cycles deterministically through ``system_prompts``. Positive examples map
    ``TEXT`` to the ``**abbreviations**`` / ``**abbreviations_extended**`` format;
    negative examples map ``TEXT_EXTENDED`` to ``"No abbreviations found."``.

    Args:
        df (pandas.DataFrame): MeDAL DataFrame with ``TEXT``, ``ABBREVIATIONS``,
            and ``LABEL`` columns (plus ``TEXT_EXTENDED`` when ``positive=False``).
        system_prompts (dict): Mapping of prompt IDs to role-based system prompts.
        dev_instruction (str): Shared instruction appended to each system prompt.
        positive (bool): ``True`` for positive examples, ``False`` for negative.

    Yields:
        dict: Single chat example ``{"messages": [...]}`` with ``developer``,
        ``user``, and ``assistant`` turns.
    """
    dev_instruction = dev_instruction.strip()
    sys_values = list(system_prompts.values())

    for i, row in enumerate(df.itertuples()):
        system_msg = sys_values[i % len(sys_values)]
        if positive:
            user_input = row.TEXT
            assistant_final = (
                f"**abbreviations**: [{row.ABBREVIATIONS}] "
                f"**abbreviations_extended**: [{row.LABEL}]"
            )
        else:
            user_input = row.TEXT_EXTENDED
            assistant_final = "No abbreviations found."

        yield {
            "messages": [
                {"role": "developer", "content": system_msg + "\n" + dev_instruction},
                {"role": "user", "content": user_input},
                {"role": "assistant", "content": assistant_final},
            ]
        }


def write_examples_abbreviation_finder_jsonl(
    file_path: str | os.PathLike,
    df: pd.DataFrame,
    system_prompts: dict,
    dev_instruction: str,
    positive: bool = True,
) -> int:
    """Streams chat-formatted MeDAL SFT examples directly to a UTF-8 JSONL file.

    Args:
        file_path (str | os.PathLike): Destination ``.jsonl`` path. Parent
            directories are created automatically.
        df (pandas.DataFrame): Source MeDAL DataFrame.
        system_prompts (dict): Role-based system prompt mapping rotated per row.
        dev_instruction (str): Shared extraction instruction appended to prompts.
        positive (bool): ``True`` for positive examples, ``False`` for negative.

    Returns:
        int: Total number of JSONL examples written.
    """
    parent = os.path.dirname(os.path.abspath(file_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    count = 0
    with open(file_path, "w", encoding="utf-8") as f:
        for example in iter_examples_abbreviation_finder(
            df, system_prompts, dev_instruction, positive
        ):
            f.write(json.dumps(example, ensure_ascii=False) + "\n")
            count += 1
    return count

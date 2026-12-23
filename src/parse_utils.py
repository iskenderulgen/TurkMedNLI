import math
from typing import Any

__all__ = [
    "format_dependency_parse",
    "validate_dependency_parse",
]


def format_dependency_parse(doc: Any, skip_punct: bool = True) -> str:
    """Formats a Stanza ``Document`` into ``token->(UPOS|deprel|head_idx)`` format.

    Offsets token indices across multi-sentence documents so every head index
    points to its exact 0-based position in the serialized string (or ``ROOT``
    for sentence roots). When ``skip_punct=True``, punctuation tokens are omitted
    and any token attached to a punctuation head walks up to the nearest
    non-punctuation ancestor. Inner whitespace inside a token is replaced with
    ``_`` so whitespace splitting stays unambiguous.

    Args:
        doc (Any): Parsed Stanza ``Document`` (or duck-typed object with
            ``sentences[*].words``).
        skip_punct (bool): If ``True``, excludes ``UPOS == "PUNCT"`` tokens and
            remaps indices cleanly.

    Returns:
        str: Space-separated dependency parse string, or ``""`` for empty docs.

    Example:
        "Hastanın ateşi var." ->
        "Hastanın->(NOUN|nmod:poss|1) ateşi->(NOUN|nsubj|2) var->(ADJ|root|ROOT)"
    """
    if doc is None or not getattr(doc, "sentences", None):
        return ""

    old_to_new: dict[tuple[int, int], int] = {}
    word_lookup: dict[tuple[int, int], Any] = {}
    new_idx = 0

    for s_idx, sent in enumerate(doc.sentences):
        for w in sent.words:
            word_lookup[(s_idx, w.id)] = w
            if not (skip_punct and w.upos == "PUNCT"):
                old_to_new[(s_idx, w.id)] = new_idx
                new_idx += 1

    parts: list[str] = []
    for s_idx, sent in enumerate(doc.sentences):
        for w in sent.words:
            if skip_punct and w.upos == "PUNCT":
                continue
            head_id = w.head
            seen = {w.id}
            while skip_punct and head_id != 0:
                head_word = word_lookup.get((s_idx, head_id))
                if head_word is None or head_word.upos != "PUNCT" or head_word.head in seen:
                    break
                seen.add(head_id)
                head_id = head_word.head
            head_repr = "ROOT" if head_id == 0 else str(old_to_new.get((s_idx, head_id), "ROOT"))
            token_text = "_".join(str(w.text).split()) or str(w.text)
            parts.append(f"{token_text}->({w.upos}|{w.deprel}|{head_repr})")
    return " ".join(parts)


def validate_dependency_parse(parse_string: Any) -> bool:
    """Validates a serialized dependency parse string's syntax and head-index bounds.

    Confirms every whitespace-delimited token follows ``token->(UPOS|deprel|head)``
    where ``head`` is either ``"ROOT"`` or an integer within ``[0, num_tokens)``.
    Null or empty values are treated as valid (corresponding to null input rows).

    Args:
        parse_string (Any): Serialized parse string, ``None``, or ``NaN``.

    Returns:
        bool: ``True`` if null/empty or every token passes syntax and bounds
        checks; otherwise ``False``.

    Example:
        >>> validate_dependency_parse("Hastanın->(NOUN|nmod:poss|1) ateşi->(NOUN|nsubj|2) var->(ADJ|root|ROOT)")
        True
        >>> validate_dependency_parse("Hasta->(NOUN|nsubj|5) var->(ADJ|root|ROOT)")
        False
    """
    if (
        parse_string is None
        or (isinstance(parse_string, float) and math.isnan(parse_string))
        or type(parse_string).__name__ == "NAType"
    ):
        return True
    if not isinstance(parse_string, str):
        return False
    stripped = parse_string.strip()
    if not stripped:
        return True

    tokens = stripped.split()
    num_tokens = len(tokens)
    for token in tokens:
        if "->" not in token:
            return False
        _, meta = token.rsplit("->", 1)
        if not (meta.startswith("(") and meta.endswith(")")):
            return False
        fields = meta[1:-1].split("|")
        if len(fields) != 3:
            return False
        head = fields[2]
        if head != "ROOT":
            try:
                head_idx = int(head)
            except ValueError:
                return False
            if not (0 <= head_idx < num_tokens):
                return False
    return True

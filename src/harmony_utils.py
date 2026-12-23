from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

__all__ = [
    "FINAL_CHANNEL_MARKER",
    "RETURN_TOKEN",
    "HARMONY_STOP_TOKENS",
    "AbbreviationItem",
    "AbbreviationResponse",
    "get_harmony_stop_token_ids",
    "compile_harmony_json_grammar",
    "extract_harmony_final",
    "parse_abbreviation_json",
]

FINAL_CHANNEL_MARKER = "<|channel|>final<|message|>"
RETURN_TOKEN = "<|return|>"
HARMONY_STOP_TOKENS = (RETURN_TOKEN, "<|end|>", "<|endoftext|>")

_NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class AbbreviationItem(BaseModel):
    """Single validated clinical abbreviation entry returned by GPT-OSS Part 1.

    Attributes:
        abbreviation (str): Non-empty abbreviation surface form.
        expanded (str): Non-empty English full expansion in clinical context.
        expanded_tr (str): Non-empty Turkish medical equivalent.
    """

    model_config = ConfigDict(extra="forbid")
    abbreviation: _NonEmptyStr
    expanded: _NonEmptyStr
    expanded_tr: _NonEmptyStr


class AbbreviationResponse(BaseModel):
    """Top-level strict JSON schema for GPT-OSS Part 1 abbreviation detection.

    Attributes:
        abbreviations (list[AbbreviationItem]): Ordered list of detected
            abbreviation triples (empty list when none exist).
    """

    model_config = ConfigDict(extra="forbid")
    abbreviations: list[AbbreviationItem]


def get_harmony_stop_token_ids(tokenizer: Any) -> set[int]:
    """Resolves valid integer token IDs for GPT-OSS Harmony stop tokens.

    Args:
        tokenizer (Any): Hugging Face tokenizer for a GPT-OSS Harmony model.

    Returns:
        set[int]: Token IDs corresponding to ``HARMONY_STOP_TOKENS`` that exist
        in ``tokenizer``'s vocabulary.
    """
    return {
        tok_id
        for tok in HARMONY_STOP_TOKENS
        if isinstance((tok_id := tokenizer.convert_tokens_to_ids(tok)), int)
        and tok_id >= 0
    }


def compile_harmony_json_grammar(
    tokenizer: Any,
    schema_model: type[BaseModel] = AbbreviationResponse,
    *,
    vocab_size: int | None = None,
    max_whitespace_cnt: int = 1,
):
    """Compiles an ``xgrammar`` ``StructuralTag`` grammar for GPT-OSS Harmony output.

    Leaves the ``analysis`` reasoning channel unconstrained and enforces strict
    JSON schema decoding after ``<|channel|>final<|message|>`` until ``<|return|>``.
    Pair the returned compiled grammar with
    ``xgrammar.contrib.hf.LogitsProcessor(compiled_grammar)``.

    Args:
        tokenizer (Any): Hugging Face tokenizer used for generation.
        schema_model (type[BaseModel]): Pydantic model defining the required JSON
            schema for the final channel.
        vocab_size (int | None): Optional model vocabulary size override when the
            model embedding table is padded beyond ``len(tokenizer)``.
        max_whitespace_cnt (int): Maximum consecutive whitespace characters allowed
            inside generated JSON.

    Returns:
        xgrammar.CompiledGrammar: Compiled grammar ready for ``LogitsProcessor``.
    """
    import xgrammar as xgr
    from xgrammar import structural_tag as st

    stop_id = tokenizer.convert_tokens_to_ids(RETURN_TOKEN)
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(
        tokenizer,
        vocab_size=vocab_size,
        stop_token_ids=[stop_id] if isinstance(stop_id, int) and stop_id >= 0 else None,
    )
    tag = st.StructuralTag(
        format=st.TriggeredTagsFormat(
            triggers=[FINAL_CHANNEL_MARKER],
            tags=[
                st.TagFormat(
                    begin=FINAL_CHANNEL_MARKER,
                    content=st.JSONSchemaFormat(
                        json_schema=schema_model.model_json_schema(),
                        max_whitespace_cnt=max_whitespace_cnt,
                    ),
                    end=RETURN_TOKEN,
                )
            ],
            at_least_one=False,
            stop_after_first=True,
        )
    )
    return xgr.GrammarCompiler(tokenizer_info).compile_grammar(
        xgr.Grammar.from_structural_tag(tag)
    )


def extract_harmony_final(response: str) -> str | None:
    """Extracts the final-channel text from a decoded GPT-OSS Harmony response.

    Prevents analysis/reasoning traces from leaking downstream when generation
    exhausts ``max_new_tokens`` before reaching ``<|channel|>final<|message|>``.

    Args:
        response (str): Decoded model generation with special tokens preserved.

    Returns:
        str | None: Stripped final-channel payload, or ``None`` if the final
        channel marker is missing or empty.
    """
    if not isinstance(response, str) or FINAL_CHANNEL_MARKER not in response:
        return None
    content = response.rsplit(FINAL_CHANNEL_MARKER, 1)[-1]
    for stop_token in HARMONY_STOP_TOKENS:
        if stop_token in content:
            content = content.split(stop_token, 1)[0]
    content = content.strip()
    return content or None


def parse_abbreviation_json(
    response: str,
) -> tuple[list[str] | None, list[str] | None, list[str] | None]:
    """Validates a GPT-OSS abbreviation JSON response into three aligned lists.

    Accepts either a full Harmony multi-channel response or a raw final-channel
    JSON string and validates it strictly against ``AbbreviationResponse``.

    Args:
        response (str): Model output string containing the JSON payload.

    Returns:
        tuple[list[str] | None, list[str] | None, list[str] | None]: Three aligned
        lists ``(abbreviations, expanded, expanded_tr)``, or ``(None, None, None)``
        when ``abbreviations`` is empty.

    Raises:
        ValueError: If ``response`` is empty, missing the Harmony final channel,
            or fails Pydantic schema validation.

    Example:
        >>> parse_abbreviation_json(
        ...     '{"abbreviations":[{"abbreviation":"HTN","expanded":"Hypertension","expanded_tr":"Hipertansiyon"}]}'
        ... )
        (['HTN'], ['Hypertension'], ['Hipertansiyon'])
    """
    if not isinstance(response, str) or not response.strip():
        raise ValueError("Empty model response")

    if "<|channel|>" in response:
        content = extract_harmony_final(response)
        if content is None:
            raise ValueError("Missing final channel in Harmony response")
    else:
        content = response.split(RETURN_TOKEN, 1)[0].strip()

    try:
        parsed = AbbreviationResponse.model_validate_json(content)
    except ValidationError as exc:
        raise ValueError(f"Invalid abbreviation JSON: {exc}") from exc

    if not parsed.abbreviations:
        return None, None, None
    return (
        [item.abbreviation for item in parsed.abbreviations],
        [item.expanded for item in parsed.abbreviations],
        [item.expanded_tr for item in parsed.abbreviations],
    )

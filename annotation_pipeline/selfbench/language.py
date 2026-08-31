"""English-language contract checks for benchmark annotations."""

from __future__ import annotations

import unicodedata
from typing import Any


LANGUAGE = "en"


def non_latin_letters(value: Any) -> list[str]:
    """Return alphabetic characters that do not belong to a Latin script."""

    text = str(value)
    return [
        character
        for character in text
        if character.isalpha()
        and "LATIN" not in unicodedata.name(character, "")
    ]


def is_english_annotation(value: Any) -> bool:
    """Accept English text and reject CJK or other non-Latin-script drift."""

    if isinstance(value, dict):
        return all(
            is_english_annotation(key) and is_english_annotation(item)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return all(is_english_annotation(item) for item in value)
    if value is None or isinstance(value, (bool, int, float)):
        return True
    return not non_latin_letters(value)


def require_english_annotation(value: Any, field: str) -> None:
    """Fail closed when a benchmark language field contains another script."""

    invalid = non_latin_letters(value)
    if invalid:
        preview = "".join(invalid[:8])
        raise ValueError(f"{field} must be English; found non-Latin letters: {preview!r}")

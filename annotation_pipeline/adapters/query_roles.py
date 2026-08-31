"""Shared role names for modality-neutral SelfBench queries."""

from __future__ import annotations


# ``O`` is the observer role in the public query contract.  ``W``--``Z`` are
# kept for functional regions so that the common four-object/four-region case
# remains easy to read.  Large scenes must never reuse any of those roles.
_ENTITY_QUERY_LABELS = tuple("ABCDEFGHIJKLMNPQRSTUV")
_REGION_QUERY_LABELS = tuple("WXYZ")


def entity_query_label(index: int) -> str:
    if index < 0:
        raise ValueError("query label index must be non-negative")
    if index < len(_ENTITY_QUERY_LABELS):
        return _ENTITY_QUERY_LABELS[index]
    return f"OBJ{index + 1}"


def region_query_label(index: int) -> str:
    if index < 0:
        raise ValueError("query label index must be non-negative")
    if index < len(_REGION_QUERY_LABELS):
        return _REGION_QUERY_LABELS[index]
    return f"REG{index + 1}"

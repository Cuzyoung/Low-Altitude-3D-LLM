#!/usr/bin/env python3
"""Qwen3.5 adapter for the SelfBench LLM provider contract.

This process is intentionally stateless.  vLLM lifecycle belongs to the GPU-window
launcher, not this adapter, so an idle adapter can never keep GPU memory allocated.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


SYSTEM_PROMPT = """You compile grounded SelfBench metadata and QA into strict JSON.
Never invent an object, region, event, relation, measurement, or answer. Use only the
provided structured evidence. Preserve IDs and answer semantics. Every natural-language
value must be written in English, regardless of the input media or source dataset.
Return one JSON object and no Markdown."""


TASK_DEFAULT_MAX_TOKENS = {
    "summarize_scene": 2048,
    "rewrite_qa": 1536,
    "answer_check": 512,
}


def _compact_payload(task: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Keep only fields the language-only task can actually consume."""
    if task == "rewrite_qa":
        return {
            "instruction": payload.get("instruction"),
            "questions": [
                {
                    "qa_id": row.get("qa_id"),
                    "question": row.get("question"),
                    "options": row.get("options"),
                }
                for row in payload.get("questions") or []
            ],
        }
    if task == "answer_check":
        return {
            "questions": [
                {
                    "qa_id": row.get("qa_id"),
                    "question": row.get("question"),
                    "options": row.get("options"),
                    "answer": row.get("answer"),
                }
                for row in payload.get("questions") or []
            ],
        }
    if task == "summarize_scene":
        graph = dict(payload.get("scene_graph") or {})
        return {
            "scene_graph": {
                "scene_id": graph.get("scene_id"),
                "entities": [
                    {
                        key: row.get(key)
                        for key in ("entity_id", "label", "centroid", "extent", "support_views")
                    }
                    for row in graph.get("entities") or []
                ],
                "regions": [
                    {
                        key: row.get(key)
                        for key in ("region_id", "label", "entity_ids", "centroid", "extent")
                    }
                    for row in graph.get("regions") or []
                ],
                # Full audit records contain local mask paths and repeated prose.  They
                # are required by the deterministic auditor, but not by the language
                # summarizer.  Preserve every event and its grounded semantics while
                # excluding those context-heavy implementation details.
                "events": [
                    {
                        **{
                            key: row.get(key)
                            for key in (
                                "event_id",
                                "type",
                                "status",
                                "severity",
                                "participants",
                                "region_id",
                                "evidence",
                            )
                        },
                        "audit_rule_id": (row.get("gold_audit") or {}).get("rule_id"),
                        "audit_passed": (row.get("gold_audit") or {}).get("passed"),
                    }
                    for row in graph.get("events") or []
                ],
                "cross_modal": graph.get("cross_modal") or {},
            },
            "instruction": payload.get("instruction"),
        }
    return payload


def _task_prompt(task: str, payload: dict[str, Any]) -> str:
    instructions = {
        "summarize_scene": (
            "Return {summary: string, normalized_vocabulary: object, evidence_ids: array}. "
            "The summary and normalized vocabulary must be English and grounded only in "
            "the supplied scene graph. Keep summary under 120 words. In "
            "normalized_vocabulary, list each unique source label at most once rather "
            "than repeating entities. Keep evidence_ids to at most 32 representative "
            "entity, region, or event IDs."
        ),
        "rewrite_qa": (
            "Return {questions: {qa_id: rewritten_question}}. Rewrite wording only; "
            "write English only and preserve roles, options, semantics, and answerability."
        ),
        "answer_check": (
            "Return {answers: {qa_id: answer_letter}}. Recompute from supplied structured "
            "facts; do not use unstated visual assumptions."
        ),
    }
    if task not in instructions:
        raise ValueError(f"unsupported Qwen adapter task: {task}")
    return instructions[task] + "\nINPUT_JSON:\n" + json.dumps(
        _compact_payload(task, payload),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _parse_json_content(content: str) -> dict[str, Any]:
    value = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", value, flags=re.DOTALL)
    if fenced:
        value = fenced.group(1)
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("Qwen response root must be a JSON object")
    return parsed


def _max_tokens_for_task(task: str) -> int:
    """Return a task-safe output budget bounded by the legacy global setting.

    Production historically set ``SELFBENCH_QWEN_MAX_TOKENS=4096`` for every task.
    That is useful as a global ceiling, but a scene summary does not need 4096 output
    tokens and reserving them can reject a large, otherwise valid prompt.  A task-
    specific variable may adjust the default while the legacy setting remains a cap.
    """
    default = TASK_DEFAULT_MAX_TOKENS.get(task, 1024)
    task_key = f"SELFBENCH_QWEN_{task.upper()}_MAX_TOKENS"
    task_limit = int(os.environ.get(task_key, str(default)))
    global_limit = int(os.environ.get("SELFBENCH_QWEN_MAX_TOKENS", str(task_limit)))
    return max(1, min(task_limit, global_limit))


def invoke(task: str, payload: dict[str, Any]) -> dict[str, Any]:
    base_url = os.environ.get("SELFBENCH_VLLM_URL", "http://127.0.0.1:8000/v1").rstrip("/")
    model = os.environ.get("SELFBENCH_QWEN_MODEL", "Qwen/Qwen3.5-35B-A3B")
    timeout = int(os.environ.get("SELFBENCH_VLLM_TIMEOUT", "900"))
    request_body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _task_prompt(task, payload)},
        ],
        "temperature": 0.0,
        "max_tokens": _max_tokens_for_task(task),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(request_body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ.get("SELFBENCH_VLLM_API_KEY", "EMPTY"),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"vLLM returned HTTP {exc.code}: {body[:1000]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"vLLM is unavailable at {base_url}: {exc}") from exc
    try:
        content = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"invalid OpenAI-compatible response: {result}") from exc
    return _parse_json_content(str(content))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.request.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit("request root must be an object")
    result = invoke(args.task, payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.output)


if __name__ == "__main__":
    main()

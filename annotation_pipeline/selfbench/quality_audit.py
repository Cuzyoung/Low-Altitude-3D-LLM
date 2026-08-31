"""Post-run evidence quality audit for domain calibration."""

from __future__ import annotations

import html
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from selfbench.io import read_json, write_json


AUDIT_SCHEMA = "selfbench-quality-audit-v1"


def _quantile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return round(ordered[lower] * (1 - weight) + ordered[upper] * weight, 6)


def _stats(values: Iterable[float | int | None]) -> dict[str, Any]:
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return {"count": 0}
    return {
        "count": len(clean),
        "min": round(min(clean), 6),
        "p05": _quantile(clean, 0.05),
        "p25": _quantile(clean, 0.25),
        "median": round(statistics.median(clean), 6),
        "p75": _quantile(clean, 0.75),
        "p95": _quantile(clean, 0.95),
        "max": round(max(clean), 6),
    }


def _scene_row(scene_dir: Path) -> dict[str, Any]:
    ingest = read_json(scene_dir / "00_ingest" / "scene.json")
    metadata = ingest.get("metadata", {})
    state = read_json(scene_dir / "state.json")
    graph_path = scene_dir / "30_fusion" / "scene_graph.json"
    graph = read_json(graph_path) if graph_path.is_file() else {}
    validation_path = scene_dir / "70_validation" / "report.json"
    validation = read_json(validation_path) if validation_path.is_file() else {}
    accepted = bool(validation.get("ok")) and (scene_dir / "final" / "questions.jsonl").is_file()
    objects = list(graph.get("entities", [])) + list(graph.get("regions", []))
    cross_modal_objects = [item.get("cross_modal", {}) for item in objects]
    failed = [
        (stage, value)
        for stage, value in state.get("stages", {}).items()
        if value.get("status") == "failed"
    ]
    failure_stage = failed[-1][0] if failed else None
    failure_error = failed[-1][1].get("error") if failed else None
    facts_path = scene_dir / "50_facts" / "all.jsonl"
    qa_path = scene_dir / "60_qa" / "all_questions.jsonl"
    line_count = lambda path: sum(1 for line in path.open(encoding="utf-8") if line.strip()) if path.is_file() else 0
    cm = graph.get("cross_modal", {})
    return {
        "scene_id": ingest["scene_id"],
        "dataset": metadata.get("dataset", ingest.get("source", "unknown")),
        "media_type": ingest.get("media_type"),
        "is_replacement": bool(metadata.get("replacement_for_scene_id")),
        "replacement_for_scene_id": metadata.get("replacement_for_scene_id"),
        "accepted": accepted,
        "failure_stage": failure_stage,
        "failure_error": failure_error,
        "point_count": graph.get("point_count"),
        "entity_count": len(graph.get("entities", [])),
        "region_count": len(graph.get("regions", [])),
        "event_count": len(graph.get("events", [])),
        "eligible_entity_count": cm.get("eligible_entity_count", 0),
        "eligible_region_count": cm.get("eligible_region_count", 0),
        "rejected_entity_count": cm.get("rejected_entity_count", 0),
        "rejected_region_count": cm.get("rejected_region_count", 0),
        "cross_modal_passed": cm.get("passed"),
        "repeat_stable": cm.get("primary_repeat", {}).get("stable"),
        "fact_count": line_count(facts_path),
        "qa_candidate_count": line_count(qa_path),
        "projection_precision": _stats(item.get("projection_precision") for item in cross_modal_objects),
        "mask_coverage": _stats(item.get("mask_coverage") for item in cross_modal_objects),
        "support_view_count": _stats(item.get("support_view_count") for item in cross_modal_objects),
        "object_point_count": _stats(item.get("point_count") for item in cross_modal_objects),
    }


def _group(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(field, "unknown"))].append(row)
    result = {}
    for name, items in sorted(grouped.items()):
        accepted = sum(bool(item["accepted"]) for item in items)
        result[name] = {
            "attempted": len(items),
            "accepted": accepted,
            "rejected": len(items) - accepted,
            "acceptance_rate": round(accepted / len(items), 4),
            "initial_attempted": sum(not item["is_replacement"] for item in items),
            "initial_accepted": sum(item["accepted"] and not item["is_replacement"] for item in items),
        }
    return result


def _metric_across_objects(rows: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    # Scene medians prevent a scene with many instances from dominating calibration.
    return _stats(row[metric].get("median") for row in rows)


def _normalized_failure(value: str | None) -> str:
    if not value:
        return "unknown"
    return re.sub(r"selfbench-scene-\d+: ", "<scene>: ", value)


def build_quality_audit(run_root: Path, output_dir: Path) -> dict[str, Any]:
    scene_dirs = sorted(path.parent for path in (run_root / "scenes").glob("*/state.json"))
    if not scene_dirs:
        raise ValueError(f"no completed scene attempts found under {run_root}")
    rows = [_scene_row(path) for path in scene_dirs]
    accepted = [row for row in rows if row["accepted"]]
    rejected = [row for row in rows if not row["accepted"]]
    initial = [row for row in rows if not row["is_replacement"]]
    report = {
        "schema_version": AUDIT_SCHEMA,
        "run_root": str(run_root.resolve()),
        "scope": {
            "attempted_scene_count": len(rows),
            "accepted_scene_count": len(accepted),
            "rejected_scene_count": len(rejected),
            "initial_scene_count": len(initial),
            "initial_accepted_count": sum(row["accepted"] for row in initial),
            "replacement_attempt_count": sum(row["is_replacement"] for row in rows),
            "overall_acceptance_rate": round(len(accepted) / len(rows), 4),
            "initial_acceptance_rate": round(sum(row["accepted"] for row in initial) / len(initial), 4),
        },
        "by_dataset": _group(rows, "dataset"),
        "by_media_type": _group(rows, "media_type"),
        "accepted_scene_metrics": {
            "point_count": _stats(row["point_count"] for row in accepted),
            "entity_count": _stats(row["entity_count"] for row in accepted),
            "region_count": _stats(row["region_count"] for row in accepted),
            "event_count": _stats(row["event_count"] for row in accepted),
            "fact_count": _stats(row["fact_count"] for row in accepted),
            "qa_candidate_count": _stats(row["qa_candidate_count"] for row in accepted),
            "projection_precision_scene_median": _metric_across_objects(accepted, "projection_precision"),
            "mask_coverage_scene_median": _metric_across_objects(accepted, "mask_coverage"),
            "object_point_count_scene_median": _metric_across_objects(accepted, "object_point_count"),
        },
        "rejection_reasons": dict(
            sorted(Counter(_normalized_failure(row["failure_error"]) for row in rejected).items())
        ),
        "calibration_decision": {
            "automatic_threshold_change": False,
            "decision": "keep-current-evidence-thresholds",
            "reason": "Pilot distributions are observational; thresholds must not be relaxed without manual review of boundary cases and an external 3D reference.",
            "next_gate": [
                "Stratify manual review by dataset and media type.",
                "Review samples immediately above and below each evidence threshold.",
                "Calibrate metric scale only against an external LiDAR/control subset.",
            ],
        },
        "scenes": rows,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "quality_audit.json", report)
    (output_dir / "quality_audit.html").write_text(_render_html(report), encoding="utf-8")
    return report


def _table_group(title: str, rows: dict[str, Any]) -> str:
    body = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{v['attempted']}</td><td>{v['accepted']}</td>"
        f"<td>{v['rejected']}</td><td>{v['acceptance_rate']:.1%}</td>"
        f"<td>{v['initial_accepted']}/{v['initial_attempted']}</td></tr>"
        for name, v in rows.items()
    )
    return f"<h2>{title}</h2><table><thead><tr><th>分组</th><th>尝试</th><th>通过</th><th>拒绝</th><th>总通过率</th><th>首轮通过</th></tr></thead><tbody>{body}</tbody></table>"


def _render_html(report: dict[str, Any]) -> str:
    scope = report["scope"]
    metrics = report["accepted_scene_metrics"]
    metric_rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{value.get('min','-')}</td><td>{value.get('p25','-')}</td>"
        f"<td>{value.get('median','-')}</td><td>{value.get('p75','-')}</td><td>{value.get('max','-')}</td></tr>"
        for name, value in metrics.items()
    )
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SelfBench Pilot 质量审计</title><style>
body{{font-family:Inter,"Noto Sans SC",sans-serif;max-width:1180px;margin:40px auto;padding:0 24px;color:#15202b;background:#f7f9fc}}h1,h2{{color:#102a43}}.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}.card,section{{background:white;border:1px solid #d9e2ec;border-radius:12px;padding:18px;box-shadow:0 4px 14px #102a430d}}.card b{{font-size:28px;display:block}}section{{margin-top:18px}}table{{border-collapse:collapse;width:100%;background:white}}th,td{{padding:9px 10px;border-bottom:1px solid #e8eef4;text-align:left}}th{{background:#edf4fb}}code{{background:#edf2f7;padding:2px 5px;border-radius:4px}}.ok{{color:#087f5b}}.warn{{color:#b45309}}@media(max-width:800px){{.cards{{grid-template-columns:1fr 1fr}}}}</style></head><body>
<h1>SelfBench Pilot 质量审计</h1><p>范围：真实 50 场景目标集及自动补位过程中产生的全部尝试。生成规则：观测分布只用于校准决策，不自动降低证据门槛。</p>
<div class="cards"><div class="card"><b>{scope['attempted_scene_count']}</b>总尝试</div><div class="card"><b>{scope['accepted_scene_count']}</b>最终可用</div><div class="card"><b>{scope['rejected_scene_count']}</b>被拒绝</div><div class="card"><b>{scope['initial_acceptance_rate']:.1%}</b>首轮通过率</div></div>
<section>{_table_group('按数据集', report['by_dataset'])}</section><section>{_table_group('按输入形态', report['by_media_type'])}</section>
<section><h2>通过场景的证据分布</h2><table><thead><tr><th>指标</th><th>min</th><th>P25</th><th>median</th><th>P75</th><th>max</th></tr></thead><tbody>{metric_rows}</tbody></table><p>实例级指标先在每个场景内取中位数，再跨场景统计，避免实例很多的场景支配结论。</p></section>
<section><h2>校准结论</h2><p class="ok"><b>保持当前证据阈值，不自动放宽。</b></p><p>下一门禁：按数据集和单图/多图/视频分层抽检；复核阈值上下的边界样本；绝对米制尺度只允许用外部 LiDAR/控制子集校准。</p></section>
<section><h2>机器可读资产</h2><p><code>quality_audit.json</code> 含全部 {scope['attempted_scene_count']} 次尝试的场景级指标、失败原因和来源分组，可直接供后续采样脚本读取。</p></section>
</body></html>"""

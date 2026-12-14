"""Reproducible latency and parity harness for extraction-toolkit.

The suites are JSONL files. Each line is one case::

    {"id": "case-1", "model": "gliner2.1-multi", "text": "...",
     "schema": {"entities": {"person": "people"}},
     "expected": {"entities": [{"text": "Ada", "label": "person"}]}}

``expected`` may contain ``entities``, ``relations`` and ``records``. The
harness compares exact entity spans/labels, relation triples and record fields,
and also records post-warmup latency. Models must already be in the cache; the
harness never downloads.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from extraction_toolkit import Extractor
from extraction_toolkit.schema import ExtractionSchema


def load_cases(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# Compatibility with the original harness API.
_rows = load_cases


def percentile(values: Iterable[float], fraction: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return str(value.get("text")) if value.get("text") is not None else None
    return str(value)


def _entity_key(value: Any) -> tuple[str, str] | None:
    if isinstance(value, Mapping):
        text, label = value.get("text"), value.get("label")
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        text, label = value
    else:
        return None
    if text is None or label is None:
        return None
    return str(text), str(label)


def _relation_key(value: Any) -> tuple[str | None, str | None, str] | None:
    if not isinstance(value, Mapping):
        return None
    label = value.get("label")
    if label is None:
        return None
    return _text(value.get("head")), _text(value.get("tail")), str(label)


def _record_key(value: Mapping[str, Any]) -> tuple[str, str]:
    return str(value.get("type")), json.dumps(
        value.get("fields") or {}, sort_keys=True, ensure_ascii=False, default=str
    )


def _record_fields(value: Mapping[str, Any]) -> set[tuple[str, str, str]]:
    record_type = str(value.get("type"))
    fields = value.get("fields") or {}
    if not isinstance(fields, Mapping):
        return set()
    return {
        (record_type, str(name), json.dumps(field_value, sort_keys=True, ensure_ascii=False, default=str))
        for name, field_value in fields.items()
    }


def _entity_payload(entity: Any) -> dict[str, Any]:
    return {
        "text": entity.text,
        "label": entity.label,
        "start": entity.start,
        "end": entity.end,
        "score": entity.score,
    }


def _relation_payload(relation: Any) -> dict[str, Any]:
    return {
        "head": {"text": relation.head.text, "label": relation.head.label},
        "tail": {"text": relation.tail.text, "label": relation.tail.label},
        "label": relation.label,
        "score": relation.score,
    }


def _record_payload(record: Any) -> dict[str, Any]:
    return {
        "type": record.type,
        "fields": dict(record.fields),
        "score": record.score,
    }


def _ratio(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def compare_case(
    expected: Mapping[str, Any],
    entities: Iterable[dict[str, Any]],
    relations: Iterable[dict[str, Any]],
    records: Iterable[dict[str, Any]],
) -> tuple[bool, dict[str, Any]]:
    actual_entities = {key for item in entities if (key := _entity_key(item)) is not None}
    actual_relations = {key for item in relations if (key := _relation_key(item)) is not None}
    actual_records = list(records)

    expected_entities = {
        key for item in expected.get("entities", []) if (key := _entity_key(item)) is not None
    }
    expected_relations = {
        key for item in expected.get("relations", []) if (key := _relation_key(item)) is not None
    }
    expected_records = list(expected.get("records", []))

    entity_counts = _ratio(
        len(expected_entities & actual_entities),
        len(actual_entities - expected_entities),
        len(expected_entities - actual_entities),
    )
    relation_counts = _ratio(
        len(expected_relations & actual_relations),
        len(actual_relations - expected_relations),
        len(expected_relations - actual_relations),
    )

    expected_record_keys = {_record_key(item) for item in expected_records}
    actual_record_keys = {_record_key(item) for item in actual_records}
    expected_fields = set().union(*(_record_fields(item) for item in expected_records)) if expected_records else set()
    actual_fields = set().union(*(_record_fields(item) for item in actual_records)) if actual_records else set()
    record_counts = _ratio(
        len(expected_fields & actual_fields),
        len(actual_fields - expected_fields),
        len(expected_fields - actual_fields),
    )

    metrics: dict[str, Any] = {}
    if expected.get("entities") is not None:
        metrics["entities"] = entity_counts
    if expected.get("relations") is not None:
        metrics["relations"] = relation_counts
    if expected.get("records") is not None:
        metrics["records"] = record_counts
        metrics["record_exact"] = {
            "matched": int(expected_record_keys == actual_record_keys),
            "cases": 1,
        }

    matched = (
        (expected.get("entities") is None or expected_entities == actual_entities)
        and (expected.get("relations") is None or expected_relations == actual_relations)
        and (expected.get("records") is None or expected_record_keys == actual_record_keys)
    )
    return matched, metrics


def _merge_metrics(target: dict[str, Any], incoming: Mapping[str, Any]) -> None:
    for task in ("entities", "relations", "records"):
        counts = incoming.get(task)
        if counts is None:
            continue
        aggregate = target.setdefault(
            task,
            {"tp": 0, "fp": 0, "fn": 0},
        )
        aggregate["tp"] += counts["tp"]
        aggregate["fp"] += counts["fp"]
        aggregate["fn"] += counts["fn"]
    exact = incoming.get("record_exact")
    if exact is not None:
        aggregate_exact = target.setdefault("record_exact", {"matched": 0, "cases": 0})
        aggregate_exact["matched"] += exact["matched"]
        aggregate_exact["cases"] += exact["cases"]


def _finalize_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for task in ("entities", "relations", "records"):
        counts = metrics.get(task)
        if counts is not None:
            result[task] = _ratio(counts["tp"], counts["fp"], counts["fn"])
    exact = metrics.get("record_exact")
    if exact is not None:
        cases = exact["cases"]
        result["record_exact"] = {
            "matched": exact["matched"],
            "cases": cases,
            "accuracy": exact["matched"] / cases if cases else 0.0,
        }
    return result


def _environment() -> dict[str, Any]:
    environment: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    for module in ("onnxruntime", "numpy", "tokenizers"):
        try:
            imported = __import__(module)
            environment[module] = getattr(imported, "__version__", "unknown")
        except Exception:  # noqa: BLE001 - optional runtime dependency
            environment[module] = None
    return environment


def _actual_payload(result: Any) -> dict[str, Any]:
    return {
        "entities": [_entity_payload(entity) for entity in result.entities],
        "relations": [_relation_payload(relation) for relation in result.relations],
        "records": [_record_payload(record) for record in result.records],
    }


def _run_group(
    model: str,
    variant: str | None,
    cases: list[dict[str, Any]],
    *,
    home: str | None,
    repeats: int,
    default_threshold: float,
) -> dict[str, Any]:
    extractor = Extractor(model, variant=variant, home=home).warmup()
    alias = f"{model}@{extractor.variant}" if extractor.variant else model
    latencies: list[float] = []
    aggregate: dict[str, Any] = {}
    results: list[dict[str, Any]] = []
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "estimated": True}
    try:
        for case in cases:
            schema = ExtractionSchema.from_dict(case["schema"])
            threshold = float(case.get("threshold", default_threshold))
            first_result = None
            first_metrics = None
            first_matched = None
            for repeat in range(repeats):
                started = time.perf_counter()
                result = extractor.extract(case["text"], schema, threshold=threshold)
                elapsed = (time.perf_counter() - started) * 1000.0
                latencies.append(elapsed)
                if repeat == 0:
                    first_result = result
                    first_matched, first_metrics = compare_case(
                        case.get("expected") or {},
                        _entity_payload_list(result.entities),
                        _relation_payload_list(result.relations),
                        _record_payload_list(result.records),
                    )
                    _merge_metrics(aggregate, first_metrics)
            assert first_result is not None
            assert first_metrics is not None
            assert first_matched is not None
            result_usage = first_result.usage
            usage["input_tokens"] += result_usage.input_tokens
            usage["output_tokens"] += result_usage.output_tokens
            usage["total_tokens"] += result_usage.total_tokens
            usage["estimated"] = usage["estimated"] and result_usage.estimated
            results.append(
                {
                    "id": case["id"],
                    "matched": first_matched,
                    "expected": case.get("expected") or {},
                    "actual": _actual_payload(first_result),
                    "metrics": first_metrics,
                    "latency_ms": latencies[-1],
                    "known_issue": case.get("known_issue"),
                }
            )
    finally:
        extractor.close()

    finalized = _finalize_metrics(aggregate)
    return {
        "model": model,
        "variant": extractor_variant(extractor, variant),
        "alias": alias,
        "cases": len(cases),
        "matched_cases": sum(1 for result in results if result["matched"]),
        "known_issues": sum(1 for result in results if result["known_issue"]),
        "metrics": finalized,
        "latency_ms": {
            "runs": len(latencies),
            "p50": percentile(latencies, 0.5),
            "p95": percentile(latencies, 0.95),
        },
        "usage": usage,
        "results": results,
    }


def _entity_payload_list(entities: Iterable[Any]) -> list[dict[str, Any]]:
    return [_entity_payload(entity) for entity in entities]


def _relation_payload_list(relations: Iterable[Any]) -> list[dict[str, Any]]:
    return [_relation_payload(relation) for relation in relations]


def _record_payload_list(records: Iterable[Any]) -> list[dict[str, Any]]:
    return [_record_payload(record) for record in records]


def extractor_variant(extractor: Extractor, requested: str | None) -> str | None:
    return extractor.variant or requested


def run_suite(
    model: str | None,
    suite: Path,
    *,
    variant: str | None = None,
    variants: list[str] | None = None,
    threshold: float = 0.5,
    home: str | None = None,
    repeats: int = 1,
) -> dict[str, Any]:
    cases = load_cases(suite)
    if model is not None:
        cases = [case for case in cases if case.get("model") == model]
    if not cases:
        raise ValueError(f"no cases in {suite} for model {model!r}")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        grouped[str(case["model"])].append(case)

    reports: dict[str, Any] = {}
    for model_id, model_cases in grouped.items():
        if variants:
            run_variants: list[str | None] = list(dict.fromkeys(variants))
        elif variant is not None:
            run_variants = [variant]
        else:
            case_variants = {case.get("variant") for case in model_cases}
            run_variants = [next(iter(case_variants))] if len(case_variants) == 1 else [None]
        for chosen_variant in run_variants:
            report = _run_group(
                model_id,
                chosen_variant,
                model_cases,
                home=home,
                repeats=repeats,
                default_threshold=threshold,
            )
            reports[report["alias"]] = report
    return {
        "suite": str(suite),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "repeats": repeats,
        "environment": _environment(),
        "models": reports,
    }


def _print_summary(reports: Mapping[str, Any]) -> None:
    for alias, report in reports.items():
        metrics = report["metrics"]
        parts = []
        for task in ("entities", "relations", "records"):
            if task in metrics:
                parts.append(f"{task} F1 {metrics[task]['f1']:.3f}")
        if "record_exact" in metrics:
            exact = metrics["record_exact"]
            parts.append(f"records exact {exact['matched']}/{exact['cases']}")
        latency = report["latency_ms"]
        print(
            f"{alias:<38} {report['matched_cases']}/{report['cases']} cases  "
            f"p50 {latency['p50']:.0f} ms  " + "  ".join(parts)
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Only cases for this catalog model.")
    parser.add_argument("--variant", help="Run one variant.")
    parser.add_argument(
        "--variants",
        help="Comma-separated variants to compare (requires --model).",
    )
    parser.add_argument("--suite", type=Path, default=Path("bench/suites/smoke.jsonl"))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--home")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    variants = [item.strip() for item in args.variants.split(",") if item.strip()] if args.variants else None
    if variants and not args.model:
        raise SystemExit("--variants requires --model")
    if variants and args.variant:
        raise SystemExit("use --variant or --variants, not both")
    if args.repeats < 1:
        raise SystemExit("--repeats must be at least 1")
    report = run_suite(
        args.model,
        args.suite,
        variant=args.variant,
        variants=variants,
        threshold=args.threshold,
        home=args.home,
        repeats=args.repeats,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    else:
        _print_summary(report["models"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Latency/throughput harness for extraction-toolkit."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from extraction_toolkit import Extractor


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_suite(
    model: str,
    suite: Path,
    *,
    variant: str | None = None,
    threshold: float = 0.5,
    home: str | None = None,
) -> dict[str, Any]:
    rows = _rows(suite)
    extractor = Extractor(model, variant=variant, home=home).warmup()
    latencies: list[float] = []
    entities = relations = records = 0
    for row in rows:
        started = time.perf_counter()
        result = extractor.extract(row["text"], row["schema"], threshold=threshold)
        latencies.append((time.perf_counter() - started) * 1000.0)
        entities += len(result.entities)
        relations += len(result.relations)
        records += len(result.records)
    extractor.close()
    return {
        "model": model,
        "variant": variant,
        "suite": str(suite),
        "cases": len(rows),
        "latency_ms_p50": statistics.median(latencies) if latencies else None,
        "latency_ms_p95": (
            statistics.quantiles(latencies, n=20)[18] if len(latencies) >= 20 else None
        ),
        "entities": entities,
        "relations": relations,
        "records": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--variant")
    parser.add_argument("--suite", type=Path, default=Path("bench/suites/smoke.jsonl"))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--home")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = run_suite(
        args.model,
        args.suite,
        variant=args.variant,
        threshold=args.threshold,
        home=args.home,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2) if args.json else report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

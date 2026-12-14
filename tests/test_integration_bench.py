from __future__ import annotations

from pathlib import Path

import pytest

from bench.run import run_suite

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path.home() / ".local/share/extraction-toolkit/models"


@pytest.mark.skipif(
    not (MODELS / "gliner-relex-large@fp32").is_dir()
    or not (MODELS / "gliner2.5-multi@fp32").is_dir(),
    reason="benchmark models are not cached",
)
def test_smoke_bench_runs_against_cached_models():
    report = run_suite(None, ROOT / "bench" / "suites" / "smoke.jsonl", repeats=1)
    assert len(report["models"]) == 9
    assert all(model["matched_cases"] == model["cases"] for model in report["models"].values())


@pytest.mark.skipif(
    not (MODELS / "gliner2.5-multi@fp32").is_dir(),
    reason="GLiNER 2.5 is not cached",
)
def test_records_bench_passes_multi_record_case():
    report = run_suite(None, ROOT / "bench" / "suites" / "records.jsonl", repeats=1)
    model = report["models"]["gliner2.5-multi@fp32"]
    assert model["matched_cases"] == 3
    assert model["known_issues"] == 0
    assert model["metrics"]["record_exact"]["accuracy"] == 1.0

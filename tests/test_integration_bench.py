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

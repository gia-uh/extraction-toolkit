from __future__ import annotations

import json
from pathlib import Path

import pytest

from bench.run import compare_case, load_cases, percentile
from extraction_toolkit import catalog
from extraction_toolkit.schema import ExtractionSchema

ROOT = Path(__file__).resolve().parents[1]
SUITES = ROOT / "bench" / "suites"
RESULTS = ROOT / "bench" / "results"


def _suite(name: str) -> list[dict]:
    return load_cases(SUITES / name)


def test_suites_are_valid_and_reference_catalog_models():
    for suite in ("smoke.jsonl", "records.jsonl", "quantization.jsonl", "pii.jsonl"):
        cases = _suite(suite)
        assert cases, suite
        for case in cases:
            assert case["id"]
            assert case["text"]
            assert case["expected"]
            model = catalog.get(case["model"])
            assert model is not None, (suite, case["model"])
            ExtractionSchema.from_dict(case["schema"])
            if case.get("variant") is not None:
                catalog.select_variant(model, case["variant"])


def test_smoke_suite_covers_every_catalog_model():
    cases = _suite("smoke.jsonl")
    assert {case["model"] for case in cases} == {model.id for model in catalog.CATALOG}


def test_records_suite_covers_multi_record_association():
    cases = _suite("records.jsonl")
    assert not any(case.get("known_issue") for case in cases)
    assert any(case["id"] == "record-many-email-association" for case in cases)


def test_compare_case_entities_and_relations():
    matched, metrics = compare_case(
        {
            "entities": [{"text": "Ada", "label": "person"}],
            "relations": [{"head": "Ada", "tail": "Acme", "label": "works_for"}],
        },
        [{"text": "Ada", "label": "person", "start": 0, "end": 3, "score": 1.0}],
        [
            {
                "head": {"text": "Ada", "label": "person"},
                "tail": {"text": "Acme", "label": "organization"},
                "label": "works_for",
                "score": 1.0,
            }
        ],
        [],
    )
    assert matched is True
    assert metrics["entities"]["f1"] == 1.0
    assert metrics["relations"]["f1"] == 1.0


def test_compare_case_counts_false_positives_and_negatives():
    matched, metrics = compare_case(
        {"entities": [{"text": "Ada", "label": "person"}]},
        [{"text": "Acme", "label": "organization", "start": 0, "end": 4, "score": 1.0}],
        [],
        [],
    )
    assert matched is False
    assert metrics["entities"]["tp"] == 0
    assert metrics["entities"]["fp"] == 1
    assert metrics["entities"]["fn"] == 1
    assert metrics["entities"]["f1"] == 0.0


def test_compare_case_record_exactness_catches_association_errors():
    expected = {
        "records": [
            {"type": "contact", "fields": {"name": "Bob", "email": "bob@example.com"}},
            {"type": "contact", "fields": {"name": "Carol", "email": "carol@example.com"}},
        ]
    }
    actual = [
        {"type": "contact", "fields": {"name": "Bob", "email": "carol@example.com"}},
        {"type": "contact", "fields": {"name": "Carol", "email": "bob@example.com"}},
    ]
    matched, metrics = compare_case(expected, [], [], actual)
    assert matched is False
    assert metrics["record_exact"]["matched"] == 0
    assert metrics["records"]["f1"] == 1.0


def test_percentile_interpolates():
    assert percentile([1.0, 2.0, 3.0], 0.5) == 2.0
    assert percentile([1.0, 2.0, 3.0], 0.95) == pytest.approx(2.9)
    assert percentile([], 0.95) is None


def test_versioned_results_are_complete_and_parse():
    files = sorted(RESULTS.glob("2026-12-14-*.json"))
    assert len(files) == 6
    for path in files:
        report = json.loads(path.read_text(encoding="utf-8"))
        assert report["models"]
        for model in report["models"].values():
            assert "metrics" in model
            assert "latency_ms" in model
            assert "results" in model

    smoke = json.loads((RESULTS / "2026-12-14-smoke.json").read_text(encoding="utf-8"))
    assert len(smoke["models"]) == len(catalog.CATALOG)
    assert all(model["matched_cases"] == model["cases"] for model in smoke["models"].values())

    records = json.loads((RESULTS / "2026-12-14-records.json").read_text(encoding="utf-8"))
    record_model = records["models"]["gliner2.5-multi@fp32"]
    assert record_model["known_issues"] == 0
    assert record_model["matched_cases"] == 3
    assert record_model["metrics"]["record_exact"]["accuracy"] == 1.0

    pii = json.loads((RESULTS / "2026-12-14-quant-pii.json").read_text(encoding="utf-8"))
    assert "gliner-pii-multi@int8" in pii["models"]

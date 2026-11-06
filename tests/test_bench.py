from __future__ import annotations

import json

from bench.run import _rows


def test_suite_rows(tmp_path):
    suite = tmp_path / "suite.jsonl"
    suite.write_text(json.dumps({"text": "Ada", "schema": {}}) + "\n", encoding="utf-8")
    assert _rows(suite)[0]["text"] == "Ada"

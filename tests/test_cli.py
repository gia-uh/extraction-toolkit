from __future__ import annotations

import json

import pytest

from extraction_toolkit.cli import main
from extraction_toolkit.models import ModelStore


def test_version():
    with pytest.raises(SystemExit) as caught:
        main(["--version"])
    assert caught.value.code == 0


def test_models_list_json(home, capsys):
    assert main(["--home", str(home), "models", "list", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert {model["id"] for model in payload["models"]} == {
        "gliner2.5-multi",
        "gliner2.1-multi",
        "nuner-zero",
        "nuner-zero-span",
        "gliner-biomed-small",
        "gliner-pii-multi",
        "gliner2-base",
        "gliner-x-large",
        "gliner-relex-large",
    }
    assert payload["current"] is None


def test_models_list_includes_cached_models(home, tmp_path, capsys):
    source = tmp_path / "model"
    source.mkdir()
    (source / "encoder.onnx").write_bytes(b"x")
    ModelStore(home=home).import_model(source, name="demo", adapter="fake")
    assert main(["--home", str(home), "models", "list", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["cached_models"][0]["id"] == "demo"
    assert payload["cached_models"][0]["adapter"] == "fake"


def test_doctor_json(home, capsys):
    assert main(["--home", str(home), "doctor", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["catalog"] == 9
    assert "python" in payload


def test_config_get(home, capsys):
    assert main(["--home", str(home), "config", "get", "current", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "current" in payload


def test_extract_help():
    with pytest.raises(SystemExit) as caught:
        main(["extract", "--help"])
    assert caught.value.code == 0

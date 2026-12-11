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


def test_models_list_json_has_variants_and_defaults(home, capsys):
    assert main(["--home", str(home), "models", "list", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    model = next(item for item in payload["models"] if item["id"] == "gliner2.1-multi")
    assert model["default_variant"] == "q4f16"
    assert "q4f16" in [variant["name"] for variant in model["variants"]]
    variant = next(item for item in model["variants"] if item["name"] == "q4f16")
    assert variant["alias"] == "gliner2.1-multi@q4f16"
    assert variant["default"] is True
    assert variant["cached"] is False
    assert payload["current_variant"] is None


def test_models_variants_json_has_aliases_and_commands(home, capsys):
    assert main(["--home", str(home), "models", "variants", "gliner2.1-multi", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["default_variant"] == "q4f16"
    variant = next(item for item in payload["variants"] if item["name"] == "q4f16")
    assert variant["alias"] == "gliner2.1-multi@q4f16"
    assert variant["default"] is True
    assert variant["download"] == "xtk models download gliner2.1-multi --variant q4f16"
    assert variant["select"] == "xtk models use gliner2.1-multi --variant q4f16"


def test_models_use_accepts_alias(home, tmp_path, capsys):
    source = tmp_path / "model"
    source.mkdir()
    (source / "model.onnx").write_bytes(b"x")
    ModelStore(home=home).import_model(
        source,
        name="gliner2.1-multi",
        variant="q4f16",
        adapter="fake",
        files={"model": "model.onnx"},
    )
    assert main(["--home", str(home), "models", "use", "gliner2.1-multi@q4f16", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["current"] == "gliner2.1-multi"
    assert payload["variant"] == "q4f16"
    assert payload["alias"] == "gliner2.1-multi@q4f16"

    assert main(["--home", str(home), "models", "list", "--json"]) == 0
    listing = json.loads(capsys.readouterr().out)
    model = next(item for item in listing["models"] if item["id"] == "gliner2.1-multi")
    assert model["current"] is True
    assert model["current_variant"] == "q4f16"
    assert model["cached_variants"] == ["q4f16"]
    variant = next(item for item in model["variants"] if item["name"] == "q4f16")
    assert variant["cached"] is True
    assert variant["current"] is True

    assert main(["--home", str(home), "models", "current", "--json"]) == 0
    current = json.loads(capsys.readouterr().out)
    assert current["alias"] == "gliner2.1-multi@q4f16"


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

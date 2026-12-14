from __future__ import annotations

import json
import re
from pathlib import Path

from extraction_toolkit import catalog
from extraction_toolkit.schema import ExtractionSchema

ROOT = Path(__file__).resolve().parents[1]
CARDS = ROOT / "docs" / "models"
PYTHON_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)
JSON_BLOCK = re.compile(r"```json\n(.*?)```", re.DOTALL)

REQUIRED_SECTIONS = (
    "## Variants",
    "## Reproducibility",
    "## Evidence",
    "## Contract notes",
    "## Known limitations",
    "### Library",
    "### CLI",
    "### REST",
)


def test_every_catalog_model_card_has_the_required_sections():
    for model in catalog.CATALOG:
        card = CARDS / f"{model.id}.md"
        assert card.is_file(), model.id
        text = card.read_text(encoding="utf-8")
        missing = [section for section in REQUIRED_SECTIONS if section not in text]
        assert not missing, (model.id, missing)
        assert f"`{model.id}`" in text
        assert model.default_variant is not None
        assert model.default_variant.name in text
        for variant in model.variants:
            assert f"`{variant.name}`" in text
        for digest in model.default_variant.sha256.values():
            assert digest in text


def test_model_card_python_blocks_are_syntactically_valid():
    for model in catalog.CATALOG:
        text = (CARDS / f"{model.id}.md").read_text(encoding="utf-8")
        blocks = PYTHON_BLOCK.findall(text)
        assert blocks, model.id
        for index, block in enumerate(blocks):
            compile(block, f"{model.id}.md#{index}", "exec")


def test_model_card_rest_schemas_parse():
    for model in catalog.CATALOG:
        text = (CARDS / f"{model.id}.md").read_text(encoding="utf-8")
        blocks = JSON_BLOCK.findall(text)
        assert blocks, model.id
        for block in blocks:
            payload = json.loads(block)
            ExtractionSchema.from_dict(payload["schema"])


def test_model_card_index_lists_every_catalog_model():
    text = (CARDS / "README.md").read_text(encoding="utf-8")
    for model in catalog.CATALOG:
        assert f"[{model.name}]({model.id}.md)" in text

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _nav_files(items):
    for item in items:
        if isinstance(item, str):
            yield item
        elif isinstance(item, dict):
            for value in item.values():
                if isinstance(value, str):
                    yield value
                else:
                    yield from _nav_files(value)


def test_mkdocs_nav_targets_exist():
    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    missing = [
        target
        for target in _nav_files(config["nav"])
        if not (ROOT / "docs" / target).is_file()
    ]
    assert not missing, missing


def test_license_guide_exists_and_flags_noncommercial_model():
    text = (ROOT / "docs" / "LICENSES.md").read_text(encoding="utf-8")
    assert "GLiNER-X" in text
    assert "CC BY-NC-SA 4.0" in text
    assert "non-commercial" in text.lower()
    assert "weights are not bundled" in text.lower()


def test_readme_points_to_repository():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "github.matcom.uh.cu/gia-uh/extraction-toolkit" in text

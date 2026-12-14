from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path.home() / ".local/share/extraction-toolkit/models"


@pytest.mark.skipif(
    not (MODELS / "gliner2.1-multi@q4f16").is_dir()
    or not (MODELS / "gliner-relex-large@fp32").is_dir(),
    reason="CLI example models are not cached",
)
def test_cli_examples_script_runs_end_to_end(tmp_path):
    wrapper = tmp_path / "xtk"
    wrapper.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" -m extraction_toolkit "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    environment = os.environ.copy()
    environment["XTK"] = str(wrapper)
    environment["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        ["bash", str(ROOT / "examples" / "cli.sh")],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    assert "batch cases: 3" in completed.stdout

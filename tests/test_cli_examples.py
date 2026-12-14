from __future__ import annotations

import json
import re
import shlex
import subprocess
from pathlib import Path

import yaml

from extraction_toolkit import catalog, cli
from extraction_toolkit.schema import ExtractionSchema

ROOT = Path(__file__).resolve().parents[1]
BASH_BLOCK = re.compile(r"```bash\n(.*?)```", re.DOTALL)


def _commands() -> list[str]:
    paths = [ROOT / "docs" / "EXAMPLES.md", *sorted((ROOT / "docs" / "models").glob("*.md"))]
    commands: list[str] = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        for block in BASH_BLOCK.findall(text):
            joined = block.replace("\\\n", " ")
            for line in joined.splitlines():
                line = line.strip()
                if line.startswith("xtk "):
                    commands.append(line)
    return commands


def _select(identifier: str, variant: str | None) -> None:
    base, alias_variant = catalog.parse_alias(identifier)
    model = catalog.get(base)
    if model is None:
        return
    chosen = variant or alias_variant
    if chosen is not None:
        catalog.select_variant(model, chosen)


def test_cli_script_is_syntactically_valid():
    subprocess.run(["bash", "-n", str(ROOT / "examples" / "cli.sh")], check=True)


def test_cli_example_schemas_and_batch_are_valid():
    for name in ("schema-entities.yaml", "schema-relations.yaml", "schema-records.yaml"):
        data = yaml.safe_load((ROOT / "examples" / name).read_text(encoding="utf-8"))
        ExtractionSchema.from_dict(data)
    rows = [
        json.loads(line)
        for line in (ROOT / "examples" / "batch.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 3
    assert all("text" in row for row in rows)


def test_cli_examples_parse_and_reference_catalog_entries():
    parser = cli.build_parser()
    commands = _commands()
    assert commands
    for command in commands:
        argv = shlex.split(command)
        assert argv[0] == "xtk", command
        args = parser.parse_args(argv[1:])
        if args.command == "models":
            if args.models_command in {"variants", "download", "use", "delete", "verify"}:
                _select(args.model, getattr(args, "variant", None))
        elif args.command in {"extract", "extract-batch", "serve"}:
            _select(args.model, args.variant)

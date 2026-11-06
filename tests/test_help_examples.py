from __future__ import annotations

import argparse
import shlex

from extraction_toolkit import cli


def _walk(parser: argparse.ArgumentParser):
    if parser.epilog and "examples:" in parser.epilog:
        for line in parser.epilog.splitlines()[1:]:
            if line.strip():
                yield line.strip()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for subparser in action.choices.values():
                yield from _walk(subparser)


def test_every_help_example_parses():
    parser = cli.build_parser()
    examples = list(dict.fromkeys(_walk(parser)))
    assert examples
    for example in examples:
        argv = shlex.split(example)
        assert argv[0] == "xtk", example
        parser.parse_args(argv[1:])

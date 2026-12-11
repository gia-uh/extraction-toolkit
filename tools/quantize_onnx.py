#!/usr/bin/env python3
"""Create a weight-only 4-bit ONNX build for a cached model.

The pre-quantized ``q4f16`` exports published by ``onnx-community`` are the
recommended starting point because they are verified to keep quality. Some
catalog models only ship an fp32 graph; this tool creates a local ``q4``
variant with ONNX Runtime's ``MatMulNBits`` weight-only quantizer so those
models can be used with a much smaller disk/RAM footprint.

Examples
--------
Quantize a raw graph and write a single ONNX file::

    python tools/quantize_onnx.py model.onnx model-q4.onnx

Create a local ``q4`` variant for an already cached export::

    python tools/quantize_onnx.py --model gliner-relex-large --from fp32 --to q4

The second form writes ``<home>/models/gliner-relex-large@q4`` and copies the
tokenizer/config files from the source variant. Use it only after checking the
quality of the resulting build on your own data::

    PYTHONPATH=src xtk models verify gliner-relex-large --variant q4
    PYTHONPATH=src xtk extract --model gliner-relex-large --variant q4 \
        --text 'Alice works at Acme in London.' --labels person,organization
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "src").is_dir():
    sys.path.insert(0, str(ROOT / "src"))

from extraction_toolkit.models import ModelStore, _sha256  # noqa: E402


def _quantize(
    source: Path,
    destination: Path,
    *,
    bits: int,
    block_size: int,
    symmetric: bool,
    external_data: bool,
) -> None:
    try:
        from onnxruntime.quantization.matmul_nbits_quantizer import (
            DefaultWeightOnlyQuantConfig,
            MatMulNBitsQuantizer,
        )
    except ImportError as error:  # pragma: no cover - dependency error path
        raise SystemExit(
            "onnxruntime with quantization support is required: "
            "pip install 'onnxruntime>=1.20'"
        ) from error

    config = DefaultWeightOnlyQuantConfig(
        block_size=block_size,
        is_symmetric=symmetric,
        bits=bits,
    )
    quantizer = MatMulNBitsQuantizer(str(source), algo_config=config)
    quantizer.process()
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        quantizer.model.save_model_to_file(
            str(destination),
            use_external_data_format=external_data,
        )
    except (RuntimeError, ValueError):
        if external_data:
            raise
        shutil.rmtree(destination.with_name(destination.name + ".data"), ignore_errors=True)
        quantizer.model.save_model_to_file(
            str(destination),
            use_external_data_format=True,
        )


def _quantize_raw(args: argparse.Namespace) -> int:
    source = Path(args.source).expanduser().resolve()
    destination = Path(args.destination).expanduser().resolve()
    if not source.is_file():
        raise SystemExit(f"source ONNX file not found: {source}")
    _quantize(
        source,
        destination,
        bits=args.bits,
        block_size=args.block_size,
        symmetric=not args.asymmetric,
        external_data=args.external_data,
    )
    print(f"wrote {destination} ({destination.stat().st_size / 1e6:.1f} MB)")
    data = destination.with_name(destination.name + ".data")
    if data.is_file():
        print(f"wrote {data} ({data.stat().st_size / 1e6:.1f} MB)")
    return 0


def _quantize_cached(args: argparse.Namespace) -> int:
    store = ModelStore(home=args.home)
    source = store.get(args.model, args.from_variant)
    if source is None:
        raise SystemExit(
            f"{args.model}@{args.from_variant} is not cached; download it first"
        )
    identifier = source.identifier
    variant = args.to_variant
    if not variant or "@" in variant:
        raise SystemExit("--to must be a simple variant name such as q4")
    target = store.models_dir / f"{identifier}@{variant}"
    if target.exists():
        raise SystemExit(f"{identifier}@{variant} already exists: {target}")

    model_relative = source.files.get("model")
    if model_relative is None:
        raise SystemExit(
            f"{identifier}@{source.variant} has no 'model' role; pass a raw path instead"
        )
    source_model = source.path / model_relative
    if not source_model.is_file():
        raise SystemExit(f"model graph not found: {source_model}")

    partial = target.with_name(f".{target.name}.partial-{datetime.now(UTC).timestamp():.0f}")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    try:
        quantized_model = partial / model_relative
        _quantize(
            source_model,
            quantized_model,
            bits=args.bits,
            block_size=args.block_size,
            symmetric=not args.asymmetric,
            external_data=args.external_data,
        )

        copied: dict[str, str] = {}
        for role, relative in source.files.items():
            if role == "model":
                copied[role] = model_relative
                continue
            origin = source.path / relative
            if not origin.is_file():
                raise SystemExit(f"missing sidecar file for role {role!r}: {origin}")
            destination = partial / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origin, destination)
            copied[role] = relative

        extras: list[str] = []
        quantized_data = quantized_model.with_name(quantized_model.name + ".data")
        if quantized_data.is_file():
            extras.append(str(quantized_data.relative_to(partial)))

        capabilities = source.capabilities.to_dict() if source.capabilities else None
        meta: dict[str, Any] = {
            "identifier": identifier,
            "variant": variant,
            "repo": "local:quantized",
            "revision": "local",
            "files": copied,
            "extra_files": extras,
            "sha256": {
                role: _sha256(partial / relative)
                for role, relative in copied.items()
            },
            "extra_sha256": {
                relative: _sha256(partial / relative) for relative in extras
            },
            "adapter": source.adapter,
            "contract": source.contract or source.adapter,
            "capabilities": capabilities,
            "license": "see upstream",
            "source": "quantized",
            "origin": f"local:{source.path}",
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        (partial / "model.json").write_text(
            json.dumps(meta, indent=2) + "\n",
            encoding="utf-8",
        )
        partial.rename(target)
    except Exception:
        shutil.rmtree(partial, ignore_errors=True)
        raise

    print(f"wrote {target}")
    total = sum(path.stat().st_size for path in target.rglob("*") if path.is_file())
    print(f"size {total / 1e6:.1f} MB")
    print(
        "next: PYTHONPATH=src xtk models verify "
        f"{identifier} --variant {variant}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", help="source ONNX file")
    parser.add_argument("destination", nargs="?", help="destination ONNX file")
    parser.add_argument("--model", help="cached model identifier (e.g. gliner-relex-large)")
    parser.add_argument("--from", dest="from_variant", default="fp32", help="cached source variant")
    parser.add_argument("--to", dest="to_variant", default="q4", help="new local variant name")
    parser.add_argument("--home", help="toolkit home directory")
    parser.add_argument("--bits", type=int, default=4, choices=(4, 8))
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--asymmetric", action="store_true")
    parser.add_argument(
        "--external-data",
        action="store_true",
        help="always store tensors in an external .data file",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="show ONNX Runtime quantization progress",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.verbose:
        logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer").setLevel(
            logging.WARNING
        )
    if args.model:
        return _quantize_cached(args)
    if not args.source or not args.destination:
        parser.error("pass SOURCE DESTINATION or --model ID")
    return _quantize_raw(args)


if __name__ == "__main__":
    sys.exit(main())

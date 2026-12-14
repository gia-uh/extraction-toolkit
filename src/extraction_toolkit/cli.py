"""Command-line interface: ``xtk models|extract|extract-batch|serve|doctor|config``.

The CLI is a thin operational projection of the library. Every command supports
``--json``; expected failures print a clean message instead of a traceback.

Exit codes: ``0`` success, ``1`` runtime/model failure, ``2`` usage/input error,
``3`` verification failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from . import __version__, catalog
from .config import load_config, update_config
from .errors import (
    ExtractionToolkitError,
    InvalidRequestError,
    ModelNotFoundError,
    VerificationError,
)
from .extractor import Extractor
from .models import ModelStore
from .observability import configure_logging
from .options import ExtractionOptions
from .schema import schema as build_schema

PROG = "xtk"
EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_USAGE = 2
EXIT_VERIFICATION = 3


def _add_json(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of text.")


def _with_examples(parser: argparse.ArgumentParser, *examples: str) -> argparse.ArgumentParser:
    parser.epilog = "examples:\n" + "\n".join(f"  {example}" for example in examples)
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    return parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "extraction-toolkit: local encoder extractors (entities, relations, records) on ONNX."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--home", help="Toolkit home (models cache + config).")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show debug logs and tracebacks.")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of text.")
    sub = parser.add_subparsers(dest="command", required=True)

    models = _with_examples(
        sub.add_parser("models", help="Model catalog and cache."),
        "xtk models list",
        "xtk models variants gliner2.5-multi",
    )
    _add_json(models)
    model_sub = models.add_subparsers(dest="models_command")

    models_list = _with_examples(
        model_sub.add_parser("list", help="Catalog variants and cache state."),
        "xtk models list",
        "xtk models list --json",
    )
    _add_json(models_list)

    models_variants = _with_examples(
        model_sub.add_parser("variants", help="Every variant of a model."),
        "xtk models variants gliner2.5-multi",
    )
    models_variants.add_argument("model")
    _add_json(models_variants)

    models_download = _with_examples(
        model_sub.add_parser("download", help="Download one variant (the only network command)."),
        "xtk models download gliner2.5-multi --variant fp16",
    )
    models_download.add_argument("model")
    models_download.add_argument("--variant")
    models_download.add_argument("--revision")
    models_download.add_argument("--force", action="store_true")
    _add_json(models_download)

    models_use = _with_examples(
        model_sub.add_parser("use", help="Set the model (and optional variant) in use."),
        "xtk models use gliner2.5-multi --variant fp16",
    )
    models_use.add_argument("model")
    models_use.add_argument("--variant")
    _add_json(models_use)

    models_current = _with_examples(
        model_sub.add_parser("current", help="Show the model in use."),
        "xtk models current --json",
    )
    _add_json(models_current)

    models_delete = _with_examples(
        model_sub.add_parser("delete", help="Delete a cached variant."),
        "xtk models delete gliner2.5-multi --variant fp16",
    )
    models_delete.add_argument("model")
    models_delete.add_argument("--variant")
    _add_json(models_delete)

    models_verify = _with_examples(
        model_sub.add_parser("verify", help="Check hashes and ONNX sessions."),
        "xtk models verify gliner2.5-multi --variant fp16",
    )
    models_verify.add_argument("model")
    models_verify.add_argument("--variant")
    _add_json(models_verify)

    models_import = _with_examples(
        model_sub.add_parser("import", help="Copy a local model directory into the cache."),
        "xtk models import ./my-model --name my-model --adapter gliner_span",
    )
    models_import.add_argument("path")
    models_import.add_argument("--name")
    models_import.add_argument("--variant", default="local")
    models_import.add_argument("--adapter")
    models_import.add_argument("--files", action="append", default=[], metavar="ROLE=PATH")
    _add_json(models_import)

    extract = _with_examples(
        sub.add_parser("extract", help="Extract entities, relations or records from text."),
        "xtk extract --model gliner2.5-multi --text 'Ada works at Acme.' --labels person,org",
        "xtk extract --model gliformer-large --text-file doc.txt --schema schema.yaml --json",
    )
    extract.add_argument("--model")
    extract.add_argument("--variant")
    extract.add_argument("--text")
    extract.add_argument("--text-file", type=Path)
    extract.add_argument("--schema", type=Path, help="YAML/JSON schema file.")
    extract.add_argument("--labels", help="Comma-separated entity labels (convenience).")
    extract.add_argument("--threshold", type=float, default=0.5)
    extract.add_argument("--entity-threshold", type=float)
    extract.add_argument("--relation-threshold", type=float)
    extract.add_argument("--record-threshold", type=float)
    extract.add_argument("--attribute-threshold", type=float)
    extract.add_argument("--record-mode", choices=("fields", "head"))
    extract.add_argument("--strict", action="store_true")
    extract.add_argument("--threads", type=int, default=4)
    _add_json(extract)

    batch = _with_examples(
        sub.add_parser("extract-batch", help="Run one schema over a JSONL file."),
        "xtk extract-batch --model gliner2.5-multi --input rows.jsonl --schema schema.yaml",
    )
    batch.add_argument("--model")
    batch.add_argument("--variant")
    batch.add_argument("--input", type=Path, required=True)
    batch.add_argument("--schema", type=Path)
    batch.add_argument("--threshold", type=float, default=0.5)
    batch.add_argument("--entity-threshold", type=float)
    batch.add_argument("--relation-threshold", type=float)
    batch.add_argument("--record-threshold", type=float)
    batch.add_argument("--attribute-threshold", type=float)
    batch.add_argument("--threads", type=int, default=4)
    _add_json(batch)

    serve = _with_examples(
        sub.add_parser("serve", help="Start the REST server."),
        "xtk serve --model gliner2.5-multi --port 8000",
    )
    serve.add_argument("--model")
    serve.add_argument("--variant")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--api-key")
    serve.add_argument("--threads", type=int, default=4)
    serve.add_argument("--warmup", action="store_true")
    _add_json(serve)

    doctor = _with_examples(
        sub.add_parser("doctor", help="Check the local environment."),
        "xtk doctor --json",
    )
    _add_json(doctor)

    config = _with_examples(
        sub.add_parser("config", help="Read or write config.json."),
        "xtk config get current",
        "xtk config set current gliner2.5-multi",
    )
    config.add_argument("action", choices=("get", "set"))
    config.add_argument("key")
    config.add_argument("value", nargs="?")
    _add_json(config)

    return parser


def _print(payload: Any, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        return
    if isinstance(payload, (dict, list)):
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    else:
        print(payload)


def _store(args: argparse.Namespace) -> ModelStore:
    return ModelStore(home=args.home)


def _schema_from_args(args: argparse.Namespace) -> Any:
    if args.schema is not None:
        data = yaml.safe_load(args.schema.read_text(encoding="utf-8"))
        return data
    if args.labels:
        labels = {label.strip(): label.strip() for label in args.labels.split(",") if label.strip()}
        if not labels:
            raise InvalidRequestError("--labels needs at least one label")
        return build_schema(entities=labels)
    raise InvalidRequestError("pass --schema or --labels")


def _read_text(args: argparse.Namespace) -> str:
    if args.text:
        return args.text
    if args.text_file:
        return args.text_file.read_text(encoding="utf-8")
    raise InvalidRequestError("pass --text or --text-file")


def _options_from_args(args: argparse.Namespace) -> ExtractionOptions:
    options = ExtractionOptions.from_threshold(args.threshold)
    overrides = {
        "entity_threshold": getattr(args, "entity_threshold", None),
        "relation_threshold": getattr(args, "relation_threshold", None),
        "record_threshold": getattr(args, "record_threshold", None),
        "attribute_threshold": getattr(args, "attribute_threshold", None),
    }
    return replace(
        options,
        **{name: value for name, value in overrides.items() if value is not None},
    )


def _models(args: argparse.Namespace) -> int:
    store = _store(args)
    command = args.models_command
    if command in (None, "list"):
        entries = store.entries()
        current = store.current()
        current_variant = store.current_variant()
        cached_by_model: dict[str, dict[str, Any]] = {}
        for entry in entries:
            cached_by_model.setdefault(entry.identifier, {})[entry.variant] = entry

        rows = []
        cached: dict[str, str] = {}
        for model in catalog.CATALOG:
            default = model.default_variant
            model_cache = cached_by_model.get(model.id, {})
            cached_names = sorted(model_cache)
            if current == model.id and current_variant in model_cache:
                cached[model.id] = current_variant
            elif default is not None and default.name in model_cache:
                cached[model.id] = default.name
            elif cached_names:
                cached[model.id] = cached_names[0]

            variants = []
            for variant in model.variants:
                is_default = variant is default
                is_current = model.id == current and (
                    current_variant == variant.name
                    if current_variant is not None
                    else is_default
                )
                is_cached = variant.name in model_cache
                item = variant.to_dict()
                item.update(
                    {
                        "alias": f"{model.id}@{variant.name}",
                        "default": is_default,
                        "current": is_current,
                        "cached": is_cached,
                        "catalog": True,
                        "download": (
                            f"xtk models download {model.id} --variant {variant.name}"
                        ),
                        "select": f"xtk models use {model.id} --variant {variant.name}",
                    }
                )
                variants.append(item)
            for name, entry in sorted(model_cache.items()):
                if any(variant.name == name for variant in model.variants):
                    continue
                variants.append(
                    {
                        "name": name,
                        "alias": f"{model.id}@{name}",
                        "quant": "local",
                        "size_mb": round(entry.size_bytes / 1e6, 1),
                        "role": "local",
                        "license": model.license,
                        "default": False,
                        "current": model.id == current and current_variant == name,
                        "cached": True,
                        "catalog": False,
                        "path": str(entry.path),
                        "download": None,
                        "select": f"xtk models use {model.id} --variant {name}",
                    }
                )
            rows.append(
                {
                    "id": model.id,
                    "contract": model.contract,
                    "default_variant": default.name if default else None,
                    "current": model.id == current,
                    "current_variant": current_variant if model.id == current else None,
                    "cached_variants": cached_names,
                    "cached": cached.get(model.id),
                    "status": model.status,
                    "capabilities": model.capabilities.to_dict(),
                    "variants": variants,
                }
            )
        catalog_ids = {model.id for model in catalog.CATALOG}
        cached_rows = [
            {
                "id": entry.identifier,
                "variant": entry.variant,
                "alias": f"{entry.identifier}@{entry.variant}",
                "adapter": entry.adapter,
                "size_mb": round(entry.size_bytes / 1e6, 1),
                "path": str(entry.path),
            }
            for entry in entries
            if entry.identifier not in catalog_ids
        ]
        if args.json:
            _print(
                {
                    "models": rows,
                    "cached": cached,
                    "cached_models": cached_rows,
                    "current": current,
                    "current_variant": current_variant,
                },
                True,
            )
        elif not rows and not cached_rows:
            print("No verified models in the catalog yet. See docs/ROADMAP.md.")
        else:
            headers = [
                "current",
                "id",
                "variant",
                "alias",
                "quant",
                "role",
                "size",
                "cached",
            ]
            table: list[list[str]] = []
            for row in rows:
                for item in row["variants"]:
                    label = f"{item['name']}*" if item["default"] else item["name"]
                    table.append(
                        [
                            "★" if item["current"] else "",
                            row["id"],
                            label,
                            item["alias"],
                            item["quant"],
                            item["role"],
                            f"{item['size_mb']:.1f} MB",
                            "✓" if item["cached"] else "",
                        ]
                    )
            for row in cached_rows:
                label = row["variant"]
                table.append(
                    [
                        "★" if row["id"] == current and row["variant"] == current_variant else "",
                        row["id"],
                        label,
                        row["alias"],
                        "local",
                        "local",
                        f"{row['size_mb']:.1f} MB",
                        "✓",
                    ]
                )
            widths = [
                max(len(str(row[column])) for row in [headers, *table])
                for column in range(len(headers))
            ]
            for row in [headers, *table]:
                print(
                    "  ".join(
                        str(value).ljust(width)
                        for value, width in zip(row, widths, strict=True)
                    ).rstrip()
                )
            print("\n* default variant.  ★ current selection.  ✓ downloaded.")
            print("download: xtk models download <id> --variant <name>")
            print("select:   xtk models use <id> --variant <name>")
        return EXIT_OK

    if command == "variants":
        model = catalog.get(args.model)
        if model is None:
            raise ModelNotFoundError(f"{args.model!r} is not a catalog model")
        entries = {
            entry.variant: entry
            for entry in store.entries()
            if entry.identifier == model.id
        }
        default = model.default_variant
        variants = []
        for variant in model.variants:
            item = variant.to_dict()
            item.update(
                {
                    "alias": f"{model.id}@{variant.name}",
                    "default": variant is default,
                    "current": model.id == store.current()
                    and (
                        store.current_variant() == variant.name
                        if store.current_variant() is not None
                        else variant is default
                    ),
                    "cached": variant.name in entries,
                    "catalog": True,
                    "download": f"xtk models download {model.id} --variant {variant.name}",
                    "select": f"xtk models use {model.id} --variant {variant.name}",
                }
            )
            variants.append(item)
        for name, entry in sorted(entries.items()):
            if any(variant.name == name for variant in model.variants):
                continue
            variants.append(
                {
                    "name": name,
                    "alias": f"{model.id}@{name}",
                    "quant": "local",
                    "size_mb": round(entry.size_bytes / 1e6, 1),
                    "role": "local",
                    "license": model.license,
                    "default": False,
                    "current": model.id == store.current()
                    and store.current_variant() == name,
                    "cached": True,
                    "catalog": False,
                    "path": str(entry.path),
                    "download": None,
                    "select": f"xtk models use {model.id} --variant {name}",
                }
            )
        payload = {
            "id": model.id,
            "contract": model.contract,
            "default_variant": default.name if default else None,
            "cached_variants": sorted(entries),
            "variants": variants,
        }
        if args.json:
            _print(payload, True)
        else:
            print(
                f"{model.id} · contract={model.contract} · "
                f"default={default.name if default else '-'}"
            )
            for item in variants:
                label = f"{item['name']}*" if item["default"] else item["name"]
                cached_mark = " ✓" if item["cached"] else ""
                current_mark = " ★" if item["current"] else ""
                print(
                    f"{label:<10} {item['quant']:<10} "
                    f"{item['size_mb']:>8.1f} MB  {item['role']:<8} "
                    f"{item['alias']}{cached_mark}{current_mark}"
                )
                if item.get("license"):
                    print(f"           license:  {item['license']}")
                parity = item.get("parity")
                if parity:
                    print(
                        "           parity: "
                        f"F1 {parity.get('f1')} "
                        f"(ref {parity.get('reference_f1', '-')}, "
                        f"n={parity.get('cases', '?')})"
                    )
                if item["download"]:
                    print(f"           download: {item['download']}")
                print(f"           select:   {item['select']}")
        return EXIT_OK

    if command == "download":
        entry = store.download(args.model, args.variant, args.revision, force=args.force)
        _print(
            {"identifier": entry.identifier, "variant": entry.variant, "path": str(entry.path)}
            if args.json
            else f"downloaded {entry.identifier}@{entry.variant} into {entry.path}",
            args.json,
        )
        return EXIT_OK

    if command == "use":
        store.use(args.model, args.variant)
        current = store.current()
        current_variant = store.current_variant()
        _print(
            {
                "current": current,
                "variant": current_variant,
                "alias": (
                    f"{current}@{current_variant}"
                    if current is not None and current_variant is not None
                    else current
                ),
            }
            if args.json
            else f"now using {current}"
            + (f"@{current_variant}" if current_variant else ""),
            args.json,
        )
        return EXIT_OK

    if command == "current":
        current = store.current()
        current_variant = store.current_variant()
        _print(
            {
                "current": current,
                "variant": current_variant,
                "alias": (
                    f"{current}@{current_variant}"
                    if current is not None and current_variant is not None
                    else current
                ),
            }
            if args.json
            else f"{current or '(none)'}"
            + (f"@{current_variant}" if current_variant else ""),
            args.json,
        )
        return EXIT_OK

    if command == "delete":
        store.delete(args.model, args.variant)
        _print({"deleted": args.model, "variant": args.variant}, args.json)
        return EXIT_OK

    if command == "verify":
        report = store.verify(args.model, args.variant)
        _print(report, args.json)
        return EXIT_OK if report.get("ok") else EXIT_VERIFICATION

    if command == "import":
        files: dict[str, str] = {}
        for item in args.files:
            if "=" not in item:
                raise InvalidRequestError("--files entries must be ROLE=PATH")
            role, path = item.split("=", 1)
            files[role] = path
        entry = store.import_model(
            args.path,
            args.name,
            adapter=args.adapter,
            files=files,
            variant=args.variant,
        )
        _print({"identifier": entry.identifier, "variant": entry.variant, "path": str(entry.path)}, args.json)
        return EXIT_OK

    raise InvalidRequestError(f"unknown models command {command!r}")


def _extract(args: argparse.Namespace) -> int:
    text = _read_text(args)
    schema = _schema_from_args(args)
    extractor = Extractor(
        args.model,
        variant=args.variant,
        home=args.home,
        threads=args.threads,
        strict=args.strict,
    )
    result = extractor.extract(
        text,
        schema,
        options=_options_from_args(args),
        record_mode=getattr(args, "record_mode", None),
        strict=args.strict,
    )
    _print(result.to_payload(), args.json)
    return EXIT_OK


def _extract_batch(args: argparse.Namespace) -> int:
    schema = _schema_from_args(args)
    rows = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    texts = [str(row["text"]) for row in rows]
    extractor = Extractor(args.model, variant=args.variant, home=args.home, threads=args.threads)
    results = extractor.extract_many(texts, schema, options=_options_from_args(args))
    _print({"results": [result.to_payload() for result in results]}, args.json)
    return EXIT_OK


def _doctor(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "python": sys.version.split()[0],
        "version": __version__,
        "home": str(load_config(args.home).home),
        "catalog": len(catalog.CATALOG),
        "implemented_adapters": sorted(catalog.IMPLEMENTED_ADAPTERS),
    }
    for module in ("onnxruntime", "tokenizers", "fastapi", "yaml"):
        try:
            __import__(module)
            payload[module] = True
        except ImportError:
            payload[module] = False
    _print(payload, args.json)
    return EXIT_OK


def _config(args: argparse.Namespace) -> int:
    config = load_config(args.home)
    if args.action == "get":
        if not hasattr(config, args.key):
            raise InvalidRequestError(f"unknown config key {args.key!r}")
        _print({args.key: getattr(config, args.key)}, args.json)
        return EXIT_OK
    if args.value is None:
        raise InvalidRequestError("config set needs a value")
    config = update_config(args.home, **{args.key: args.value})
    _print({args.key: getattr(config, args.key)}, args.json)
    return EXIT_OK


def _serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError as error:  # pragma: no cover - depends on environment
        raise InvalidRequestError(
            'the server needs the [server] extra: pip install "extraction-toolkit[server]"'
        ) from error
    from .server import create_app

    app = create_app(
        model_id=args.model,
        variant=args.variant,
        home=args.home,
        threads=args.threads,
        api_key=args.api_key,
        warmup=args.warmup,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.verbose:
        configure_logging("DEBUG")
    try:
        if args.command == "models":
            return _models(args)
        if args.command == "extract":
            return _extract(args)
        if args.command == "extract-batch":
            return _extract_batch(args)
        if args.command == "serve":
            return _serve(args)
        if args.command == "doctor":
            return _doctor(args)
        if args.command == "config":
            return _config(args)
        parser.error(f"unknown command {args.command!r}")
        return EXIT_USAGE
    except VerificationError as error:
        if args.json:
            print(json.dumps(error.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(f"verification failed: {error}", file=sys.stderr)
        return EXIT_VERIFICATION
    except ExtractionToolkitError as error:
        if args.json:
            print(json.dumps(error.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(f"error: {error}", file=sys.stderr)
        return EXIT_RUNTIME if not isinstance(error, InvalidRequestError) else EXIT_USAGE
    except Exception as error:  # noqa: BLE001 - CLI boundary
        if args.verbose:
            import traceback

            traceback.print_exc()
        else:
            print(f"error: {error}", file=sys.stderr)
        return EXIT_RUNTIME


__all__ = ["build_parser", "main"]

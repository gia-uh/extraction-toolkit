"""Populate the local extraction-toolkit cache with the v1 model families.

The script is intentionally explicit: each entry records the repo/revision, the
role -> file map, the license and the SHA256 of every file. It does not add
models to ``CATALOG``; that happens only after an adapter and its I/O are
verified.

Examples
--------
    uv run python tools/download_local_models.py
    uv run python tools/download_local_models.py --only gliner2.5-multi
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_DEST = Path.home() / ".local/share/extraction-toolkit/models"
DEFAULT_MININVOX = Path.home() / "Workspace/mininvox/models/gliner25"
MANIFEST = Path(__file__).resolve().parents[1] / "models.local.json"

CAPABILITIES: dict[tuple[str, str], dict[str, Any]] = {
    ("gliner2.5-multi", "fp32"): {
        "tasks": ["entities", "relations", "records"],
        "architectures": ["boundary"],
        "decoders": {
            "entities": ["boundary"],
            "relations": ["relation_scorer"],
            "records": ["fields"],
        },
        "relation_input": "joint",
        "record_modes": ["fields"],
        "modalities": ["text"],
        "languages": ["multi", "en"],
        "max_context": 512,
    },
    ("gliner2.5-multi", "int8"): {
        "tasks": ["entities", "relations", "records"],
        "architectures": ["boundary"],
        "decoders": {
            "entities": ["boundary"],
            "relations": ["relation_scorer"],
            "records": ["fields"],
        },
        "relation_input": "joint",
        "record_modes": ["fields"],
        "modalities": ["text"],
        "languages": ["multi", "en"],
        "max_context": 512,
    },
    ("gliner2.1-multi", "fp16"): {
        "tasks": ["entities"],
        "architectures": ["span"],
        "decoders": {"entities": ["span_grid"]},
        "relation_input": "text",
        "record_modes": [],
        "modalities": ["text"],
        "languages": ["multi"],
        "max_context": 384,
    },
    ("nuner-zero", "fp16"): {
        "tasks": ["entities"],
        "architectures": ["token"],
        "decoders": {"entities": ["token"]},
        "relation_input": "text",
        "record_modes": [],
        "modalities": ["text"],
        "languages": ["en"],
        "max_context": 384,
    },
    ("nuner-zero-span", "fp16"): {
        "tasks": ["entities"],
        "architectures": ["marker"],
        "decoders": {"entities": ["span"]},
        "relation_input": "text",
        "record_modes": [],
        "modalities": ["text"],
        "languages": ["en"],
        "max_context": 384,
    },
    ("gliformer-base", "fp32"): {
        "tasks": ["entities", "relations", "records"],
        "architectures": ["joint"],
        "decoders": {
            "entities": ["ner"],
            "relations": ["relations"],
            "records": ["structuring"],
        },
        "relation_input": "joint",
        "record_modes": ["head"],
        "modalities": ["text"],
        "languages": ["en"],
        "max_context": 384,
    },
    ("gliner-relex-base", "fp16"): {
        "tasks": ["entities", "relations"],
        "architectures": ["joint"],
        "decoders": {"entities": ["span"], "relations": ["span_scorer"]},
        "relation_input": "joint",
        "record_modes": [],
        "modalities": ["text"],
        "languages": ["en"],
        "max_context": 384,
    },
}

MODELS: tuple[dict[str, Any], ...] = (
    {
        "id": "gliner2.5-multi",
        "variant": "fp32",
        "adapter": "gliner25_boundary",
        "license": "apache-2.0",
        "source": {
            "kind": "local",
            "path": "",
            "origin": "local:mininvox/models/gliner25",
        },
        "files": {
            "encoder": "encoder.onnx",
            "boundary": "boundary.onnx",
            "relation_scorer": "relation_scorer.onnx",
            "tokenizer": "tokenizer.json",
            "config": "gliner2_config.json",
        },
    },
    {
        "id": "gliner2.5-multi",
        "variant": "int8",
        "adapter": "gliner25_boundary",
        "license": "apache-2.0",
        "source": {
            "kind": "local",
            "path": "",
            "origin": "local:mininvox/models/gliner25",
        },
        "files": {
            "encoder": "encoder_int8.onnx",
            "boundary": "boundary.onnx",
            "relation_scorer": "relation_scorer_int8.onnx",
            "tokenizer": "tokenizer.json",
            "config": "gliner2_config.json",
        },
    },
    {
        "id": "gliner2.1-multi",
        "variant": "fp16",
        "adapter": "gliner_span",
        "license": "apache-2.0",
        "source": {
            "kind": "hub",
            "repo": "onnx-community/gliner_multi-v2.1",
            "revision": "6ddaeb9413b0e71ad8457da1aab378a165b24058",
            "origin": "huggingface:onnx-community/gliner_multi-v2.1",
        },
        "files": {
            "model": "onnx/model_fp16.onnx",
            "tokenizer": "tokenizer.json",
            "config": "config.json",
            "gliner_config": "gliner_config.json",
        },
        "allow": [
            "onnx/model_fp16.onnx",
            "tokenizer.json",
            "tokenizer_config.json",
            "config.json",
            "gliner_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "spm.model",
        ],
    },
    {
        "id": "nuner-zero",
        "variant": "fp16",
        "adapter": "nuner_zero",
        "license": "mit",
        "source": {
            "kind": "hub",
            "repo": "onnx-community/NuNER_Zero",
            "revision": "fe2a966130fe3ca7d4c2d1a6366745776f53c021",
            "origin": "huggingface:onnx-community/NuNER_Zero",
        },
        "files": {
            "model": "onnx/model_fp16.onnx",
            "tokenizer": "tokenizer.json",
            "config": "config.json",
            "gliner_config": "gliner_config.json",
        },
        "allow": [
            "onnx/model_fp16.onnx",
            "tokenizer.json",
            "tokenizer_config.json",
            "config.json",
            "gliner_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "spm.model",
        ],
    },
    {
        "id": "nuner-zero-span",
        "variant": "fp16",
        "adapter": "nuner_zero",
        "license": "mit",
        "source": {
            "kind": "hub",
            "repo": "onnx-community/NuNER_Zero-span",
            "revision": "d1d6eec6228f60f75b3ffdea099b6841c0b16b56",
            "origin": "huggingface:onnx-community/NuNER_Zero-span",
        },
        "files": {
            "model": "onnx/model_fp16.onnx",
            "tokenizer": "tokenizer.json",
            "config": "config.json",
            "gliner_config": "gliner_config.json",
        },
        "allow": [
            "onnx/model_fp16.onnx",
            "tokenizer.json",
            "tokenizer_config.json",
            "config.json",
            "gliner_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "spm.model",
        ],
    },
    {
        "id": "gliformer-base",
        "variant": "fp32",
        "adapter": "gliformer",
        "license": "unknown (upstream)",
        "source": {
            "kind": "hub",
            "repo": "talmago/gliformer-base-v1-onnx",
            "revision": "36331de7148ede8b07ec685bade7b518f53e2418",
            "origin": "huggingface:talmago/gliformer-base-v1-onnx",
        },
        "files": {
            "encoder": "onnx/encoder.onnx",
            "ner": "onnx/ner.onnx",
            "relations": "onnx/relations.onnx",
            "structuring": "onnx/structuring.onnx",
            "tokenizer": "tokenizer.json",
            "config": "gliner_config.json",
        },
        "allow": [
            "onnx/encoder.onnx",
            "onnx/ner.onnx",
            "onnx/relations.onnx",
            "onnx/structuring.onnx",
            "tokenizer.json",
            "tokenizer_config.json",
            "gliner_config.json",
        ],
    },
    {
        "id": "gliner-relex-base",
        "variant": "fp16",
        "adapter": "gliner_relex",
        "license": "apache-2.0",
        "source": {
            "kind": "hub",
            "repo": "g-gonzalez-brena/gliner-relex-base-onnx",
            "revision": "a04d4e79824340dc6ea98d8a637bf7d82497238b",
            "origin": "huggingface:g-gonzalez-brena/gliner-relex-base-onnx",
        },
        "files": {
            "entity_model": "entity_model.fp16.onnx",
            "relation_model": "relation_model.fp16.onnx",
            "tokenizer": "tokenizer.json",
            "config": "gliner_config.json",
            "special_tokens": "special_tokens.json",
        },
        "allow": [
            "entity_model.fp16.onnx",
            "relation_model.fp16.onnx",
            "tokenizer.json",
            "tokenizer_config.json",
            "gliner_config.json",
            "special_tokens.json",
        ],
    },
)


CAPABILITIES.update(
    {
        ("gliner-relex-large", "fp32"): {
            "tasks": ["entities", "relations"],
            "architectures": ["joint"],
            "decoders": {"entities": ["span"], "relations": ["rel_idx"]},
            "relation_input": "joint",
            "record_modes": [],
            "modalities": ["text"],
            "languages": ["en"],
            "max_context": 2048,
        },
        ("gliner-biomed-small", "fp32"): {
            "tasks": ["entities"],
            "architectures": ["span"],
            "decoders": {"entities": ["span_grid"]},
            "relation_input": "text",
            "record_modes": [],
            "modalities": ["text"],
            "languages": ["en"],
            "max_context": 2048,
        },
        ("gliner-pii-multi", "fp16"): {
            "tasks": ["entities"],
            "architectures": ["span"],
            "decoders": {"entities": ["span_grid"]},
            "relation_input": "text",
            "record_modes": [],
            "modalities": ["text"],
            "languages": ["multi"],
            "max_context": 384,
        },
        ("gliner2-base", "fp32"): {
            "tasks": ["entities"],
            "architectures": ["span"],
            "decoders": {"entities": ["span_grid"]},
            "relation_input": "text",
            "record_modes": [],
            "modalities": ["text"],
            "languages": ["en", "multi"],
            "max_context": 512,
        },
        ("gliner-x-large", "fp32"): {
            "tasks": ["entities"],
            "architectures": ["span"],
            "decoders": {"entities": ["span_grid"]},
            "relation_input": "text",
            "record_modes": [],
            "modalities": ["text"],
            "languages": ["multi"],
            "max_context": 1024,
        },
    }
)

CAPABILITIES.update(
    {
        ("gliner2.1-multi", "q4f16"): {
            "tasks": ["entities"],
            "architectures": ["span"],
            "decoders": {"entities": ["span_grid"]},
            "relation_input": "text",
            "record_modes": [],
            "modalities": ["text"],
            "languages": ["multi"],
            "max_context": 384,
        },
        ("nuner-zero", "q4f16"): {
            "tasks": ["entities"],
            "architectures": ["token"],
            "decoders": {"entities": ["token"]},
            "relation_input": "text",
            "record_modes": [],
            "modalities": ["text"],
            "languages": ["en"],
            "max_context": 384,
        },
        ("nuner-zero-span", "q4f16"): {
            "tasks": ["entities"],
            "architectures": ["marker"],
            "decoders": {"entities": ["span"]},
            "relation_input": "text",
            "record_modes": [],
            "modalities": ["text"],
            "languages": ["en"],
            "max_context": 384,
        },
        ("gliner-pii-multi", "q4f16"): {
            "tasks": ["entities"],
            "architectures": ["span"],
            "decoders": {"entities": ["span_grid"]},
            "relation_input": "text",
            "record_modes": [],
            "modalities": ["text"],
            "languages": ["multi"],
            "max_context": 384,
        },
        ("gliner-pii-multi", "q8emb4"): {
            "tasks": ["entities"],
            "architectures": ["span"],
            "decoders": {"entities": ["span_grid"]},
            "relation_input": "text",
            "record_modes": [],
            "modalities": ["text"],
            "languages": ["multi"],
            "max_context": 384,
        },
    }
)

EXCLUDED_MODELS = {"gliformer-base", "gliner-relex-base"}

MODELS = MODELS + (
    {
        "id": "gliner-relex-large",
        "variant": "fp32",
        "adapter": "gliner_relex",
        "license": "apache-2.0",
        "source": {
            "kind": "hub",
            "repo": "Yoctottainc/gliner-relex-large-v1.0-onnx",
            "revision": "599738c9c6f725bc8ef8a529bcbd9e3018b876f6",
            "origin": "huggingface:Yoctottainc/gliner-relex-large-v1.0-onnx",
        },
        "files": {
            "model": "onnx/model.onnx",
            "tokenizer": "tokenizer.json",
            "gliner_config": "gliner_config.json",
        },
        "allow": ["onnx/model.onnx", "tokenizer.json"],
        "extra_hub_files": [
            {
                "repo": "knowledgator/gliner-relex-large-v1.0",
                "file": "gliner_config.json",
                "dest": "gliner_config.json",
            }
        ],
    },
    {
        "id": "gliner-biomed-small",
        "variant": "fp32",
        "adapter": "gliner_biomed",
        "license": "apache-2.0",
        "source": {
            "kind": "hub",
            "repo": "rahulrajsonu/medisync-gliner-biomed-small-onnx",
            "revision": "c86760871aee072c4712f914752207d90dd528fa",
            "origin": "huggingface:rahulrajsonu/medisync-gliner-biomed-small-onnx",
        },
        "files": {
            "model": "model.onnx",
            "tokenizer": "tokenizer.json",
            "gliner_config": "gliner_config.json",
        },
        "allow": ["model.onnx", "tokenizer.json", "gliner_config.json"],
    },
    {
        "id": "gliner-pii-multi",
        "variant": "fp16",
        "adapter": "gliner_pii",
        "license": "see upstream",
        "source": {
            "kind": "hub",
            "repo": "onnx-community/gliner_multi_pii-v1",
            "revision": "2e0397a7e8a250d76c37122232b3cbde42c8d629",
            "origin": "huggingface:onnx-community/gliner_multi_pii-v1",
        },
        "files": {
            "model": "onnx/model_fp16.onnx",
            "tokenizer": "tokenizer.json",
            "config": "config.json",
            "gliner_config": "gliner_config.json",
        },
        "allow": ["onnx/model_fp16.onnx", "tokenizer.json", "config.json", "gliner_config.json"],
    },
    {
        "id": "gliner2-base",
        "variant": "fp32",
        "adapter": "gliner2_span",
        "license": "apache-2.0",
        "source": {
            "kind": "hub",
            "repo": "lion-ai/gliner2-base-v1-onnx",
            "revision": "5551729ccc76b30395bc9600f2348ec52a87cead",
            "origin": "huggingface:lion-ai/gliner2-base-v1-onnx",
        },
        "files": {"model": "model.onnx", "tokenizer": "tokenizer.json"},
        "allow": ["model.onnx", "tokenizer.json"],
    },
    {
        "id": "gliner-x-large",
        "variant": "fp32",
        "adapter": "gliner_span",
        "license": "see upstream",
        "source": {
            "kind": "hub",
            "repo": "piotrekwitek/gliner-x-large-v0.5-onnx",
            "revision": "157a48b5cd30b8dc15ce62b733921008d8c529e7",
            "origin": "huggingface:piotrekwitek/gliner-x-large-v0.5-onnx",
        },
        "files": {
            "model": "model_v05.onnx",
            "tokenizer": "tokenizer.json",
            "gliner_config": "gliner_config.json",
        },
        "extra_files": ["model_v05.onnx.data"],
        "allow": ["model_v05.onnx", "model_v05.onnx.data"],
        "extra_hub_files": [
            {
                "repo": "knowledgator/gliner-x-large-v0.5",
                "file": "tokenizer.json",
                "dest": "tokenizer.json",
            },
            {
                "repo": "knowledgator/gliner-x-large-v0.5",
                "file": "gliner_config.json",
                "dest": "gliner_config.json",
            },
        ],
    },
    {
        "id": "gliner2.1-multi",
        "variant": "q4f16",
        "adapter": "gliner_span",
        "license": "apache-2.0",
        "source": {
            "kind": "hub",
            "repo": "onnx-community/gliner_multi-v2.1",
            "revision": "6ddaeb9413b0e71ad8457da1aab378a165b24058",
            "origin": "huggingface:onnx-community/gliner_multi-v2.1",
        },
        "files": {
            "model": "onnx/model_q4f16.onnx",
            "tokenizer": "tokenizer.json",
            "config": "config.json",
            "gliner_config": "gliner_config.json",
        },
        "allow": [
            "onnx/model_q4f16.onnx",
            "tokenizer.json",
            "tokenizer_config.json",
            "config.json",
            "gliner_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "spm.model",
        ],
    },
    {
        "id": "nuner-zero",
        "variant": "q4f16",
        "adapter": "nuner_zero",
        "license": "mit",
        "source": {
            "kind": "hub",
            "repo": "onnx-community/NuNER_Zero",
            "revision": "fe2a966130fe3ca7d4c2d1a6366745776f53c021",
            "origin": "huggingface:onnx-community/NuNER_Zero",
        },
        "files": {
            "model": "onnx/model_q4f16.onnx",
            "tokenizer": "tokenizer.json",
            "config": "config.json",
            "gliner_config": "gliner_config.json",
        },
        "allow": [
            "onnx/model_q4f16.onnx",
            "tokenizer.json",
            "tokenizer_config.json",
            "config.json",
            "gliner_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "spm.model",
        ],
    },
    {
        "id": "nuner-zero-span",
        "variant": "q4f16",
        "adapter": "nuner_zero",
        "license": "mit",
        "source": {
            "kind": "hub",
            "repo": "onnx-community/NuNER_Zero-span",
            "revision": "d1d6eec6228f60f75b3ffdea099b6841c0b16b56",
            "origin": "huggingface:onnx-community/NuNER_Zero-span",
        },
        "files": {
            "model": "onnx/model_q4f16.onnx",
            "tokenizer": "tokenizer.json",
            "config": "config.json",
            "gliner_config": "gliner_config.json",
        },
        "allow": [
            "onnx/model_q4f16.onnx",
            "tokenizer.json",
            "tokenizer_config.json",
            "config.json",
            "gliner_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "spm.model",
        ],
    },
    {
        "id": "gliner-pii-multi",
        "variant": "q4f16",
        "adapter": "gliner_pii",
        "license": "see upstream",
        "source": {
            "kind": "hub",
            "repo": "onnx-community/gliner_multi_pii-v1",
            "revision": "2e0397a7e8a250d76c37122232b3cbde42c8d629",
            "origin": "huggingface:onnx-community/gliner_multi_pii-v1",
        },
        "files": {
            "model": "onnx/model_q4f16.onnx",
            "tokenizer": "tokenizer.json",
            "config": "config.json",
            "gliner_config": "gliner_config.json",
        },
        "allow": ["onnx/model_q4f16.onnx", "tokenizer.json", "config.json", "gliner_config.json"],
    },
    {
        "id": "gliner-pii-multi",
        "variant": "q8emb4",
        "adapter": "gliner_pii",
        "license": "apache-2.0",
        "source": {
            "kind": "hub",
            "repo": "greg-gajda/gliner_multi_pii-v1-onnx-q8-emb4",
            "revision": "6f0fb72527ee7b344a9a0071dd10a90f93d45e2e",
            "origin": "huggingface:greg-gajda/gliner_multi_pii-v1-onnx-q8-emb4",
        },
        "files": {
            "model": "model_q8_emb4.onnx",
            "tokenizer": "tokenizer.json",
            "gliner_config": "gliner_config.json",
        },
        "allow": ["model_q8_emb4.onnx", "tokenizer.json", "gliner_config.json"],
    },
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_hub(spec: dict[str, Any], target: Path) -> None:
    from huggingface_hub import snapshot_download

    source = spec["source"]
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=source["repo"],
        revision=source["revision"],
        local_dir=str(target),
        allow_patterns=spec["allow"],
    )
    for extra in spec.get("extra_hub_files", ()):
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            extra["repo"],
            extra["file"],
            revision=extra.get("revision"),
        )
        destination = target / extra["dest"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(downloaded, destination)
    cache_dir = target / ".cache"
    if cache_dir.is_dir():
        shutil.rmtree(cache_dir)


def _copy_local(spec: dict[str, Any], target: Path) -> None:
    source = Path(spec["source"]["path"])
    if not source.is_dir():
        raise FileNotFoundError(f"local model source not found: {source}")
    target.mkdir(parents=True, exist_ok=True)
    for relative in spec["files"].values():
        origin = source / relative
        if not origin.is_file():
            raise FileNotFoundError(f"missing local model file: {origin}")
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and destination.stat().st_size == origin.stat().st_size:
            continue
        shutil.copy2(origin, destination)


def prepare(spec: dict[str, Any], dest_root: Path) -> dict[str, Any]:
    identifier = spec["id"]
    variant = spec["variant"]
    target = dest_root / f"{identifier}@{variant}"
    print(f"==> {identifier}@{variant}")
    if spec["source"]["kind"] == "hub":
        _download_hub(spec, target)
    else:
        _copy_local(spec, target)

    files = dict(spec["files"])
    hashes = {role: sha256(target / relative) for role, relative in files.items()}
    extra_files = list(spec.get("extra_files", ()))
    extra_hashes = {relative: sha256(target / relative) for relative in extra_files}
    meta = {
        "identifier": identifier,
        "variant": variant,
        "repo": spec["source"].get("repo", ""),
        "revision": spec["source"].get("revision", "local"),
        "files": files,
        "extra_files": extra_files,
        "sha256": hashes,
        "extra_sha256": extra_hashes,
        "adapter": spec["adapter"],
        "contract": spec["adapter"],
        "capabilities": CAPABILITIES[(identifier, variant)],
        "license": spec["license"],
        "source": "download" if spec["source"]["kind"] == "hub" else "local",
        "origin": spec["source"]["origin"],
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (target / "model.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--mininvox", type=Path, default=DEFAULT_MININVOX)
    parser.add_argument("--only", help="Only this model id (e.g. gliner2.5-multi).")
    args = parser.parse_args()

    selected = [
        spec
        for spec in MODELS
        if spec["id"] not in EXCLUDED_MODELS
        and (args.only is None or spec["id"] == args.only)
    ]
    if not selected:
        parser.error(f"no model matched {args.only!r}")
    manifest: list[dict[str, Any]] = []
    for spec in selected:
        if spec["source"]["kind"] == "local":
            spec = {**spec, "source": {**spec["source"], "path": str(args.mininvox)}}
        manifest.append(prepare(spec, args.dest))
    MANIFEST.write_text(
        json.dumps({"models": manifest}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nwrote {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

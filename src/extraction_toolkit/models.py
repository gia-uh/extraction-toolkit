"""The toolkit's own model cache.

A downloaded model is stored per variant::

    <home>/models/
        gliner2.5-multi@fp16/
            model.json
            encoder.onnx
            boundary.onnx
            tokenizer.json

``config.json`` is created on first use. There are no environment variables.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import shutil
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field as dc_field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import catalog
from .config import Config, load_config, save_config
from .errors import ModelNotFoundError, VerificationError

logger = logging.getLogger(__name__)

_ENTRY_META = "model.json"
_DOWNLOAD_LOCK = threading.RLock()


@dataclass(frozen=True)
class ModelEntry:
    """A model variant stored in the toolkit cache."""

    identifier: str
    variant: str
    path: Path
    repo: str
    files: Mapping[str, str]
    source: str
    origin: str
    created_at: str
    size_bytes: int
    adapter: str | None = None
    sha256: Mapping[str, str] = dc_field(default_factory=dict)
    extra_files: tuple[str, ...] = ()
    extra_sha256: Mapping[str, str] = dc_field(default_factory=dict)
    revision: str | None = None
    contract: str | None = None
    capabilities: catalog.Capabilities | None = None


@dataclass(frozen=True)
class ResolvedExport:
    """What the runtime needs: path, file map, contract and capabilities."""

    identifier: str
    path: Path | None
    catalog: catalog.CatalogModel | None
    variant: catalog.Variant | None
    files: Mapping[str, str]
    origin: str  # "cache" | "catalog" | "path"
    adapter: str | None = None
    contract: str | None = None
    capabilities: catalog.Capabilities | None = None


#: Backward-compatible alias.
ResolvedModel = ResolvedExport


def _dir_size(path: Path) -> int:
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def _dirname(identifier: str, variant: str) -> str:
    return f"{identifier}@{variant}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _gunzip_tree(root: Path) -> None:
    for archive in sorted(root.rglob("*.gz")):
        target = archive.with_name(archive.name[:-3])
        target.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(archive, "rb") as source, target.open("wb") as destination:
            shutil.copyfileobj(source, destination)
        archive.unlink()


def _strip_gz(path: str) -> str:
    return path.removesuffix(".gz")


def _snapshot_download(
    repo_id: str,
    local_dir: Path,
    revision: str | None = None,
    allow_patterns: list[str] | None = None,
) -> str:
    """Download only the declared files into ``local_dir`` (isolated for tests)."""
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        revision=revision,
        allow_patterns=allow_patterns,
    )


class ModelStore:
    """The toolkit's model cache: list, download, import, use, delete, resolve."""

    def __init__(self, home: str | Path | None = None) -> None:
        self.config: Config = load_config(home)

    @property
    def models_dir(self) -> Path:
        return self.config.cache_dir

    def entries(self) -> list[ModelEntry]:
        """Every downloaded model variant in the toolkit cache."""
        if not self.models_dir.is_dir():
            return []
        found: list[ModelEntry] = []
        for directory in sorted(self.models_dir.iterdir()):
            if directory.name.startswith("."):
                continue
            meta_path = directory / _ENTRY_META
            if not directory.is_dir() or not meta_path.is_file():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            found.append(
                ModelEntry(
                    identifier=meta["identifier"],
                    variant=meta.get("variant", "default"),
                    path=directory,
                    repo=meta.get("repo", ""),
                    files=dict(meta.get("files") or {}),
                    source=meta.get("source", "download"),
                    origin=meta.get("origin", "?"),
                    created_at=meta.get("created_at", "?"),
                    size_bytes=_dir_size(directory),
                    adapter=meta.get("adapter"),
                    sha256=dict(meta.get("sha256") or {}),
                    extra_files=tuple(meta.get("extra_files") or ()),
                    extra_sha256=dict(meta.get("extra_sha256") or {}),
                    revision=meta.get("revision"),
                    contract=meta.get("contract") or meta.get("adapter"),
                    capabilities=(
                        catalog.Capabilities.from_dict(meta["capabilities"])
                        if isinstance(meta.get("capabilities"), Mapping)
                        else None
                    ),
                )
            )
        return found

    def _split_alias(
        self,
        identifier: str,
        variant: str | None,
    ) -> tuple[str, str | None]:
        """Resolve ``id@variant`` without requiring the variant to be cached."""
        base, alias_variant = catalog.parse_alias(identifier)
        if alias_variant is not None:
            if variant is not None and variant != alias_variant:
                raise ModelNotFoundError(
                    f"model alias selects variant {alias_variant!r}, not {variant!r}"
                )
            return base, variant if variant is not None else alias_variant
        if variant is None and "@" in identifier:
            cached_base, cached_variant = identifier.rsplit("@", 1)
            if any(
                entry.identifier == cached_base and entry.variant == cached_variant
                for entry in self.entries()
            ):
                return cached_base, cached_variant
        return identifier, variant

    def get(self, identifier: str, variant: str | None = None) -> ModelEntry | None:
        """The cache entry for ``identifier``, optionally a specific variant."""
        identifier, variant = self._split_alias(identifier, variant)
        candidates = [entry for entry in self.entries() if entry.identifier == identifier]
        if variant is not None:
            candidates = [entry for entry in candidates if entry.variant == variant]
        if not candidates:
            return None
        model = catalog.get(identifier)
        if model is not None and model.default_variant is not None:
            for entry in candidates:
                if entry.variant == model.default_variant.name:
                    return entry
        return candidates[0]

    def delete(self, identifier: str, variant: str | None = None) -> None:
        """Delete a cached variant; refuses the variant in use."""
        entry = self.get(identifier, variant)
        if entry is None:
            raise ModelNotFoundError(f"{identifier!r} is not in the toolkit cache")
        if self.config.current == identifier and (
            self.config.current_variant is None or entry.variant == self.config.current_variant
        ):
            raise ModelNotFoundError(
                f"{identifier!r} is the model in use; run `xtk models use <other>` first"
            )
        shutil.rmtree(entry.path)
        logger.info("deleted %s (%d bytes)", entry.path, entry.size_bytes)

    def verify(self, identifier: str, variant: str | None = None) -> dict[str, Any]:
        """Check a cached variant against its pinned catalog hashes."""
        entry = self.get(identifier, variant)
        if entry is None:
            raise ModelNotFoundError(f"{identifier!r} is not in the toolkit cache")
        model = catalog.get(identifier)
        chosen: catalog.Variant | None = None
        if model is not None:
            try:
                chosen = catalog.select_variant(model, entry.variant)
            except ModelNotFoundError:
                chosen = None

        expected = dict(chosen.sha256) if chosen is not None and chosen.sha256 else dict(entry.sha256)
        expected_extra = (
            dict(chosen.extra_sha256)
            if chosen is not None and chosen.extra_sha256
            else dict(entry.extra_sha256)
        )
        declared = list(entry.files.values()) + list(entry.extra_files)
        missing = [relative for relative in declared if not (entry.path / relative).is_file()]
        missing.extend(f"missing role {role}" for role in expected if role not in entry.files)

        hashes: dict[str, dict[str, Any]] = {}
        for role, relative in entry.files.items():
            target = entry.path / relative
            actual = _sha256(target) if target.is_file() else None
            wanted = expected.get(role)
            hashes[role] = {
                "expected": wanted,
                "actual": actual,
                "ok": bool(wanted) and actual == wanted,
            }
        extra_hashes: dict[str, dict[str, Any]] = {}
        for relative in entry.extra_files:
            target = entry.path / relative
            actual = _sha256(target) if target.is_file() else None
            wanted = expected_extra.get(relative)
            extra_hashes[relative] = {
                "expected": wanted,
                "actual": actual,
                "ok": bool(wanted) and actual == wanted,
            }

        report: dict[str, Any] = {
            "identifier": entry.identifier,
            "variant": entry.variant,
            "revision": chosen.revision if chosen is not None else None,
            "pinned": bool(chosen is not None and chosen.revision and chosen.sha256),
            "files": dict(entry.files),
            "extra_files": list(entry.extra_files),
            "missing": missing,
            "hashes": hashes,
            "extra_hashes": extra_hashes,
            "sessions": {},
            "ok": (
                not missing
                and not (expected and not hashes)
                and all(item["ok"] for item in hashes.values())
                and all(item["ok"] for item in extra_hashes.values())
            ),
        }
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            report["note"] = "onnxruntime not installed; sessions not checked"
            return report

        from .engine import open_session

        for role, relative in entry.files.items():
            if not relative.endswith(".onnx"):
                continue
            try:
                open_session(entry.path / relative, threads=1)
                report["sessions"][role] = "ok"
            except Exception as error:  # noqa: BLE001 - report the real runtime error
                report["sessions"][role] = f"error: {error}"
                report["ok"] = False
        return report

    def download(
        self,
        identifier: str,
        variant: str | None = None,
        revision: str | None = None,
        *,
        force: bool = False,
    ) -> ModelEntry:
        """Download one variant of a catalog model (the only network command)."""
        identifier, variant = self._split_alias(identifier, variant)
        model = catalog.get(identifier)
        if model is None:
            raise ModelNotFoundError(
                f"{identifier!r} is not a catalog model; the toolkit only downloads curated "
                "models (custom ONNX files: import them or point at a local directory)"
            )
        chosen = catalog.select_variant(model, variant)
        if chosen.repo.startswith("local:"):
            raise ModelNotFoundError(
                f"{identifier}@{chosen.name} is a local variant ({chosen.repo}); "
                "it is already in the cache or must be copied with `xtk models import`"
            )
        final_dir = self.models_dir / _dirname(identifier, chosen.name)

        with _DOWNLOAD_LOCK:
            if final_dir.exists() and not force:
                raise ModelNotFoundError(
                    f"{identifier}@{chosen.name} is already in the cache ({final_dir}); "
                    "delete it first or pass force=True to re-download"
                )
            partial = final_dir.with_name(
                f".{final_dir.name}.partial-{os.getpid()}-{uuid.uuid4().hex[:8]}"
            )
            shutil.rmtree(partial, ignore_errors=True)

            allow_patterns = (
                list(chosen.files.values())
                + list(chosen.extra_files)
                + [path for graph in chosen.graphs for path in graph.external_data]
            )
            logger.info(
                "downloading %s@%s (%s, %.1f MB) from %s",
                identifier,
                chosen.name,
                chosen.quant,
                chosen.size_mb,
                chosen.repo,
            )
            try:
                _snapshot_download(
                    chosen.repo,
                    partial,
                    revision=revision or chosen.revision,
                    allow_patterns=allow_patterns,
                )
                _gunzip_tree(partial)

                files = {role: _strip_gz(relative) for role, relative in chosen.files.items()}
                external = [
                    _strip_gz(path) for graph in chosen.graphs for path in graph.external_data
                ]
                extra_files = list(dict.fromkeys([*(_strip_gz(item) for item in chosen.extra_files), *external]))
                sha256: dict[str, str] = {}
                extra_sha256: dict[str, str] = {}
                mismatches: list[str] = []
                for role, relative in files.items():
                    target = partial / relative
                    if not target.is_file():
                        mismatches.append(f"{relative} (missing)")
                        continue
                    actual = _sha256(target)
                    sha256[role] = actual
                    wanted = chosen.sha256.get(role)
                    if wanted and actual != wanted:
                        mismatches.append(f"{relative} (role {role})")
                for relative in extra_files:
                    target = partial / relative
                    if not target.is_file():
                        mismatches.append(f"{relative} (missing)")
                        continue
                    actual = _sha256(target)
                    extra_sha256[relative] = actual
                    wanted = chosen.extra_sha256.get(relative)
                    if wanted and actual != wanted:
                        mismatches.append(relative)
                if mismatches:
                    raise VerificationError(
                        f"download of {identifier}@{chosen.name} does not match the pinned "
                        f"SHA256 for: {', '.join(mismatches)}"
                    )
                meta = {
                    "identifier": identifier,
                    "variant": chosen.name,
                    "repo": chosen.repo,
                    "revision": revision or chosen.revision,
                    "files": files,
                    "extra_files": extra_files,
                    "sha256": sha256,
                    "extra_sha256": extra_sha256,
                    "adapter": model.contract_for(chosen),
                    "contract": model.contract_for(chosen),
                    "capabilities": model.capabilities_for(chosen).to_dict(),
                    "source": "download",
                    "origin": f"huggingface:{chosen.repo}@{revision or chosen.revision or 'main'}",
                    "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                }
                (partial / _ENTRY_META).write_text(
                    json.dumps(meta, indent=2) + "\n", encoding="utf-8"
                )
                if final_dir.exists():
                    shutil.rmtree(final_dir)
                partial.rename(final_dir)
            except Exception:
                shutil.rmtree(partial, ignore_errors=True)
                raise

            size = _dir_size(final_dir)
            logger.info(
                "downloaded %s@%s into %s (%.1f MB)",
                identifier,
                chosen.name,
                final_dir,
                size / 1e6,
            )
            return self.get(identifier, chosen.name)  # type: ignore[return-value]

    def import_model(
        self,
        path: str | Path,
        name: str | None = None,
        *,
        adapter: str | None = None,
        files: Mapping[str, str] | None = None,
        variant: str = "local",
    ) -> ModelEntry:
        """Copy a local model directory into the toolkit cache."""
        source = Path(path).expanduser().resolve()
        if not source.is_dir():
            raise ModelNotFoundError(f"local model path not found: {source}")
        identifier = name or source.name
        variant = variant.strip()
        if not variant:
            raise ModelNotFoundError("import variant must be a non-empty name")
        local_dir = self.models_dir / _dirname(identifier, variant)
        if local_dir.exists():
            raise ModelNotFoundError(
                f"{identifier}@{variant} is already in the toolkit cache"
            )
        role_map = dict(files or {})
        for role, relative in role_map.items():
            if not isinstance(role, str) or not role.strip():
                raise ModelNotFoundError("import files need non-empty role names")
            if not isinstance(relative, str) or not relative.strip():
                raise ModelNotFoundError(f"import file for {role!r} needs a non-empty path")
        partial = local_dir.with_name(f".{local_dir.name}.partial-{os.getpid()}")
        shutil.rmtree(partial, ignore_errors=True)
        try:
            shutil.copytree(source, partial)
            sha256 = {
                role: _sha256(partial / relative)
                for role, relative in role_map.items()
                if (partial / relative).is_file()
            }
            meta = {
                "identifier": identifier,
                "variant": variant,
                "repo": "",
                "files": role_map,
                "extra_files": [],
                "sha256": sha256,
                "extra_sha256": {},
                "revision": None,
                "adapter": adapter,
                "contract": adapter,
                "source": "import",
                "origin": str(source),
                "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            (partial / _ENTRY_META).write_text(
                json.dumps(meta, indent=2) + "\n", encoding="utf-8"
            )
            partial.rename(local_dir)
        except Exception:
            shutil.rmtree(partial, ignore_errors=True)
            raise
        return self.get(identifier, variant)  # type: ignore[return-value]

    def use(self, identifier: str, variant: str | None = None) -> None:
        """Set the model (and optional variant) in use, persistently."""
        identifier, variant = self._split_alias(identifier, variant)
        model = catalog.get(identifier)
        cached = self.get(identifier, variant)
        if model is None and cached is None and "/" not in identifier:
            raise ModelNotFoundError(
                f"{identifier!r} is neither in the toolkit cache nor the catalog; "
                "run `xtk models list` / `xtk models download <id>`"
            )
        if variant is not None and cached is None:
            if model is not None:
                catalog.select_variant(model, variant)
            else:
                raise ModelNotFoundError(
                    f"{identifier!r} is not cached with variant {variant!r}"
                )
        self.config.current = identifier
        self.config.current_variant = variant
        save_config(self.config)

    def current(self) -> str | None:
        return self.config.current

    def current_variant(self) -> str | None:
        return self.config.current_variant

    def resolve(self, identifier: str | None = None, variant: str | None = None) -> ResolvedModel:
        """Resolve an identifier into the directory and file map an adapter needs."""
        if identifier is None:
            identifier = self.config.current
            if variant is None:
                variant = self.config.current_variant
        elif variant is None and identifier == self.config.current:
            variant = self.config.current_variant
        if identifier is None:
            raise ModelNotFoundError(
                "no model given and none in use; pass a model id or run `xtk models use <id>`"
            )
        identifier, variant = self._split_alias(identifier, variant)

        candidate = Path(identifier).expanduser()
        if candidate.exists():
            model = catalog.get(identifier)
            return ResolvedExport(
                identifier=identifier,
                path=candidate.resolve(),
                catalog=model,
                variant=None,
                files={},
                origin="path",
                contract=model.contract if model is not None else None,
                capabilities=model.capabilities if model is not None else None,
            )

        entry = self.get(identifier, variant)
        if entry is not None:
            model = catalog.get(identifier)
            chosen = None
            if model is not None:
                try:
                    chosen = catalog.select_variant(model, entry.variant)
                except ModelNotFoundError:
                    chosen = None
            contract = (
                model.contract_for(chosen)
                if model is not None and chosen is not None
                else (entry.contract or entry.adapter)
            )
            capabilities = (
                model.capabilities_for(chosen)
                if model is not None and chosen is not None
                else entry.capabilities
            )
            return ResolvedExport(
                identifier=identifier,
                path=entry.path,
                catalog=model,
                variant=chosen,
                files=entry.files,
                origin="cache",
                adapter=entry.adapter or contract,
                contract=contract,
                capabilities=capabilities,
            )

        model = catalog.get(identifier)
        if model is not None:
            chosen = catalog.select_variant(model, variant) if model.variants else None
            return ResolvedExport(
                identifier=identifier,
                path=None,
                catalog=model,
                variant=chosen,
                files=dict(chosen.files) if chosen else {},
                origin="catalog",
                adapter=model.contract_for(chosen),
                contract=model.contract_for(chosen),
                capabilities=model.capabilities_for(chosen),
            )

        repo = identifier.removeprefix("hf:")
        if "/" in repo:
            return ResolvedExport(
                identifier=identifier,
                path=None,
                catalog=None,
                variant=None,
                files={},
                origin="catalog",
            )

        suggestions = ", ".join(model.id for model in catalog.CATALOG)
        raise ModelNotFoundError(
            f"unknown model {identifier!r}. Runnable today: {suggestions or '(none yet)'}. "
            "See `xtk models list` for the full catalog."
        )


__all__ = ["ModelEntry", "ModelStore", "ResolvedExport", "ResolvedModel"]

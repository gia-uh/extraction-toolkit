"""Curated model catalog.

Only models whose ONNX export has passed the verification gate live in
``CATALOG``. Capabilities are declared per export/variant, because two variants of
the same model can use different architectures or record decoders.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any, Literal

from .errors import VariantNotFoundError

Task = Literal["entities", "relations", "records", "attributes"]
RecordMode = Literal["fields", "head"]
VariantRole = Literal["default", "quality", "edge"]

_TASKS = {"entities", "relations", "records", "attributes"}
_RECORD_MODES = {"fields", "head"}
_VARIANT_ROLES = {"default", "quality", "edge"}
_RELATION_INPUTS = {"text", "mentions", "joint"}


@dataclass(frozen=True)
class Capabilities:
    """What one export can do.

    ``tasks`` is the single source of truth for task support. ``relations`` and
    ``records`` are derived properties for convenience.
    """

    tasks: frozenset[Task] = frozenset({"entities"})
    architectures: frozenset[str] = frozenset()
    decoders: Mapping[str, frozenset[str]] = dc_field(default_factory=dict)
    relation_input: Literal["text", "mentions", "joint"] = "text"
    record_modes: frozenset[RecordMode] = frozenset()
    modalities: frozenset[str] = frozenset({"text"})
    zero_shot: bool = True
    labels: frozenset[str] | None = None
    languages: tuple[str, ...] = ("en",)
    max_labels: int | None = None
    max_context: int | None = None
    descriptions: bool = True
    offsets: bool = True
    usage: bool = True
    batch: bool = False

    def __post_init__(self) -> None:
        tasks = frozenset(str(task) for task in self.tasks)
        if not tasks:
            raise ValueError("a model needs at least one task")
        unknown = tasks - _TASKS
        if unknown:
            raise ValueError(f"unknown tasks: {sorted(unknown)}")
        record_modes = frozenset(str(mode) for mode in self.record_modes)
        if "records" in tasks and not record_modes:
            raise ValueError("records requires at least one record mode")
        if "records" not in tasks and record_modes:
            raise ValueError("record_modes must be empty when records is not a task")
        if record_modes - _RECORD_MODES:
            raise ValueError(f"record_modes must be one of {sorted(_RECORD_MODES)}")
        if self.relation_input not in _RELATION_INPUTS:
            raise ValueError(f"relation_input must be one of {sorted(_RELATION_INPUTS)}")
        decoders = {
            str(task): frozenset(str(decoder) for decoder in values)
            for task, values in dict(self.decoders).items()
        }
        object.__setattr__(self, "tasks", tasks)
        object.__setattr__(self, "record_modes", record_modes)
        object.__setattr__(self, "architectures", frozenset(str(item) for item in self.architectures))
        object.__setattr__(self, "decoders", decoders)
        object.__setattr__(self, "modalities", frozenset(str(item) for item in self.modalities))
        object.__setattr__(
            self,
            "labels",
            frozenset(str(label) for label in self.labels) if self.labels is not None else None,
        )
        object.__setattr__(self, "languages", tuple(str(language) for language in self.languages))

    @property
    def relations(self) -> bool:
        return "relations" in self.tasks

    @property
    def records(self) -> bool:
        return "records" in self.tasks

    @property
    def record_mode(self) -> RecordMode | None:
        """Backward-compatible single decoder when exactly one is declared."""
        if len(self.record_modes) == 1:
            return next(iter(self.record_modes))
        return None

    def supports(self, task: str) -> bool:
        return str(task) in self.tasks

    def to_dict(self) -> dict[str, Any]:
        return {
            "tasks": sorted(self.tasks),
            "architectures": sorted(self.architectures),
            "decoders": {
                task: sorted(decoders) for task, decoders in self.decoders.items()
            },
            "relation_input": self.relation_input,
            "record_modes": sorted(self.record_modes),
            "modalities": sorted(self.modalities),
            "zero_shot": self.zero_shot,
            "labels": sorted(self.labels) if self.labels is not None else None,
            "languages": list(self.languages),
            "max_labels": self.max_labels,
            "max_context": self.max_context,
            "descriptions": self.descriptions,
            "offsets": self.offsets,
            "usage": self.usage,
            "batch": self.batch,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Capabilities:
        return cls(
            tasks=frozenset(data.get("tasks") or {"entities"}),
            architectures=frozenset(data.get("architectures") or ()),
            decoders={
                str(task): frozenset(decoders)
                for task, decoders in dict(data.get("decoders") or {}).items()
            },
            relation_input=str(data.get("relation_input") or "text"),  # type: ignore[arg-type]
            record_modes=frozenset(data.get("record_modes") or ()),
            modalities=frozenset(data.get("modalities") or {"text"}),
            zero_shot=bool(data.get("zero_shot", True)),
            labels=frozenset(data["labels"]) if data.get("labels") is not None else None,
            languages=tuple(data.get("languages") or ("en",)),
            max_labels=data.get("max_labels"),
            max_context=data.get("max_context"),
            descriptions=bool(data.get("descriptions", True)),
            offsets=bool(data.get("offsets", True)),
            usage=bool(data.get("usage", True)),
            batch=bool(data.get("batch", False)),
        )


ExportCapabilities = Capabilities


@dataclass(frozen=True)
class GraphSpec:
    """One file and the role it plays in a variant.

    Despite the historical name, roles include non-ONNX files such as
    ``tokenizer`` and ``config``.
    """

    role: str
    file: str
    sha256: str | None = None
    external_data: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.role.strip():
            raise ValueError("a graph needs a non-empty role")
        if not self.file.strip():
            raise ValueError(f"graph {self.role!r} needs a non-empty file")
        object.__setattr__(
            self,
            "external_data",
            tuple(str(path) for path in self.external_data),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "file": self.file,
            "sha256": self.sha256,
            "external_data": list(self.external_data),
        }


FileSpec = GraphSpec


@dataclass(frozen=True)
class Variant:
    """One downloadable build of a model."""

    name: str
    repo: str
    graphs: tuple[GraphSpec, ...]
    quant: str
    size_mb: float
    role: VariantRole = "default"
    revision: str | None = None
    extra_files: tuple[str, ...] = ()
    extra_sha256: Mapping[str, str] = dc_field(default_factory=dict)
    verified_at: str | None = None
    latency_ms_p50: float | None = None
    parity: Mapping[str, Any] | None = None
    contract: str = ""
    architecture: str = ""
    capabilities: Capabilities | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("a variant needs a non-empty name")
        if not self.repo.strip():
            raise ValueError(f"variant {self.name!r} needs a repo")
        if not self.graphs:
            raise ValueError(f"variant {self.name!r} needs at least one graph")
        roles: set[str] = set()
        for graph in self.graphs:
            if not isinstance(graph, GraphSpec):
                raise ValueError(f"variant {self.name!r} graphs must be GraphSpec instances")
            if graph.role in roles:
                raise ValueError(f"variant {self.name!r} repeats graph role {graph.role!r}")
            roles.add(graph.role)
        if self.role not in _VARIANT_ROLES:
            raise ValueError(f"variant role must be one of {sorted(_VARIANT_ROLES)}")
        if self.size_mb < 0:
            raise ValueError("size_mb must be non-negative")
        object.__setattr__(self, "extra_files", tuple(str(path) for path in self.extra_files))
        object.__setattr__(self, "extra_sha256", dict(self.extra_sha256))

    @property
    def files(self) -> dict[str, str]:
        return {graph.role: graph.file for graph in self.graphs}

    @property
    def sha256(self) -> dict[str, str]:
        return {
            graph.role: graph.sha256
            for graph in self.graphs
            if graph.sha256 is not None
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "repo": self.repo,
            "graphs": [graph.to_dict() for graph in self.graphs],
            "quant": self.quant,
            "size_mb": self.size_mb,
            "role": self.role,
            "revision": self.revision,
            "extra_files": list(self.extra_files),
            "extra_sha256": dict(self.extra_sha256),
            "verified_at": self.verified_at,
            "latency_ms_p50": self.latency_ms_p50,
            "parity": dict(self.parity) if self.parity else None,
            "contract": self.contract,
            "architecture": self.architecture,
            "capabilities": self.capabilities.to_dict() if self.capabilities else None,
        }


@dataclass(frozen=True)
class CatalogModel:
    """One runnable model and its verified variants."""

    id: str
    name: str
    contract: str
    license: str
    params: str
    architecture: str
    languages: str = "en"
    status: str = "available"
    variants: tuple[Variant, ...] = ()
    capabilities: Capabilities = dc_field(default_factory=Capabilities)
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("a catalog model needs a non-empty id")
        if not self.contract.strip():
            raise ValueError(f"model {self.id!r} needs a non-empty contract")
        object.__setattr__(self, "variants", tuple(self.variants))

    @property
    def default_variant(self) -> Variant | None:
        for variant in self.variants:
            if variant.role == "default":
                return variant
        return self.variants[0] if self.variants else None

    def contract_for(self, variant: Variant | None) -> str:
        return (variant.contract if variant is not None and variant.contract else self.contract)

    def capabilities_for(self, variant: Variant | None) -> Capabilities:
        if variant is not None and variant.capabilities is not None:
            return variant.capabilities
        return self.capabilities

    @property
    def info(self) -> ModelInfo:
        return ModelInfo(
            id=self.id,
            name=self.name,
            contract=self.contract,
            license=self.license,
            params=self.params,
            architecture=self.architecture,
            languages=self.languages,
            status=self.status,
            capabilities=self.capabilities,
            variants=self.variants,
            notes=self.notes,
        )


@dataclass(frozen=True)
class ModelInfo:
    """Public, serializable metadata for ``Extractor.model_info()``."""

    id: str
    name: str
    contract: str
    license: str
    params: str
    architecture: str
    languages: str
    status: str
    capabilities: Capabilities
    variants: tuple[Variant, ...] = ()
    notes: str = ""

    @property
    def default_variant(self) -> Variant | None:
        for variant in self.variants:
            if variant.role == "default":
                return variant
        return self.variants[0] if self.variants else None

    def to_dict(self) -> dict[str, Any]:
        default = self.default_variant
        return {
            "id": self.id,
            "name": self.name,
            "contract": self.contract,
            "license": self.license,
            "params": self.params,
            "architecture": self.architecture,
            "languages": self.languages,
            "status": self.status,
            "capabilities": self.capabilities.to_dict(),
            "default_variant": default.name if default else None,
            "variants": [variant.to_dict() for variant in self.variants],
            "notes": self.notes,
        }


#: Only verified, runnable models belong here.
CATALOG: tuple[CatalogModel, ...] = ()
CATALOG_BY_ID: dict[str, CatalogModel] = {model.id: model for model in CATALOG}

#: Adapters that ship with the toolkit today.
IMPLEMENTED_ADAPTERS = frozenset({"fake", "gliner25_boundary", "gliner_span", "nuner_zero"})


def get(model_id: str) -> CatalogModel | None:
    return CATALOG_BY_ID.get(model_id)


def parse_alias(model_id: str) -> tuple[str, str | None]:
    """Split ``catalog-id@variant`` for catalog models."""
    if "@" not in model_id:
        return model_id, None
    base, variant_name = model_id.rsplit("@", 1)
    model = get(base)
    if model is not None and any(variant.name == variant_name for variant in model.variants):
        return base, variant_name
    return model_id, None


def select_variant(model: CatalogModel, name: str | None = None) -> Variant:
    if name is None:
        variant = model.default_variant
        if variant is None:
            raise VariantNotFoundError(f"{model.id!r} has no downloadable ONNX variant")
        return variant
    for variant in model.variants:
        if variant.name == name:
            return variant
    available = ", ".join(
        f"{variant.name} (default)" if variant.role == "default" else variant.name
        for variant in model.variants
    ) or "(none)"
    raise VariantNotFoundError(f"{model.id!r} has no variant {name!r}; available: {available}")


__all__ = [
    "CATALOG",
    "CATALOG_BY_ID",
    "IMPLEMENTED_ADAPTERS",
    "Capabilities",
    "CatalogModel",
    "ExportCapabilities",
    "FileSpec",
    "GraphSpec",
    "ModelInfo",
    "RecordMode",
    "Task",
    "Variant",
    "VariantRole",
    "get",
    "parse_alias",
    "select_variant",
]

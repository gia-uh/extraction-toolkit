"""Curated model catalog.

Only models whose ONNX export has passed the verification gate live in
``CATALOG``. Models that are still being researched or exported belong in
``docs/ROADMAP.md``, not here: the runtime must never see a ``pending`` model it
cannot run.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any, Literal

from .errors import VariantNotFoundError

Task = Literal["entities", "relations", "records"]
RecordMode = Literal["fields", "head"]
VariantRole = Literal["default", "quality", "edge"]

_TASKS = {"entities", "relations", "records"}
_RECORD_MODES = {"fields", "head"}
_VARIANT_ROLES = {"default", "quality", "edge"}


@dataclass(frozen=True)
class Capabilities:
    """What a model can actually do, independent of any wire contract."""

    tasks: tuple[Task, ...] = ("entities",)
    zero_shot: bool = True
    labels: tuple[str, ...] | None = None
    offsets: bool = True
    relations: bool = False
    records: bool = False
    record_mode: RecordMode | None = None
    languages: tuple[str, ...] = ("en",)
    max_labels: int | None = None
    max_context: int | None = None
    descriptions: bool = True
    batch: bool = False
    usage: bool = True

    def __post_init__(self) -> None:
        if not self.tasks:
            raise ValueError("a model needs at least one task")
        unknown = set(self.tasks) - _TASKS
        if unknown:
            raise ValueError(f"unknown tasks: {sorted(unknown)}")
        if self.records and self.record_mode is None:
            raise ValueError("records=True requires an explicit record_mode")
        if not self.records and self.record_mode is not None:
            raise ValueError("record_mode must be None when records=False")
        if self.record_mode is not None and self.record_mode not in _RECORD_MODES:
            raise ValueError(f"record_mode must be one of {sorted(_RECORD_MODES)}")
        if self.relations and "relations" not in self.tasks:
            raise ValueError("relations=True requires 'relations' in tasks")
        if self.records and "records" not in self.tasks:
            raise ValueError("records=True requires 'records' in tasks")
        if self.labels is not None:
            object.__setattr__(self, "labels", tuple(str(label) for label in self.labels))

    def supports(self, task: str) -> bool:
        return str(task) in self.tasks

    def to_dict(self) -> dict[str, Any]:
        return {
            "tasks": list(self.tasks),
            "zero_shot": self.zero_shot,
            "labels": list(self.labels) if self.labels is not None else None,
            "offsets": self.offsets,
            "relations": self.relations,
            "records": self.records,
            "record_mode": self.record_mode,
            "languages": list(self.languages),
            "max_labels": self.max_labels,
            "max_context": self.max_context,
            "descriptions": self.descriptions,
            "batch": self.batch,
            "usage": self.usage,
        }


@dataclass(frozen=True)
class GraphSpec:
    """One ONNX graph and the role it plays in a variant."""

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


@dataclass(frozen=True)
class Variant:
    """One downloadable build of a model.

    ``graphs`` is the role -> graph map the engine uses; ``extra_files`` covers
    external ONNX data or tokenizer/config files that are not graphs.
    """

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
        """Role -> path map for the engine."""
        return {graph.role: graph.file for graph in self.graphs}

    @property
    def sha256(self) -> dict[str, str]:
        """Role -> hash map, excluding unverified graphs."""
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


#: Only verified, runnable models belong here. The first adapter lands in F1.
CATALOG: tuple[CatalogModel, ...] = ()
CATALOG_BY_ID: dict[str, CatalogModel] = {model.id: model for model in CATALOG}

#: Adapters that ship with the toolkit today.
IMPLEMENTED_ADAPTERS = frozenset({"fake"})


def get(model_id: str) -> CatalogModel | None:
    """Return the catalog entry for ``model_id``, or ``None``."""
    return CATALOG_BY_ID.get(model_id)


def parse_alias(model_id: str) -> tuple[str, str | None]:
    """Split ``catalog-id@variant`` without inventing a non-standard field."""
    if "@" not in model_id:
        return model_id, None
    base, variant_name = model_id.rsplit("@", 1)
    model = get(base)
    if model is not None and any(variant.name == variant_name for variant in model.variants):
        return base, variant_name
    return model_id, None


def select_variant(model: CatalogModel, name: str | None = None) -> Variant:
    """Pick a variant by name, or the model's default."""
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

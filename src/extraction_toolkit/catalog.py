"""Curated model catalog.

Only models whose ONNX export has passed the verification gate live in
``CATALOG``. Capabilities are declared per export/variant, because two variants of
the same model can use different architectures or record decoders.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field as dc_field
from dataclasses import replace as dc_replace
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
    license: str = ""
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
            "license": self.license,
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
        object.__setattr__(
            self,
            "variants",
            tuple(
                variant if variant.license else dc_replace(variant, license=self.license)
                for variant in self.variants
            ),
        )
        if self.variants:
            defaults = [variant for variant in self.variants if variant.role == "default"]
            if len(defaults) != 1:
                raise ValueError(
                    f"model {self.id!r} needs exactly one default variant; "
                    f"found {len(defaults)}"
                )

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
            "variants": [
                {**variant.to_dict(), "alias": f"{self.id}@{variant.name}"}
                for variant in self.variants
            ],
            "notes": self.notes,
        }


#: Only verified, runnable models belong here.
_GLINER25_CAPS = Capabilities(
    tasks=frozenset({"entities", "relations", "records"}),
    architectures=frozenset({"boundary"}),
    decoders={
        "entities": frozenset({"boundary"}),
        "relations": frozenset({"relation_scorer"}),
        "records": frozenset({"fields"}),
    },
    relation_input="joint",
    record_modes=frozenset({"fields"}),
    languages=("multi", "en"),
    max_context=512,
)
_GLINER21_CAPS = Capabilities(
    tasks=frozenset({"entities"}),
    architectures=frozenset({"span"}),
    decoders={"entities": frozenset({"span_grid"})},
    languages=("multi",),
    max_context=384,
)
_NUNER_CAPS = Capabilities(
    tasks=frozenset({"entities"}),
    architectures=frozenset({"token", "marker"}),
    decoders={"entities": frozenset({"token", "span"})},
    languages=("en",),
    max_context=384,
)


def _graph(role: str, file: str, sha256: str) -> GraphSpec:
    return GraphSpec(role=role, file=file, sha256=sha256)


CATALOG: tuple[CatalogModel, ...] = (
    CatalogModel(
        id="gliner2.5-multi",
        name="GLiNER 2.5 multi",
        contract="gliner25_boundary",
        license="Apache-2.0 (local export)",
        params="287M",
        architecture="mDeBERTa-v3-base + boundary",
        languages="multi",
        variants=(
            Variant(
                name="fp32",
                repo="local:mininvox",
                graphs=(
                    _graph("encoder", "encoder.onnx", "ab5f77ea6df6de0c8e5be3038d3bd55bb2dfe28b37dfbd2b1248cf17c6073579"),
                    _graph("boundary", "boundary.onnx", "131f64aa024ea46a991de880562ffc94c02f8fa7886b8afe03c55d927c9e33e2"),
                    _graph("relation_scorer", "relation_scorer.onnx", "ef3ff271398f2b8698341446183c736cfdaae7f987b178fb431a5b70ceda2902"),
                    _graph("tokenizer", "tokenizer.json", "c62446df87ae18ec98b133f8f84fc449a07cc89bbf8ef192a4cb5f9c53777a7a"),
                    _graph("config", "gliner2_config.json", "96089e65559fbd5d4484063cd165c50522ba65954d9710e3f44459233cb083db"),
                ),
                quant="fp32",
                size_mb=1155.7,
                role="default",
                revision="local",
                extra_files=(),
                capabilities=_GLINER25_CAPS,
                contract="gliner25_boundary",
                architecture="boundary",
                verified_at="2026-12-11",
            ),
            Variant(
                name="int8",
                repo="local:mininvox",
                graphs=(
                    _graph("encoder", "encoder_int8.onnx", "ffa7cf5e850092fa06430bf8ea8ddf0f1ed21217ac124b4fab5461f20eb27c40"),
                    _graph("boundary", "boundary.onnx", "131f64aa024ea46a991de880562ffc94c02f8fa7886b8afe03c55d927c9e33e2"),
                    _graph("relation_scorer", "relation_scorer_int8.onnx", "51df3675bdbf1b87baa21a5e7976bf7a3d4a9ae680f491f6e9648735112500ad"),
                    _graph("tokenizer", "tokenizer.json", "c62446df87ae18ec98b133f8f84fc449a07cc89bbf8ef192a4cb5f9c53777a7a"),
                    _graph("config", "gliner2_config.json", "96089e65559fbd5d4484063cd165c50522ba65954d9710e3f44459233cb083db"),
                ),
                quant="int8",
                size_mb=364.0,
                role="edge",
                revision="local",
                capabilities=_GLINER25_CAPS,
                contract="gliner25_boundary",
                architecture="boundary",
                verified_at="2026-12-11",
            ),
        ),
        capabilities=_GLINER25_CAPS,
        notes="Local mininvox export; adapter and real smoke test verified. It is not downloadable from the catalog; prepare it locally. Upstream weights are Apache-2.0.",
    ),
    CatalogModel(
        id="gliner2.1-multi",
        name="GLiNER 2.1 multi",
        contract="gliner_span",
        license="apache-2.0",
        params="~300M",
        architecture="mDeBERTa-v3-base + span grid",
        languages="multi",
        variants=(
            Variant(
                name="fp16",
                repo="onnx-community/gliner_multi-v2.1",
                graphs=(
                    _graph("model", "onnx/model_fp16.onnx", "9cec3c771bfa7e886e029cd013326b13ad7d18f58fac33824f43c106fbdfe920"),
                    _graph("tokenizer", "tokenizer.json", "914bd3c8fb7b525af9e23b60d0ec7b1248ddb2b99014efd9c02ebeb022f8cab7"),
                    _graph("config", "config.json", "8aece71b73ca0fbd6dd121ad755deb736e7757d053ced523c2e4959ff446d3f5"),
                    _graph("gliner_config", "gliner_config.json", "1ef59c57fe6816a155697a5670ca8d0faf0babe13f199a2c2b5b65113399ed72"),
                ),
                quant="fp16",
                size_mb=600.4,
                role="quality",
                revision="6ddaeb9413b0e71ad8457da1aab378a165b24058",
                capabilities=_GLINER21_CAPS,
                contract="gliner_span",
                architecture="span",
                verified_at="2026-12-11",
            ),
            Variant(
                name="q4f16",
                repo="onnx-community/gliner_multi-v2.1",
                graphs=(
                    _graph("model", "onnx/model_q4f16.onnx", "11d5f4f5a720931d91429867fc1df22fc507f1878a321ada77a47afa424ff3dc"),
                    _graph("tokenizer", "tokenizer.json", "914bd3c8fb7b525af9e23b60d0ec7b1248ddb2b99014efd9c02ebeb022f8cab7"),
                    _graph("config", "config.json", "8aece71b73ca0fbd6dd121ad755deb736e7757d053ced523c2e4959ff446d3f5"),
                    _graph("gliner_config", "gliner_config.json", "1ef59c57fe6816a155697a5670ca8d0faf0babe13f199a2c2b5b65113399ed72"),
                ),
                quant="q4f16",
                size_mb=471.8,
                role="default",
                revision="6ddaeb9413b0e71ad8457da1aab378a165b24058",
                capabilities=_GLINER21_CAPS,
                contract="gliner_span",
                architecture="span",
                verified_at="2026-12-11",
                parity={
                    "reference": "fp16",
                    "suite": "bench:quantization",
                    "cases": 3,
                    "threshold": 0.5,
                    "precision": 0.9,
                    "recall": 0.8181818181818182,
                    "f1": 0.8571428571428572,
                    "reference_f1": 0.8421052631578948,
                    "result": "bench/results/2026-12-14-quant-gliner2.1-multi.json",
                },
            ),
        ),
        capabilities=_GLINER21_CAPS,
        notes="Fused GLiNER span graph; the q4f16 default build keeps fp16 quality at 79% of the size.",
    ),
    CatalogModel(
        id="nuner-zero",
        name="NuNER Zero",
        contract="nuner_zero",
        license="mit",
        params="~300M",
        architecture="DeBERTa-v3-large + token/marker head",
        languages="en",
        variants=(
            Variant(
                name="fp16",
                repo="onnx-community/NuNER_Zero",
                graphs=(
                    _graph("model", "onnx/model_fp16.onnx", "b7d8fe77ddc8d1ce5a4093b8b6e1a05f6d0cb47712a96d0cbcc627954d863033"),
                    _graph("tokenizer", "tokenizer.json", "677203884d026e721115cf0daccf70ec4239545a13d6619e3e66d7151e0c9ce3"),
                    _graph("config", "config.json", "8aece71b73ca0fbd6dd121ad755deb736e7757d053ced523c2e4959ff446d3f5"),
                    _graph("gliner_config", "gliner_config.json", "aebbf937fd8dcc2502141db616cc5862e61020c2b41520faeb7da5e1b81d32b4"),
                ),
                quant="fp16",
                size_mb=912.4,
                role="quality",
                revision="fe2a966130fe3ca7d4c2d1a6366745776f53c021",
                capabilities=_NUNER_CAPS,
                contract="nuner_zero",
                architecture="token",
                verified_at="2026-12-11",
            ),
            Variant(
                name="q4f16",
                repo="onnx-community/NuNER_Zero",
                graphs=(
                    _graph("model", "onnx/model_q4f16.onnx", "c8e5f2cfd079c67609b4b06e7619b4abe38a27c214e04850ff14de7c0a3a691d"),
                    _graph("tokenizer", "tokenizer.json", "677203884d026e721115cf0daccf70ec4239545a13d6619e3e66d7151e0c9ce3"),
                    _graph("config", "config.json", "8aece71b73ca0fbd6dd121ad755deb736e7757d053ced523c2e4959ff446d3f5"),
                    _graph("gliner_config", "gliner_config.json", "aebbf937fd8dcc2502141db616cc5862e61020c2b41520faeb7da5e1b81d32b4"),
                ),
                quant="q4f16",
                size_mb=551.4,
                role="default",
                revision="fe2a966130fe3ca7d4c2d1a6366745776f53c021",
                capabilities=_NUNER_CAPS,
                contract="nuner_zero",
                architecture="token",
                verified_at="2026-12-11",
                parity={
                    "reference": "fp16",
                    "suite": "bench:quantization",
                    "cases": 2,
                    "threshold": 0.5,
                    "precision": 1.0,
                    "recall": 1.0,
                    "f1": 1.0,
                    "reference_f1": 1.0,
                    "result": "bench/results/2026-12-14-quant-nuner-zero.json",
                },
            ),
        ),
        capabilities=_NUNER_CAPS,
        notes="Token-level checkpoint; the q4f16 default build keeps the same token-level quality at 60% of the size.",
    ),
    CatalogModel(
        id="gliner-biomed-small",
        name="GLiNER-BioMed small",
        contract="gliner_biomed",
        license="apache-2.0",
        params="~140M",
        architecture="DeBERTa-v3-small + span grid",
        languages="en",
        variants=(
            Variant(
                name="fp32",
                repo="rahulrajsonu/medisync-gliner-biomed-small-onnx",
                graphs=(
                    _graph("model", "model.onnx", "24bfd80ed82624146f53bd8f4fda11ea37c9d9af0816c3e1b1b4860531a85a9d"),
                    _graph("tokenizer", "tokenizer.json", "e5bc31c9671429c7ce84162ac3d47648518a2338089daa1280f9d411cf336213"),
                    _graph("gliner_config", "gliner_config.json", "e6e5c1cdd0b7044926ea5d78407b7bf50ad9e6e2252f0abe6bc842eb97396936"),
                ),
                quant="fp32",
                size_mb=611.3,
                role="default",
                revision="c86760871aee072c4712f914752207d90dd528fa",
                capabilities=Capabilities(
                    tasks=frozenset({"entities"}),
                    architectures=frozenset({"span"}),
                    decoders={"entities": frozenset({"span_grid"})},
                    relation_input="text",
                    languages=("en",),
                    max_context=2048,
                ),
                contract="gliner_biomed",
                architecture="span",
                verified_at="2026-12-11",
            ),
        ),
        capabilities=Capabilities(
            tasks=frozenset({"entities"}),
            architectures=frozenset({"span"}),
            decoders={"entities": frozenset({"span_grid"})},
            relation_input="text",
            languages=("en",),
            max_context=2048,
        ),
        notes="Biomedical entity checkpoint using the shared GLiNER span graph.",
    ),
    CatalogModel(
        id="gliner-pii-multi",
        name="GLiNER PII multi",
        contract="gliner_pii",
        license="Apache-2.0 (base); ONNX export license not declared",
        params="~300M",
        architecture="mDeBERTa-v3-base + span grid",
        languages="multi",
        variants=(
            Variant(
                name="fp16",
                repo="onnx-community/gliner_multi_pii-v1",
                graphs=(
                    _graph("model", "onnx/model_fp16.onnx", "e756837e13d16ef832f6cd9fca473c2c3dd1eb232cab13e6443d958d608e797b"),
                    _graph("tokenizer", "tokenizer.json", "914bd3c8fb7b525af9e23b60d0ec7b1248ddb2b99014efd9c02ebeb022f8cab7"),
                    _graph("config", "config.json", "8aece71b73ca0fbd6dd121ad755deb736e7757d053ced523c2e4959ff446d3f5"),
                    _graph("gliner_config", "gliner_config.json", "69e141f7fe1864e0d81ab0e542c68387d588db62393bcd93b471d54dcf0f5c16"),
                ),
                quant="fp16",
                size_mb=579.7,
                role="quality",
                revision="2e0397a7e8a250d76c37122232b3cbde42c8d629",
                capabilities=Capabilities(
                    tasks=frozenset({"entities"}),
                    architectures=frozenset({"span"}),
                    decoders={"entities": frozenset({"span_grid"})},
                    relation_input="text",
                    languages=("multi",),
                    max_context=384,
                ),
                contract="gliner_pii",
                architecture="span",
                verified_at="2026-12-11",
            ),
            Variant(
                name="q4f16",
                repo="onnx-community/gliner_multi_pii-v1",
                graphs=(
                    _graph("model", "onnx/model_q4f16.onnx", "a15335d32a5c4e13a89e470aa19593a0ebdd14847c1d6e8350afc7f825607d16"),
                    _graph("tokenizer", "tokenizer.json", "914bd3c8fb7b525af9e23b60d0ec7b1248ddb2b99014efd9c02ebeb022f8cab7"),
                    _graph("config", "config.json", "8aece71b73ca0fbd6dd121ad755deb736e7757d053ced523c2e4959ff446d3f5"),
                    _graph("gliner_config", "gliner_config.json", "69e141f7fe1864e0d81ab0e542c68387d588db62393bcd93b471d54dcf0f5c16"),
                ),
                quant="q4f16",
                size_mb=471.8,
                role="default",
                revision="2e0397a7e8a250d76c37122232b3cbde42c8d629",
                capabilities=Capabilities(
                    tasks=frozenset({"entities"}),
                    architectures=frozenset({"span"}),
                    decoders={"entities": frozenset({"span_grid"})},
                    relation_input="text",
                    languages=("multi",),
                    max_context=384,
                ),
                contract="gliner_pii",
                architecture="span",
                verified_at="2026-12-11",
                parity={
                    "reference": "fp16",
                    "suite": "bench:pii",
                    "cases": 15,
                    "threshold": 0.5,
                    "precision": 0.9259259259259259,
                    "recall": 0.9259259259259259,
                    "f1": 0.9259259259259259,
                    "reference_f1": 0.9259259259259259,
                    "result": "bench/results/2026-12-14-quant-pii.json",
                    "notes": "Matches fp16 on the 15-case bench suite; upstream card reports 33/41 vs 35/41 for the 41-item sample.",
                },
            ),
            Variant(
                name="q8emb4",
                repo="greg-gajda/gliner_multi_pii-v1-onnx-q8-emb4",
                license="Apache-2.0 (community conversion)",
                graphs=(
                    _graph("model", "model_q8_emb4.onnx", "bee75d24aefc09df9b02136c846846c8e827b6122bf4ccada6ef00960f9ccae2"),
                    _graph("tokenizer", "tokenizer.json", "c5b8041501fcdee792b9b112dd592861f04391a24633a73fd9f05aaaf6e8eff1"),
                    _graph("gliner_config", "gliner_config.json", "5e77904c4332c4477097c726b8f9dd7029c351e1ed010da0253be524f046c09b"),
                ),
                quant="q8emb4",
                size_mb=293.0,
                role="edge",
                revision="6f0fb72527ee7b344a9a0071dd10a90f93d45e2e",
                capabilities=Capabilities(
                    tasks=frozenset({"entities"}),
                    architectures=frozenset({"span"}),
                    decoders={"entities": frozenset({"span_grid"})},
                    relation_input="text",
                    languages=("multi",),
                    max_context=384,
                ),
                contract="gliner_pii",
                architecture="span",
                verified_at="2026-12-11",
                parity={
                    "reference": "fp16",
                    "suite": "bench:pii",
                    "cases": 15,
                    "threshold": 0.5,
                    "precision": 0.9259259259259259,
                    "recall": 0.9259259259259259,
                    "f1": 0.9259259259259259,
                    "reference_f1": 0.9259259259259259,
                    "result": "bench/results/2026-12-14-quant-pii.json",
                    "notes": "Matches fp16 on the 15-case bench suite; upstream card reports 33/41 vs 35/41 for the 41-item sample.",
                },
            ),
        ),
        capabilities=Capabilities(
            tasks=frozenset({"entities"}),
            architectures=frozenset({"span"}),
            decoders={"entities": frozenset({"span_grid"})},
            relation_input="text",
            languages=("multi",),
            max_context=384,
        ),
        notes="Multilingual PII span model; q4f16 is the default and the community q8emb4 build is the smallest measured edge option. The ONNX export has no license card; the base checkpoint is Apache-2.0.",
    ),
    CatalogModel(
        id="gliner2-base",
        name="GLiNER2 base",
        contract="gliner2_span",
        license="apache-2.0",
        params="~200M",
        architecture="DeBERTa-v3-base + schema span head",
        languages="multi",
        variants=(
            Variant(
                name="fp32",
                repo="lion-ai/gliner2-base-v1-onnx",
                graphs=(
                    _graph("model", "model.onnx", "fd35c38c038495693fe783b54df8381de75529e8f6836325f0186f8754d54a3d"),
                    _graph("tokenizer", "tokenizer.json", "1b7fbabfb4c690bed84c6793bfecae9b8dfe205751b04f9ffd1e76a1e7df9c16"),
                ),
                quant="fp32",
                size_mb=825.4,
                role="default",
                revision="5551729ccc76b30395bc9600f2348ec52a87cead",
                capabilities=Capabilities(
                    tasks=frozenset({"entities"}),
                    architectures=frozenset({"span"}),
                    decoders={"entities": frozenset({"span_grid"})},
                    relation_input="text",
                    languages=("en", "multi"),
                    max_context=512,
                ),
                contract="gliner2_span",
                architecture="span",
                verified_at="2026-12-11",
            ),
        ),
        capabilities=Capabilities(
            tasks=frozenset({"entities"}),
            architectures=frozenset({"span"}),
            decoders={"entities": frozenset({"span_grid"})},
            relation_input="text",
            languages=("en", "multi"),
            max_context=512,
        ),
        notes="Monolithic ONNX export with encoder + span head and explicit text/schema positions.",
    ),
    CatalogModel(
        id="gliner-x-large",
        name="GLiNER-X large",
        contract="gliner_span",
        license="CC BY-NC-SA 4.0 (non-commercial)",
        params="~1.2B",
        architecture="mT5-large encoder + span grid",
        languages="multi",
        variants=(
            Variant(
                name="fp32",
                repo="piotrekwitek/gliner-x-large-v0.5-onnx",
                graphs=(
                    _graph("model", "model_v05.onnx", "b8769588efb30d21b6c5618f8d832cba7fe7000b76901ef17764b8467fecaf06"),
                    _graph("tokenizer", "tokenizer.json", "644a91650f64b0fe5974cefcd293bafa754f014f8f72503ae7940ae652d22b2f"),
                    _graph("gliner_config", "gliner_config.json", "69614bd5c1e56c158a351bf89680d8c8008090feb378f61e41a433f805bc7dc6"),
                ),
                quant="fp32",
                size_mb=2434.0,
                role="default",
                revision="157a48b5cd30b8dc15ce62b733921008d8c529e7",
                extra_files=("model_v05.onnx.data",),
                extra_sha256={"model_v05.onnx.data": "6f05e5aaa1425cbcb00533f472af778e519c9b25659ed73b392aae251afa19e1"},
                capabilities=Capabilities(
                    tasks=frozenset({"entities"}),
                    architectures=frozenset({"span"}),
                    decoders={"entities": frozenset({"span_grid"})},
                    relation_input="text",
                    languages=("multi",),
                    max_context=1024,
                ),
                contract="gliner_span",
                architecture="span",
                verified_at="2026-12-11",
            ),
        ),
        capabilities=Capabilities(
            tasks=frozenset({"entities"}),
            architectures=frozenset({"span"}),
            decoders={"entities": frozenset({"span_grid"})},
            relation_input="text",
            languages=("multi",),
            max_context=1024,
        ),
        notes="Fused mT5-large export; tokenizer/config bundled from the upstream checkpoint. Upstream weights are CC BY-NC-SA 4.0 (non-commercial); the weights are not bundled in the wheel.",
    ),
    CatalogModel(
        id="gliner-relex-large",
        name="GLiNER-relex large",
        contract="gliner_relex",
        license="apache-2.0",
        params="~435M",
        architecture="DeBERTa-v3-large + joint relex head",
        languages="en",
        variants=(
            Variant(
                name="fp32",
                repo="Yoctottainc/gliner-relex-large-v1.0-onnx",
                graphs=(
                    _graph("model", "onnx/model.onnx", "2bc1f6c9ae8c5432173c1f6ee9f1a93cd0ee5b80a83c9220a02e6b4a924bc69b"),
                    _graph("tokenizer", "tokenizer.json", "1ff2f7e95fed6049d197bfc2272a50084c899960eea89b8024546d9a8b14a5b9"),
                    _graph("gliner_config", "gliner_config.json", "009031313c27dbdc255d4e9d85bdfb89f17259ccf4c82e8982ac763c249c1cdb"),
                ),
                quant="fp32",
                size_mb=1869.1,
                role="default",
                revision="599738c9c6f725bc8ef8a529bcbd9e3018b876f6",
                capabilities=Capabilities(
                    tasks=frozenset({"entities", "relations"}),
                    architectures=frozenset({"joint"}),
                    decoders={
                        "entities": frozenset({"span"}),
                        "relations": frozenset({"rel_idx"}),
                    },
                    relation_input="joint",
                    languages=("en",),
                    max_context=2048,
                ),
                contract="gliner_relex",
                architecture="joint",
                verified_at="2026-12-11",
            ),
        ),
        capabilities=Capabilities(
            tasks=frozenset({"entities", "relations"}),
            architectures=frozenset({"joint"}),
            decoders={
                "entities": frozenset({"span"}),
                "relations": frozenset({"rel_idx"}),
            },
            relation_input="joint",
            languages=("en",),
            max_context=2048,
        ),
        notes="Self-contained ONNX export with logits, rel_idx, rel_logits, rel_mask and entity_spans.",
    ),
    CatalogModel(
        id="nuner-zero-span",
        name="NuNER Zero span",
        contract="nuner_zero",
        license="mit",
        params="~300M",
        architecture="DeBERTa-v3-large + span marker head",
        languages="en",
        variants=(
            Variant(
                name="fp16",
                repo="onnx-community/NuNER_Zero-span",
                graphs=(
                    _graph("model", "onnx/model_fp16.onnx", "3b979942c40b82d7eca261fc54895ef6f20d07b1aea9d2a964058056a48e8bca"),
                    _graph("tokenizer", "tokenizer.json", "677203884d026e721115cf0daccf70ec4239545a13d6619e3e66d7151e0c9ce3"),
                    _graph("config", "config.json", "8aece71b73ca0fbd6dd121ad755deb736e7757d053ced523c2e4959ff446d3f5"),
                    _graph("gliner_config", "gliner_config.json", "8ae97b2564f99480473950d7a03e7d5426fea03dff812da9f521004359e71bcc"),
                ),
                quant="fp16",
                size_mb=912.4,
                role="quality",
                revision="d1d6eec6228f60f75b3ffdea099b6841c0b16b56",
                capabilities=_NUNER_CAPS,
                contract="nuner_zero",
                architecture="marker",
                verified_at="2026-12-11",
            ),
            Variant(
                name="q4f16",
                repo="onnx-community/NuNER_Zero-span",
                graphs=(
                    _graph("model", "onnx/model_q4f16.onnx", "7b532fd3ddd27197e1ab32254b008f5fb0ff3723276dcc252c8aec0eb4350b11"),
                    _graph("tokenizer", "tokenizer.json", "677203884d026e721115cf0daccf70ec4239545a13d6619e3e66d7151e0c9ce3"),
                    _graph("config", "config.json", "8aece71b73ca0fbd6dd121ad755deb736e7757d053ced523c2e4959ff446d3f5"),
                    _graph("gliner_config", "gliner_config.json", "8ae97b2564f99480473950d7a03e7d5426fea03dff812da9f521004359e71bcc"),
                ),
                quant="q4f16",
                size_mb=551.4,
                role="default",
                revision="d1d6eec6228f60f75b3ffdea099b6841c0b16b56",
                capabilities=_NUNER_CAPS,
                contract="nuner_zero",
                architecture="marker",
                verified_at="2026-12-11",
                parity={
                    "reference": "fp16",
                    "suite": "bench:quantization",
                    "cases": 2,
                    "threshold": 0.5,
                    "precision": 1.0,
                    "recall": 1.0,
                    "f1": 1.0,
                    "reference_f1": 1.0,
                    "result": "bench/results/2026-12-14-quant-nuner-zero-span.json",
                },
            ),
        ),
        capabilities=_NUNER_CAPS,
        notes="Long-span variant of NuNER Zero; the q4f16 default build keeps full quality at 60% of the size.",
    ),
)
CATALOG_BY_ID: dict[str, CatalogModel] = {model.id: model for model in CATALOG}

#: Adapters that ship with the toolkit today.
IMPLEMENTED_ADAPTERS = frozenset(
    {"fake", "gliner25_boundary", "gliner_span", "nuner_zero", "gliner_relex"}
)


def get(model_id: str) -> CatalogModel | None:
    return CATALOG_BY_ID.get(model_id)


def parse_alias(model_id: str) -> tuple[str, str | None]:
    """Split ``catalog-id@variant`` for catalog models.

    The variant is returned even when it is unknown: the caller can then use
    :func:`select_variant` to produce the canonical error that lists every
    available variant.
    """
    if "@" not in model_id:
        return model_id, None
    base, variant_name = model_id.rsplit("@", 1)
    if get(base) is not None:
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

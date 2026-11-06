"""extraction-toolkit — local-first encoder extractors on ONNX.

One engine, one adapter per model contract, schema-first extraction of entities,
relations and records, with library, CLI and REST surfaces.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .calibration import brier_score, expected_calibration_error, threshold_sweep
from .catalog import Capabilities, CatalogModel, GraphSpec, ModelInfo, Variant
from .config import Config, load_config, save_config
from .errors import (
    AdapterError,
    AdapterNotAvailableError,
    AdapterNotImplementedError,
    BackendFailureError,
    ExportNotVerifiedError,
    ExtractionToolkitError,
    InvalidRequestError,
    InvalidSchemaError,
    ModelNotDownloadedError,
    ModelNotFoundError,
    SchemaRequiredError,
    ServerBusyError,
    TextTooLongError,
    TruncationError,
    UnsupportedCapabilityError,
    VariantNotFoundError,
    VerificationError,
)
from .extractor import Extractor
from .models import ModelEntry, ModelStore, ResolvedModel
from .observability import (
    configure_logging,
    ensure_request_id,
    get_request_id,
    request_context,
)
from .results import Entity, Extraction, Record, Relation, Usage
from .schema import (
    Cardinality,
    EntitySchema,
    ExtractionSchema,
    FieldMode,
    FieldSpec,
    FieldType,
    RecordSchema,
    RecordSpec,
    RelationSchema,
    RelationSpec,
    entities,
    field,
    normalize_schema,
    record,
    records,
    relation,
    relations,
    schema,
)
from .tasks import run_entities, run_records, run_relations

__all__ = [
    "AdapterError",
    "AdapterNotAvailableError",
    "AdapterNotImplementedError",
    "BackendFailureError",
    "Capabilities",
    "Cardinality",
    "CatalogModel",
    "Config",
    "Entity",
    "EntitySchema",
    "ExportNotVerifiedError",
    "Extraction",
    "ExtractionSchema",
    "ExtractionToolkitError",
    "Extractor",
    "FieldMode",
    "FieldSpec",
    "FieldType",
    "GraphSpec",
    "InvalidRequestError",
    "InvalidSchemaError",
    "ModelEntry",
    "ModelInfo",
    "ModelNotFoundError",
    "ModelNotDownloadedError",
    "ModelStore",
    "Record",
    "RecordSchema",
    "RecordSpec",
    "Relation",
    "RelationSchema",
    "RelationSpec",
    "ResolvedModel",
    "SchemaRequiredError",
    "ServerBusyError",
    "TextTooLongError",
    "TruncationError",
    "UnsupportedCapabilityError",
    "Usage",
    "Variant",
    "VariantNotFoundError",
    "VerificationError",
    "__version__",
    "brier_score",
    "configure_logging",
    "entities",
    "ensure_request_id",
    "expected_calibration_error",
    "field",
    "get_request_id",
    "load_config",
    "normalize_schema",
    "record",
    "records",
    "relation",
    "relations",
    "request_context",
    "run_entities",
    "run_records",
    "run_relations",
    "save_config",
    "schema",
    "threshold_sweep",
]

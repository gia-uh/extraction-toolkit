"""Versioned wire contracts for the REST surface.

The programmatic core is the superset. These modules are conformance-tested
projections of a subset of it.
"""

from __future__ import annotations

from .common import ErrorDetail, ErrorResponse, WireUsage, error_payload
from .extract_v1 import (
    EntityModel,
    ExtractBatchRequest,
    ExtractBatchResponse,
    ExtractRequest,
    ExtractResponse,
    ExtractSchemaModel,
    FieldSpecModel,
    RecordModel,
    RecordSpecModel,
    RelationModel,
    RelationSpecModel,
    response_from_extraction,
    schema_to_model,
)
from .mapping import extraction_response, request_kwargs, request_schema, schema_payload

__all__ = [
    "EntityModel",
    "ErrorDetail",
    "ErrorResponse",
    "ExtractBatchRequest",
    "ExtractBatchResponse",
    "ExtractRequest",
    "ExtractResponse",
    "ExtractSchemaModel",
    "FieldSpecModel",
    "RecordModel",
    "RecordSpecModel",
    "RelationModel",
    "RelationSpecModel",
    "WireUsage",
    "error_payload",
    "extraction_response",
    "request_kwargs",
    "request_schema",
    "response_from_extraction",
    "schema_payload",
    "schema_to_model",
]

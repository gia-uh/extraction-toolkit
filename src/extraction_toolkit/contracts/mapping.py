"""Pure projections between the core and the wire contract."""

from __future__ import annotations

from ..results import Extraction
from ..schema import ExtractionSchema
from .extract_v1 import (
    ExtractRequest,
    ExtractResponse,
    ExtractSchemaModel,
    response_from_extraction,
    schema_to_model,
)


def request_schema(request: ExtractRequest) -> ExtractionSchema:
    return request.schema.to_domain()


def request_kwargs(request: ExtractRequest) -> dict[str, object]:
    return {
        "threshold": request.threshold,
        "record_mode": request.record_mode,
        "strict": request.strict,
    }


def extraction_response(result: Extraction) -> ExtractResponse:
    return response_from_extraction(result)


def schema_payload(schema: ExtractionSchema) -> ExtractSchemaModel:
    return schema_to_model(schema)


__all__ = [
    "extraction_response",
    "request_kwargs",
    "request_schema",
    "schema_payload",
]

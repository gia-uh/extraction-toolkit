"""Pure projections between the core and the wire contract."""

from __future__ import annotations

from dataclasses import replace

from ..options import ExtractionOptions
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


def request_options(request: ExtractRequest) -> ExtractionOptions:
    if request.options is not None:
        options = request.options.to_domain()
    else:
        options = ExtractionOptions.from_threshold(request.threshold, strict=request.strict)
    if request.record_mode is not None:
        options = replace(options, record_mode=request.record_mode)
    return options


def request_kwargs(request: ExtractRequest) -> dict[str, object]:
    return {"options": request_options(request)}


def extraction_response(result: Extraction) -> ExtractResponse:
    return response_from_extraction(result)


def schema_payload(schema: ExtractionSchema) -> ExtractSchemaModel:
    return schema_to_model(schema)


__all__ = [
    "extraction_response",
    "request_kwargs",
    "request_options",
    "request_schema",
    "schema_payload",
]

"""The toolkit's error hierarchy.

Every error raised on purpose derives from :class:`ExtractionToolkitError`, so
applications can catch one type, the CLI can turn it into a stable exit code and
the REST layer can map it to an HTTP contract without parsing strings.
"""

from __future__ import annotations

from typing import Any


class ExtractionToolkitError(Exception):
    """Base class for every error the toolkit raises on purpose."""

    code = "extraction_toolkit_error"

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "code": self.code,
            "message": str(self),
        }


class ModelNotFoundError(ExtractionToolkitError):
    """An identifier is neither in the catalog, the cache nor a local path."""

    code = "model_not_found"


class VariantNotFoundError(ModelNotFoundError):
    """The model exists but the requested variant does not."""

    code = "variant_not_found"


class ModelNotDownloadedError(ModelNotFoundError):
    """A catalog model is known but its selected variant is not cached."""

    code = "model_not_downloaded"


class ExportNotVerifiedError(ExtractionToolkitError):
    """The model's ONNX export has not passed the verification gate."""

    code = "export_not_verified"


class AdapterError(ExtractionToolkitError):
    """The inference adapter failed."""

    code = "adapter_error"


class AdapterNotAvailableError(AdapterError):
    """The adapter is not available, or its runtime is missing."""

    code = "adapter_not_available"


class AdapterNotImplementedError(AdapterNotAvailableError):
    """A planned adapter has not been written yet."""

    code = "adapter_not_implemented"


class AdapterContractError(AdapterError):
    """An adapter declares a task but does not implement the matching protocol."""

    code = "adapter_contract_error"


class BackendFailureError(AdapterError):
    """ONNX Runtime, the tokenizer or another backend failed."""

    code = "backend_failure"


class InvalidRequestError(ExtractionToolkitError, ValueError):
    """A request is malformed outside the schema itself."""

    code = "invalid_request"


class InvalidSchemaError(ExtractionToolkitError, ValueError):
    """The extraction schema is malformed."""

    code = "invalid_schema"


class SchemaRequiredError(InvalidSchemaError):
    """The caller requested records (or extraction) without a schema."""

    code = "schema_required"


class UnsupportedCapabilityError(ExtractionToolkitError):
    """The selected model does not support the requested task or decoder."""

    code = "unsupported_capability"


class TextTooLongError(ExtractionToolkitError):
    """The input exceeds the model's declared context."""

    code = "text_too_long"


class TruncationError(ExtractionToolkitError):
    """Strict mode was requested and the adapter had to truncate input."""

    code = "truncated_input"


class VerificationError(ExtractionToolkitError):
    """A cached model failed hash or session verification."""

    code = "verification_failed"


class ServerBusyError(ExtractionToolkitError):
    """The server concurrency gate is full; the caller should retry later."""

    code = "server_busy"

    def __init__(self, message: str = "server is at capacity", retry_after: float = 1.0) -> None:
        super().__init__(message)
        self.retry_after = max(0.0, float(retry_after))


__all__ = [
    "AdapterContractError",
    "AdapterError",
    "AdapterNotAvailableError",
    "AdapterNotImplementedError",
    "BackendFailureError",
    "ExportNotVerifiedError",
    "ExtractionToolkitError",
    "InvalidRequestError",
    "InvalidSchemaError",
    "ModelNotFoundError",
    "ModelNotDownloadedError",
    "SchemaRequiredError",
    "ServerBusyError",
    "TextTooLongError",
    "TruncationError",
    "UnsupportedCapabilityError",
    "VariantNotFoundError",
    "VerificationError",
]

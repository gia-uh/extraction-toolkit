"""Shared wire primitives."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ErrorDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    type: str = "invalid_request_error"


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    error: ErrorDetail


class WireUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    estimated: bool = True


def error_payload(
    message: str,
    *,
    code: str = "invalid_request",
    error_type: str = "invalid_request_error",
) -> dict[str, Any]:
    """JSON-friendly error envelope used by the REST boundary."""
    return {
        "error": {
            "code": code,
            "message": message,
            "type": error_type,
        }
    }


__all__ = ["ErrorDetail", "ErrorResponse", "WireUsage", "error_payload"]

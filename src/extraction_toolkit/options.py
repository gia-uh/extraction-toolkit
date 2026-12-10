"""Per-call extraction options."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field as dc_field


@dataclass(frozen=True)
class ExtractionOptions:
    """Thresholds and execution options for one extraction call.

    Thresholds are per task because the literature uses different cutoffs for
    entity spans, relation pairs and record fields.
    """

    entity_threshold: float = 0.5
    relation_threshold: float = 0.5
    record_threshold: float = 0.5
    attribute_threshold: float = 0.5
    argument_threshold: float = 0.2
    label_thresholds: Mapping[str, float] = dc_field(default_factory=dict)
    strict: bool = False
    batch_size: int | None = None
    record_mode: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "entity_threshold",
            "relation_threshold",
            "record_threshold",
            "attribute_threshold",
            "argument_threshold",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        object.__setattr__(
            self,
            "label_thresholds",
            {str(label): float(value) for label, value in dict(self.label_thresholds).items()},
        )
        if self.batch_size is not None and self.batch_size <= 0:
            raise ValueError("batch_size must be positive")

    @classmethod
    def from_threshold(cls, threshold: float, *, strict: bool = False) -> ExtractionOptions:
        """Build options with one threshold applied to every task."""
        return cls(
            entity_threshold=threshold,
            relation_threshold=threshold,
            record_threshold=threshold,
            attribute_threshold=threshold,
            argument_threshold=threshold,
            strict=strict,
        )

    def for_task(self, task: str) -> float:
        return {
            "entities": self.entity_threshold,
            "relations": self.relation_threshold,
            "records": self.record_threshold,
            "attributes": self.attribute_threshold,
        }.get(task, self.entity_threshold)

    def to_dict(self) -> dict[str, object]:
        return {
            "entity_threshold": self.entity_threshold,
            "relation_threshold": self.relation_threshold,
            "record_threshold": self.record_threshold,
            "attribute_threshold": self.attribute_threshold,
            "argument_threshold": self.argument_threshold,
            "label_thresholds": dict(self.label_thresholds),
            "strict": self.strict,
            "batch_size": self.batch_size,
            "record_mode": self.record_mode,
        }


__all__ = ["ExtractionOptions"]

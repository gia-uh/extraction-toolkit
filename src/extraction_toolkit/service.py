"""Capability validation, execution planning and result assembly."""

from __future__ import annotations

from dataclasses import dataclass

from .adapters.base import (
    Adapter,
    AttributeExtractor,
    EntityExtractor,
    RecordExtractor,
    RelationExtractor,
    SchemaExtractor,
)
from .catalog import Capabilities
from .engine import OnnxEngine
from .errors import AdapterContractError, InvalidSchemaError, UnsupportedCapabilityError
from .options import ExtractionOptions
from .results import Extraction, TaskResult, Usage
from .schema import ExtractionSchema


@dataclass(frozen=True)
class PlanStep:
    """One handler invocation in a composed extraction plan."""

    task: str


@dataclass(frozen=True)
class ExtractionPlan:
    """How a schema will be executed against one adapter."""

    steps: tuple[PlanStep, ...]
    joint: bool = False
    record_mode: str | None = None

    @property
    def tasks(self) -> tuple[str, ...]:
        return tuple(step.task for step in self.steps)


class ExtractionService:
    """Validate a schema against capabilities and dispatch to an adapter."""

    def validate(
        self,
        schema: ExtractionSchema,
        capabilities: Capabilities,
        *,
        record_mode: str | None = None,
    ) -> str | None:
        for task in schema.tasks:
            if not capabilities.supports(task):
                raise UnsupportedCapabilityError(
                    f"the selected export does not support {task!r}; "
                    f"it supports {sorted(capabilities.tasks)}"
                )
        if schema.entities is not None:
            if (
                capabilities.max_labels is not None
                and len(schema.entities.labels) > capabilities.max_labels
            ):
                raise UnsupportedCapabilityError(
                    f"the schema has {len(schema.entities.labels)} labels; "
                    f"the export supports at most {capabilities.max_labels}"
                )
            if capabilities.labels is not None:
                unsupported = set(schema.entities.labels) - set(capabilities.labels)
                if unsupported:
                    raise UnsupportedCapabilityError(
                        f"the export has fixed labels; unsupported: {sorted(unsupported)}"
                    )
        if (
            schema.relations is not None
            and capabilities.relation_input == "mentions"
            and schema.entities is None
        ):
            raise UnsupportedCapabilityError(
                "this export classifies relations over existing entity mentions; "
                "add an entities section or pass entity spans"
            )
        if schema.records is not None:
            return self._record_mode(capabilities, record_mode)
        return None

    @staticmethod
    def _record_mode(capabilities: Capabilities, requested: str | None) -> str:
        if not capabilities.record_modes:
            raise UnsupportedCapabilityError("the export does not declare a record decoder")
        if requested is not None:
            if requested not in capabilities.record_modes:
                raise UnsupportedCapabilityError(
                    f"record mode {requested!r} is not supported; "
                    f"available: {sorted(capabilities.record_modes)}"
                )
            return requested
        if len(capabilities.record_modes) == 1:
            return next(iter(capabilities.record_modes))
        raise InvalidSchemaError(
            "the export supports several record modes; choose one of "
            f"{sorted(capabilities.record_modes)}"
        )

    def plan(
        self,
        adapter: Adapter,
        schema: ExtractionSchema,
        *,
        record_mode: str | None = None,
    ) -> ExtractionPlan:
        resolved_record_mode = self.validate(
            schema, adapter.capabilities, record_mode=record_mode
        )
        if isinstance(adapter, SchemaExtractor):
            return ExtractionPlan(
                steps=tuple(PlanStep(task) for task in schema.tasks),
                joint=True,
                record_mode=resolved_record_mode,
            )

        protocols = {
            "entities": EntityExtractor,
            "relations": RelationExtractor,
            "records": RecordExtractor,
            "attributes": AttributeExtractor,
        }
        steps: list[PlanStep] = []
        for task in schema.tasks:
            protocol = protocols.get(task)
            if protocol is None or not isinstance(adapter, protocol):
                raise AdapterContractError(
                    f"adapter {getattr(adapter, 'name', type(adapter).__name__)!r} "
                    f"declares {task!r} but does not implement {protocol.__name__ if protocol else 'a handler'}"
                )
            steps.append(PlanStep(task))
        return ExtractionPlan(steps=tuple(steps), record_mode=resolved_record_mode)

    def run(
        self,
        adapter: Adapter,
        engine: OnnxEngine | None,
        text: str,
        schema: ExtractionSchema,
        *,
        options: ExtractionOptions,
        plan: ExtractionPlan | None = None,
    ) -> TaskResult:
        plan = plan or self.plan(adapter, schema, record_mode=None)
        if plan.joint:
            if not isinstance(adapter, SchemaExtractor):
                raise AdapterContractError("the plan requires a SchemaExtractor")
            return adapter.extract(engine, text, schema, options=options)

        result = TaskResult()
        for step in plan.steps:
            if step.task == "entities" and schema.entities is not None:
                if not isinstance(adapter, EntityExtractor):
                    raise AdapterContractError("the plan requires an EntityExtractor")
                result = result.merge(
                    adapter.extract_entities(
                        engine,
                        text,
                        schema.entities.labels,
                        options=options,
                    )
                )
            elif step.task == "relations" and schema.relations is not None:
                if not isinstance(adapter, RelationExtractor):
                    raise AdapterContractError("the plan requires a RelationExtractor")
                result = result.merge(
                    adapter.extract_relations(
                        engine,
                        text,
                        schema.relations.relations,
                        result.entities,
                        options=options,
                    )
                )
            elif step.task == "records" and schema.records is not None:
                if not isinstance(adapter, RecordExtractor):
                    raise AdapterContractError("the plan requires a RecordExtractor")
                mode = plan.record_mode or self._record_mode(
                    adapter.capabilities, options.record_mode
                )
                result = result.merge(
                    adapter.extract_records(
                        engine,
                        text,
                        schema.records,
                        mode=mode,
                        options=options,
                    )
                )
            elif step.task == "attributes" and schema.attributes is not None:
                if not isinstance(adapter, AttributeExtractor):
                    raise AdapterContractError("the plan requires an AttributeExtractor")
                result = result.merge(
                    adapter.extract_attributes(
                        engine,
                        text,
                        schema.attributes,
                        result.entities,
                        options=options,
                    )
                )
        return result


def build_extraction(
    result: TaskResult,
    *,
    model: str | None,
    variant: str | None,
    adapter: str | None,
    record_mode: str | None,
    usage: Usage,
    latency_ms: float | None,
    request_id: str | None,
) -> Extraction:
    """Add identity and runtime metadata to a handler result."""
    return Extraction(
        entities=result.entities,
        relations=result.relations,
        records=result.records,
        attributes=result.attributes,
        model=model,
        variant=variant,
        adapter=adapter,
        record_mode=record_mode,  # type: ignore[arg-type]
        usage=result.usage or usage,
        latency_ms=latency_ms,
        warnings=result.warnings,
        request_id=request_id,
        truncated=result.truncated,
    )


__all__ = ["ExtractionPlan", "ExtractionService", "PlanStep", "build_extraction"]

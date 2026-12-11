"""Self-contained GLiNER-relex ONNX adapter.

The export from ``Yoctottainc/gliner-relex-large-v1.0-onnx`` is a single graph
with the entity and relation heads::

    inputs : input_ids, attention_mask, words_mask, text_lengths,
             span_idx, span_mask
    outputs: logits, rel_idx, rel_logits, rel_mask, entity_spans

Prompt::

    [CLS] <<ENT>> label ... <<SEP>> <<REL>> relation ... <<SEP>> text [SEP]

``rel_idx`` indexes the compacted entity list produced by the model; the
``entity_spans`` output is required to map those indices back to word spans.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..catalog import Capabilities
from ..engine import OnnxEngine, encode
from ..errors import AdapterError, UnsupportedCapabilityError
from ..options import ExtractionOptions
from ..results import Entity, Relation, TaskResult, Usage
from ..schema import ExtractionSchema, RelationSpec

WORD_PATTERN = re.compile(r"\w+(?:[-_]\w+)*|\S", re.UNICODE)


@dataclass(frozen=True)
class _Word:
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class _Span:
    start: int
    end: int
    label: str
    score: float


class GlinerRelexAdapter:
    name = "gliner_relex"
    required_roles = frozenset({"model", "tokenizer", "gliner_config"})
    capabilities = Capabilities(
        tasks=frozenset({"entities", "relations"}),
        architectures=frozenset({"joint"}),
        decoders={
            "entities": frozenset({"span"}),
            "relations": frozenset({"rel_idx"}),
        },
        relation_input="joint",
        record_modes=frozenset(),
        modalities=frozenset({"text"}),
        languages=("en",),
        max_context=2048,
    )

    def __init__(self, **options: Any) -> None:
        self.options = dict(options)

    def extract(
        self,
        engine: OnnxEngine | None,
        text: str,
        schema: ExtractionSchema,
        *,
        options: ExtractionOptions,
    ) -> TaskResult:
        if engine is None:
            raise AdapterError("GLiNER-relex needs an OnnxEngine")
        if schema.records is not None or schema.attributes is not None:
            raise UnsupportedCapabilityError(
                "GLiNER-relex supports only entities and relations"
            )
        config = engine.read_json("gliner_config")
        words = _split_words(text)
        if not words:
            return TaskResult()

        entity_labels = _entity_labels(schema)
        relation_specs = schema.relations.relations if schema.relations is not None else {}
        if not entity_labels and not relation_specs:
            return TaskResult()

        prompt = _prompt_tokens(entity_labels, relation_specs, config)
        input_ids, words_mask = _encode_prompt(
            engine,
            words,
            prompt,
            config,
        )
        max_width = int(config.get("max_width", 12))
        max_len = int(config.get("max_len", 2048))
        truncated = False
        warnings: list[str] = []
        if len(words) > max_len:
            words = words[:max_len]
            truncated = True
            warnings.append(f"input truncated to max_len={max_len} words")

        word_count = len(words)
        starts = np.repeat(np.arange(word_count, dtype=np.int64), max_width)
        offsets = np.tile(np.arange(max_width, dtype=np.int64), word_count)
        span_idx = np.stack([starts, starts + offsets], axis=1)[None, :, :]
        span_mask = (span_idx[0, :, 1] < word_count)[None, :]
        feeds = {
            "input_ids": np.asarray([input_ids], dtype=np.int64),
            "attention_mask": np.ones((1, len(input_ids)), dtype=np.int64),
            "words_mask": np.asarray([words_mask], dtype=np.int64),
            "text_lengths": np.asarray([[word_count]], dtype=np.int64),
            "span_idx": span_idx,
            "span_mask": span_mask,
        }
        outputs = _run_by_name(engine.session("model"), feeds)
        logits = np.asarray(outputs["logits"])
        rel_idx = np.asarray(outputs.get("rel_idx", np.zeros((1, 0, 2), dtype=np.int64)))
        rel_logits = np.asarray(outputs.get("rel_logits", np.zeros((1, 0, 1), dtype=np.float32)))
        rel_mask = np.asarray(outputs.get("rel_mask", np.zeros((1, 0), dtype=bool)))
        entity_spans = np.asarray(outputs.get("entity_spans", np.zeros((1, 0, 2), dtype=np.int64)))

        spans = self._decode_entities(
            text,
            words,
            logits,
            entity_labels,
            span_idx[0],
            span_mask[0],
            options,
        )
        relations = self._decode_relations(
            spans,
            rel_idx,
            rel_logits,
            rel_mask,
            entity_spans,
            list(relation_specs),
            options,
        )
        return TaskResult(
            entities=tuple(span_entity for span_entity, _ in spans),
            relations=tuple(relations),
            warnings=tuple(warnings),
            truncated=truncated,
            usage=Usage(input_tokens=len(input_ids), estimated=True),
        )

    @staticmethod
    def _decode_entities(
        text: str,
        words: list[_Word],
        logits: np.ndarray,
        labels: list[str],
        span_idx: np.ndarray,
        span_mask: np.ndarray,
        options: ExtractionOptions,
    ) -> list[tuple[Entity, tuple[int, int]]]:
        # logits: [1, words, max_width, classes+1]; class 0 is padding.
        candidates: list[tuple[float, int, int, str]] = []
        class_count = logits.shape[-1]
        for start in range(logits.shape[1]):
            for width in range(logits.shape[2]):
                end = start + width
                if end >= len(words):
                    continue
                for class_index in range(min(class_count, len(labels))):
                    label = labels[class_index]
                    threshold = options.label_thresholds.get(label, options.entity_threshold)
                    score = _sigmoid(float(logits[0, start, width, class_index]))
                    if score >= threshold:
                        candidates.append((score, start, end, label))
        candidates.sort(key=lambda item: item[0], reverse=True)
        kept: list[tuple[float, int, int, str]] = []
        for candidate in candidates:
            score, start, end, label = candidate
            if any(start <= other_end and other_start <= end for _, other_start, other_end, _ in kept):
                continue
            kept.append(candidate)
        result: list[tuple[Entity, tuple[int, int]]] = []
        for score, start, end, label in sorted(kept, key=lambda item: (item[1], item[2])):
            start_char = words[start].start
            end_char = min(words[end].end, len(text))
            if start_char >= end_char:
                continue
            result.append(
                (
                    Entity(
                        text=text[start_char:end_char],
                        label=label,
                        start=start_char,
                        end=end_char,
                        score=score,
                    ),
                    (start, end),
                )
            )
        return result

    @staticmethod
    def _decode_relations(
        spans: list[tuple[Entity, tuple[int, int]]],
        rel_idx: np.ndarray,
        rel_logits: np.ndarray,
        rel_mask: np.ndarray,
        entity_spans: np.ndarray,
        relation_labels: list[str],
        options: ExtractionOptions,
    ) -> list[Relation]:
        if not relation_labels or rel_idx.size == 0:
            return []
        by_boundary = {boundary: entity for entity, boundary in spans}
        model_to_decoded: dict[int, Entity] = {}
        for index, boundary in enumerate(entity_spans[0].tolist()):
            key = (int(boundary[0]), int(boundary[1]))
            entity = by_boundary.get(key)
            if entity is not None:
                model_to_decoded[index] = entity
        best: dict[tuple[int, int, int, int, str], Relation] = {}
        for pair_index in range(rel_idx.shape[1]):
            if rel_mask.size and not bool(rel_mask[0, pair_index]):
                continue
            head_model, tail_model = (int(value) for value in rel_idx[0, pair_index])
            head = model_to_decoded.get(head_model)
            tail = model_to_decoded.get(tail_model)
            if head is None or tail is None or head == tail:
                continue
            for class_index in range(min(rel_logits.shape[-1], len(relation_labels))):
                label = relation_labels[class_index]
                score = _sigmoid(float(rel_logits[0, pair_index, class_index]))
                if score < options.relation_threshold:
                    continue
                key = (head.start, head.end, tail.start, tail.end, label)  # type: ignore[assignment]
                current = best.get(key)
                if current is None or score > current.score:
                    best[key] = Relation(head=head, tail=tail, label=label, score=score)
        return list(best.values())


def _entity_labels(schema: ExtractionSchema) -> list[str]:
    if schema.entities is not None:
        return list(schema.entities.labels)
    labels: list[str] = []
    if schema.relations is not None:
        for spec in schema.relations.relations.values():
            for label in (spec.head, spec.tail):
                if label and label not in labels:
                    labels.append(label)
    return labels


def _prompt_tokens(
    entity_labels: list[str],
    relation_specs: dict[str, RelationSpec],
    config: dict[str, Any],
) -> list[str]:
    ent_token = str(config.get("ent_token") or "<<ENT>>")
    rel_token = str(config.get("rel_token") or "<<REL>>")
    sep_token = str(config.get("sep_token") or "<<SEP>>")
    prompt: list[str] = []
    for label in entity_labels:
        prompt.extend([ent_token, label.lower()])
    prompt.append(sep_token)
    for label in relation_specs:
        prompt.extend([rel_token, label.lower()])
    prompt.append(sep_token)
    return prompt


def _encode_prompt(
    engine: OnnxEngine,
    words: list[_Word],
    prompt: list[str],
    config: dict[str, Any],
) -> tuple[list[int], list[int]]:
    tokenizer = engine.tokenizer
    try:
        encoded = tokenizer(
            [*prompt, *(word.text for word in words)],
            is_split_into_words=True,
            add_special_tokens=True,
            return_tensors=None,
        )
        word_ids = encoded.word_ids()
        return [int(token) for token in encoded["input_ids"]], [
            0 if word_id is None or word_id < len(prompt) else int(word_id - len(prompt) + 1)
            for word_id in word_ids
        ]
    except Exception:  # noqa: BLE001 - tokenizers.Tokenizer fallback
        pass
    cls_id = _special_id(tokenizer, "[CLS]")
    sep_id = _special_id(tokenizer, "[SEP]")
    input_ids: list[int] = []
    words_mask: list[int] = []
    if cls_id is not None:
        input_ids.append(cls_id)
        words_mask.append(0)
    for token in prompt:
        ids = encode(tokenizer, token)
        input_ids.extend(ids)
        words_mask.extend([0] * len(ids))
    for index, word in enumerate(words, start=1):
        ids = encode(tokenizer, word.text)
        input_ids.extend(ids)
        words_mask.extend([index] + [0] * (len(ids) - 1))
    if sep_id is not None:
        input_ids.append(sep_id)
        words_mask.append(0)
    return input_ids, words_mask


def _split_words(text: str) -> list[_Word]:
    return [
        _Word(match.group(0), match.start(), match.end())
        for match in WORD_PATTERN.finditer(text)
    ]


def _special_id(tokenizer: Any, token: str) -> int | None:
    if hasattr(tokenizer, "token_to_id"):
        value = tokenizer.token_to_id(token)
        if value is not None:
            return int(value)
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        value = tokenizer.convert_tokens_to_ids(token)
        if isinstance(value, int) and value >= 0:
            return value
    return None


def _run_by_name(session: Any, feeds: dict[str, Any]) -> dict[str, Any]:
    names = [output.name for output in session.get_outputs()]
    values = session.run(None, feeds)
    return dict(zip(names, values, strict=False))


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


__all__ = ["GlinerRelexAdapter"]

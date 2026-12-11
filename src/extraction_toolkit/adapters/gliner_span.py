"""Fused span-grid adapter for GLiNER v2.1 and NuNER-style exports.

The ONNX graph contains the encoder, span representation and classifier. The
prompt is ``[CLS] <<ENT>> label ... <<SEP>> words [SEP]``; span candidates are
the full word grid and the graph returns ``logits[word, width, class]``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..catalog import Capabilities
from ..engine import OnnxEngine, encode
from ..errors import AdapterError
from ..options import ExtractionOptions
from ..results import Entity, TaskResult, Usage

WORD_PATTERN = re.compile(r"\w+(?:[-_]\w+)*|\S", re.UNICODE)


@dataclass(frozen=True)
class _Word:
    text: str
    start: int
    end: int


class GlinerSpanAdapter:
    """Entity-only adapter for a fused GLiNER span graph."""

    name = "gliner_span"
    required_roles = frozenset({"model", "tokenizer", "gliner_config"})
    capabilities = Capabilities(
        tasks=frozenset({"entities"}),
        architectures=frozenset({"span"}),
        decoders={"entities": frozenset({"span_grid"})},
        relation_input="text",
        record_modes=frozenset(),
        modalities=frozenset({"text"}),
        languages=("en", "multi"),
        max_context=384,
    )

    def __init__(self, **options: Any) -> None:
        self.options = dict(options)

    def extract_entities(
        self,
        engine: OnnxEngine | None,
        text: str,
        labels: dict[str, str] | Any,
        *,
        options: ExtractionOptions,
    ) -> TaskResult:
        if engine is None:
            raise AdapterError("the span adapter needs an OnnxEngine")
        config = self._config(engine)
        words = _split_words(text)
        if not words:
            return TaskResult()
        max_width = int(config.get("max_width", 12))
        max_len = int(config.get("max_len", 384))
        truncated = False
        warnings: list[str] = []
        if len(words) > max_len:
            words = words[:max_len]
            truncated = True
            warnings.append(f"input truncated to max_len={max_len} words")

        input_ids, words_mask = self._encode_prompt(
            engine.tokenizer,
            text,
            words,
            list(labels),
            config,
        )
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
        logits = np.asarray(outputs.get("logits", outputs.get("logits_1")))
        if logits.ndim != 4:
            raise AdapterError(f"unexpected GLiNER logits shape {logits.shape}")
        classes = min(logits.shape[3], len(labels))
        entities: list[Entity] = []
        for class_index, label in enumerate(list(labels)[:classes]):
            threshold = options.label_thresholds.get(label, options.entity_threshold)
            best: dict[tuple[int, int], float] = {}
            for start in range(word_count):
                for width in range(max_width):
                    end = start + width
                    if end >= word_count:
                        continue
                    score = _sigmoid(float(logits[0, start, width, class_index]))
                    if score >= threshold:
                        best[(start, end)] = max(score, best.get((start, end), -1.0))
            kept: list[tuple[int, int, float]] = []
            for (start, end), score in sorted(best.items(), key=lambda item: -item[1]):
                if any(start < ke and ks < end for ks, ke, _ in kept):
                    continue
                kept.append((start, end, score))
            for start, end, score in kept:
                # GLiNER span_idx uses an inclusive end word; Entity uses half-open.
                entity = _entity_from_words(text, words, start, end + 1, label, score)
                if entity is not None:
                    entities.append(entity)
        return TaskResult(
            entities=tuple(entities),
            warnings=tuple(warnings),
            truncated=truncated,
            usage=Usage(input_tokens=len(input_ids), estimated=True),
        )

    @staticmethod
    def _config(engine: OnnxEngine) -> dict[str, Any]:
        for role in ("gliner_config", "config"):
            try:
                data = engine.read_json(role)
            except Exception:  # noqa: BLE001 - try the next role
                continue
            if isinstance(data, dict):
                return data
        return {}

    @staticmethod
    def _encode_prompt(
        tokenizer: Any,
        text: str,
        words: list[_Word],
        labels: list[str],
        config: dict[str, Any],
    ) -> tuple[list[int], list[int]]:
        ent_token = str(config.get("ent_token") or "<<ENT>>")
        sep_token = str(config.get("sep_token") or "<<SEP>>")
        prompt: list[str] = []
        for label in labels:
            prompt.extend([ent_token, str(label).lower()])
        prompt.append(sep_token)

        # HuggingFace tokenizers need the token boundary information from
        # ``is_split_into_words``; tokenizers.Tokenizer does not expose it.
        try:
            encoded = tokenizer(
                [*prompt, *(word.text for word in words)],
                is_split_into_words=True,
                add_special_tokens=True,
                return_tensors=None,
            )
            input_ids = [int(token) for token in encoded["input_ids"]]
            word_ids = encoded.word_ids()
            words_mask = [
                0
                if word_id is None or word_id < len(prompt)
                else int(word_id - len(prompt) + 1)
                for word_id in word_ids
            ]
            return input_ids, words_mask
        except Exception:  # noqa: BLE001 - fall back to the manual path
            pass

        cls_id = _special_id(tokenizer, "[CLS]")
        sep_id = _special_id(tokenizer, "[SEP]")
        input_ids: list[int] = []
        words_mask: list[int] = []

        def add(token: str, mask: int = 0) -> None:
            ids = encode(tokenizer, token)
            input_ids.extend(ids)
            words_mask.extend([mask] * len(ids))

        if cls_id is not None:
            input_ids.append(cls_id)
            words_mask.append(0)
        for token in prompt:
            add(token)
        for index, word in enumerate(words, start=1):
            ids = encode(tokenizer, word.text)
            input_ids.extend(ids)
            words_mask.extend([index] + [0] * (len(ids) - 1))
        if sep_id is not None:
            input_ids.append(sep_id)
            words_mask.append(0)
        return input_ids, words_mask


class BiomedGlinerSpanAdapter(GlinerSpanAdapter):
    """GLiNER-BioMed uses the same fused span graph as GLiNER 2.1."""

    name = "gliner_biomed"
    capabilities = Capabilities(
        tasks=frozenset({"entities"}),
        architectures=frozenset({"span"}),
        decoders={"entities": frozenset({"span_grid"})},
        relation_input="text",
        record_modes=frozenset(),
        modalities=frozenset({"text"}),
        languages=("en",),
        max_context=2048,
    )


class PIIGlinerSpanAdapter(GlinerSpanAdapter):
    """Multilingual GLiNER PII span graph."""

    name = "gliner_pii"
    capabilities = Capabilities(
        tasks=frozenset({"entities"}),
        architectures=frozenset({"span"}),
        decoders={"entities": frozenset({"span_grid"})},
        relation_input="text",
        record_modes=frozenset(),
        modalities=frozenset({"text"}),
        languages=("multi",),
        max_context=384,
    )


class NunerZeroAdapter(GlinerSpanAdapter):
    """NuNER Zero uses the same span graph with a token-wide max_width."""

    name = "nuner_zero"
    capabilities = Capabilities(
        tasks=frozenset({"entities"}),
        architectures=frozenset({"token", "marker"}),
        decoders={"entities": frozenset({"token", "span"})},
        relation_input="text",
        record_modes=frozenset(),
        modalities=frozenset({"text"}),
        languages=("en",),
        max_context=384,
    )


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


def _entity_from_words(
    source: str,
    words: list[_Word],
    start_word: int,
    end_word: int,
    label: str,
    score: float,
) -> Entity | None:
    if not (0 <= start_word < end_word <= len(words)):
        return None
    start = words[start_word].start
    end = min(words[end_word - 1].end, len(source))
    if start >= end:
        return None
    return Entity(text=source[start:end], label=label, start=start, end=end, score=score)


def _run_by_name(session: Any, feeds: dict[str, Any]) -> dict[str, Any]:
    names = [output.name for output in session.get_outputs()]
    values = session.run(None, feeds)
    return dict(zip(names, values, strict=False))


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


__all__ = ["BiomedGlinerSpanAdapter", "GlinerSpanAdapter", "NunerZeroAdapter", "PIIGlinerSpanAdapter"]

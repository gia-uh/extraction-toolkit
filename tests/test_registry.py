from __future__ import annotations

from extraction_toolkit import Extractor
from extraction_toolkit.adapters.fake import FakeAdapter
from extraction_toolkit.registry import ModelRegistry


def test_fixed_model_is_not_ready_until_warm():
    extractor = Extractor(adapter=FakeAdapter())
    registry = ModelRegistry(model=extractor)
    ready, detail = registry.is_ready()
    assert ready is False
    assert detail["loaded"] is False
    extractor.warmup()
    ready, detail = registry.is_ready()
    assert ready is True
    assert detail["loaded"] is True
    registry.close()

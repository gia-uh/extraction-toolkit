from __future__ import annotations

import asyncio

from extraction_toolkit.limits import ConcurrencyGate, RateLimiter
from extraction_toolkit.metrics import Metrics, metric_path


def test_rate_limiter():
    limiter = RateLimiter(rate=1, window=60)
    assert limiter.allow("a")[0] is True
    assert limiter.allow("a")[0] is False


def test_metrics_render():
    metrics = Metrics()
    metrics.inc("xtk_test_total", {"status": "ok"})
    metrics.observe("xtk_test_seconds", 0.1)
    text = metrics.render()
    assert "xtk_test_total" in text
    assert "xtk_test_seconds_bucket" in text


def test_metric_path():
    assert metric_path("/v1/models/demo") == "/v1/models/{id}"
    assert metric_path("/v1/extract") == "/v1/extract"


def test_concurrency_gate():
    async def run():
        gate = ConcurrencyGate(1)
        assert await gate.try_acquire() is True
        assert await gate.try_acquire() is False
        await gate.release()
        assert await gate.try_acquire() is True
        await gate.release()

    asyncio.run(run())

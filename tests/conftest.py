"""Shared fixtures: a fake adapter so the fast suite needs no model or runtime."""

from __future__ import annotations

import pytest

from extraction_toolkit import Extractor
from extraction_toolkit.adapters.fake import FakeAdapter


@pytest.fixture
def fake_adapter() -> FakeAdapter:
    return FakeAdapter()


@pytest.fixture
def fake_extractor(fake_adapter: FakeAdapter) -> Extractor:
    return Extractor(adapter=fake_adapter)


@pytest.fixture
def home(tmp_path):
    return tmp_path / "home"

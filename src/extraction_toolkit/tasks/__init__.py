"""Internal task frontends.

The facade chooses one or more of these based on the caller schema. They are not
part of the public API; they only translate a schema section into the adapter
method for that capability.
"""

from __future__ import annotations

from .entity_extraction import run as run_entities
from .record_extraction import run as run_records
from .relation_extraction import run as run_relations

__all__ = ["run_entities", "run_records", "run_relations"]

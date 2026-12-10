"""Record decoders.

``fields`` decoders turn schema fields into queries and assemble records in the
adapter; ``head`` decoders read a record head from the graph. Both consume the
same caller schema.
"""

from __future__ import annotations

from .gliformer_structuring import decode_structuring
from .gliner25_fields import assemble_records

__all__ = ["assemble_records", "decode_structuring"]

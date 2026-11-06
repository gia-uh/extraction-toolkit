"""Cold load and warmup timing."""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

from extraction_toolkit import Extractor


def measure(model: str, *, variant: str | None = None, home: str | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    extractor = Extractor(model, variant=variant, home=home)
    extractor.warmup()
    elapsed = (time.perf_counter() - started) * 1000.0
    info = extractor.model_info().to_dict()
    extractor.close()
    return {
        "model": model,
        "variant": variant,
        "load_ms": elapsed,
        "adapter": info.get("contract"),
        "files": info.get("variants", []),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--variant")
    parser.add_argument("--home")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = measure(args.model, variant=args.variant, home=args.home)
    print(json.dumps(report, indent=2) if args.json else report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

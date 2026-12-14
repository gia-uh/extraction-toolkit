#!/usr/bin/env bash
# End-to-end CLI examples for a machine with the catalog models cached.
#
#   xtk models download gliner2.1-multi --variant q4f16
#   ./examples/cli.sh
#
# The script never downloads a model implicitly.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
XTK="${XTK:-xtk}"
MODEL="${XTK_MODEL:-gliner2.1-multi}"
VARIANT="${XTK_VARIANT:-q4f16}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

if ! command -v "$XTK" >/dev/null 2>&1; then
  echo "xtk not found; run 'uv run xtk' or install the package" >&2
  exit 2
fi

echo "== variants =="
"$XTK" models variants "$MODEL"

echo "== verify =="
"$XTK" models verify "$MODEL" --variant "$VARIANT" --json

echo "== current selection =="
"$XTK" models current --json

echo "== entities =="
"$XTK" extract \
  --model "$MODEL" \
  --variant "$VARIANT" \
  --text "Steve Jobs founded Apple Inc. in Cupertino." \
  --schema "$ROOT/examples/schema-entities.yaml" \
  --json >"$TMP/entities.json"
python3 - "$TMP/entities.json" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1]))
print([(entity["text"], entity["label"]) for entity in payload["entities"]])
assert any(entity["label"] == "person" for entity in payload["entities"])
PY

echo "== relations =="
"$XTK" extract \
  --model gliner-relex-large \
  --text "Alice works at Acme in London." \
  --schema "$ROOT/examples/schema-relations.yaml" \
  --json >"$TMP/relations.json"
python3 - "$TMP/relations.json" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1]))
print([(relation["head"]["text"], relation["tail"]["text"], relation["label"])
       for relation in payload["relations"]])
assert any(relation["label"] == "works_for" for relation in payload["relations"])
PY

echo "== batch =="
"$XTK" extract-batch \
  --model "$MODEL" \
  --variant "$VARIANT" \
  --input "$ROOT/examples/batch.jsonl" \
  --schema "$ROOT/examples/schema-entities.yaml" \
  --json >"$TMP/batch.json"
python3 - "$TMP/batch.json" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1]))
assert len(payload["results"]) == 3
print("batch cases:", len(payload["results"]))
PY

echo "== records (optional; requires cached gliner2.5-multi) =="
if "$XTK" models list --json | python3 -c '
import json, sys
payload = json.load(sys.stdin)
model = next((item for item in payload["models"] if item["id"] == "gliner2.5-multi"), None)
raise SystemExit(0 if model and "fp32" in model.get("cached_variants", []) else 1)
'; then
  "$XTK" extract \
    --model gliner2.5-multi \
    --variant fp32 \
    --text "Alice works at Acme; email alice@acme.com." \
    --schema "$ROOT/examples/schema-records.yaml" \
    --json >"$TMP/records.json"
  python3 - "$TMP/records.json" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1]))
print("records:", len(payload["records"]))
assert payload["records"]
PY
else
  echo "gliner2.5-multi not cached; skipping records example"
fi

echo "ok"

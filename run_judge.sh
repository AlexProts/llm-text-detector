#!/bin/bash
set -euo pipefail

model_path=$(.venv/bin/python - <<'PY'
from pathlib import Path
import json

root = Path("artifacts/ollama-models")
manifest = json.loads((root / "manifests/registry.ollama.ai/library/llama3.2/1b").read_text())
layer, = (x for x in manifest["layers"] if x["mediaType"] == "application/vnd.ollama.image.model")
print(root / "blobs" / layer["digest"].replace(":", "-"))
PY
)
llama-server -m "$model_path" --port 11486 --host 127.0.0.1 -c 8192 -np 8 -b 1024 -ngl 99 > artifacts/judge-server.log 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT
for attempt in {1..120}; do
    if curl -fsS http://127.0.0.1:11486/health >/dev/null 2>&1; then
        break
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
        tail -20 artifacts/judge-server.log
        exit 1
    fi
    sleep 1
done
.venv/bin/python judge_full.py "$@"

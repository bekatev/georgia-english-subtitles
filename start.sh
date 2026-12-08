#!/bin/zsh
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
  .venv/bin/pip install -r requirements-mac.txt
fi
export HF_HOME="$PWD/data/hf"
export HF_HUB_CACHE="$PWD/data/hf/hub"
export TOKENIZERS_PARALLELISM=false
URL="http://127.0.0.1:8765"
if curl -sf "$URL/api/health" >/dev/null 2>&1; then
  open "$URL"
  echo "Georgia English Subtitles is already running at $URL"
  exit 0
fi
(sleep 0.7 && open "$URL") &
exec .venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port 8765

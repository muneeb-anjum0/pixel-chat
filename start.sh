#!/usr/bin/env bash
cd "$(dirname "$0")"

if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
elif [ -x "venv/bin/python" ]; then
  PY="venv/bin/python"
else
  PY="python3"
fi

echo "Using Python: $PY"
(sleep 1 && xdg-open "http://127.0.0.1:3000" >/dev/null 2>&1 &)
exec "$PY" server.py

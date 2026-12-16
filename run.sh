#!/usr/bin/env bash
# Launch Bad Apple (self-rewriting terminal) using the project's virtual environment.
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "No .venv found. Create it with:  python3.13 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt" >&2
  exit 1
fi
exec .venv/bin/python main.py "$@"

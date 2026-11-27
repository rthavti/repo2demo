#!/usr/bin/env bash
# One-command local start (macOS / Linux): creates a virtualenv, installs repo2demo,
# tries to add the natural Piper voice, checks ffmpeg, then opens the web app.
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8765}"
PY="${PYTHON:-python3}"

if ! command -v "$PY" >/dev/null 2>&1; then
  echo "Python 3.11+ is required (https://www.python.org/downloads/)"; exit 1
fi
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' || {
  echo "Python 3.11+ is required, found $("$PY" --version)"; exit 1; }

if [ ! -d .venv ]; then
  echo "• Creating virtual environment (.venv)"
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --quiet --upgrade pip
echo "• Installing repo2demo"
python -m pip install --quiet -e .
if ! python -c "import piper" >/dev/null 2>&1; then
  echo "• Installing the Piper neural voice (optional)"
  python -m pip install --quiet "piper-tts>=1.2" || echo "  (Piper unavailable on this platform; falling back to system voices)"
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo
  echo "⚠  ffmpeg not found — slides and docs will work, but the video needs it:"
  echo "     macOS:  brew install ffmpeg      Ubuntu/Debian:  sudo apt install ffmpeg"
  echo
fi

repo2demo doctor || true
URL="http://127.0.0.1:${PORT}"
( sleep 2; (command -v open >/dev/null && open "$URL") || (command -v xdg-open >/dev/null && xdg-open "$URL") || true ) >/dev/null 2>&1 &
exec repo2demo serve --port "$PORT"

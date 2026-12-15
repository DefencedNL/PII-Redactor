#!/usr/bin/env bash
# Point the running redactor at a different model and restart it to pick that up.
# Training only ever saves a checkpoint (see the Trainer page); it never goes live on its own.
#
# Usage:
#   ./reload_model.sh trained_models/20261211_143000/best   # a checkpoint trained here
#   ./reload_model.sh fastino/gliner2-privacy-filter-PII-multi   # back to the stock model
#
# For docker compose: writes MODEL_ID to .env (which compose.yaml reads) and restarts the
# container. Without docker compose (e.g. the local .venv run from the README), this only
# prints the equivalent command -- restarting a plain `python app.py` isn't something a
# script can do safely from the outside.
set -euo pipefail
cd "$(dirname "$0")"

if [ $# -ne 1 ]; then
  echo "Usage: $0 <path-to-checkpoint-or-model-id>" >&2
  exit 1
fi
CHECKPOINT="$1"

if [[ "$CHECKPOINT" == trained_models/* ]]; then
  if [ ! -e "$CHECKPOINT" ]; then
    echo "No such path: $CHECKPOINT (relative to $(pwd))" >&2
    exit 1
  fi
  # the container sees this bind mount at /config/trained_models, not ./trained_models
  CONTAINER_VALUE="/config/trained_models/${CHECKPOINT#trained_models/}"
else
  # a model id (e.g. fastino/gliner2-privacy-filter-PII-multi) or an already-container-style
  # path (e.g. /config/trained_models/...), passed through unchanged
  CONTAINER_VALUE="$CHECKPOINT"
fi

touch .env
grep -v '^MODEL_ID=' .env > .env.tmp || true
echo "MODEL_ID=$CONTAINER_VALUE" >> .env.tmp
mv .env.tmp .env

if command -v docker >/dev/null && docker compose ps --status running 2>/dev/null | grep -q .; then
  echo "Restarting the container with MODEL_ID=$CONTAINER_VALUE ..."
  docker compose -f compose.yaml -f compose.gpu.yaml up -d
  echo "Done. Check it loaded with: docker compose logs -f redactor"
else
  echo "Wrote MODEL_ID=$CONTAINER_VALUE to .env for next time you run docker compose up -d."
  echo "Not running under docker compose right now. Running app.py directly instead? Restart it with:"
  echo "  MODEL_ID=$CHECKPOINT python app.py"
fi

#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/../heterogeneous-ai-metadata-backup-$(date +%Y%m%d-%H%M%S).tar.gz}"
cd "$ROOT"
# Metadata/source backup only. Large ignored data/checkpoints and local secrets
# require separate storage policy and must never enter this archive implicitly.
tar --exclude='.git' --exclude='.env' --exclude='.env.*' \
    --exclude='*/.env' --exclude='*/.env.*' --exclude='.venv' \
    --exclude='*/.venv' --exclude='.serena' --exclude='*/.serena' \
    --exclude='.codegraph' --exclude='*/.codegraph' \
    --exclude='__pycache__' --exclude='*/__pycache__' \
    --exclude='.pytest_cache' --exclude='.ruff_cache' \
    --exclude='data/raw' --exclude='data/interim' --exclude='data/processed' \
    --exclude='data/benchmarks' --exclude='data/multimodal' \
    --exclude='artifacts/checkpoints' --exclude='artifacts/wtable' \
    --exclude='artifacts/routers' --exclude='artifacts/calibration' \
    --exclude='artifacts/ablations' --exclude='artifacts/environment' \
    --exclude='artifacts/mlflow' --exclude='artifacts/*/*' \
    --exclude='mlruns' \
    --exclude='*.pem' --exclude='*.key' \
    --exclude='*credentials*.json' --exclude='*service-account*.json' \
    --exclude='*client_secret*.json' \
    --exclude='*.db' --exclude='*.sqlite*' --exclude='*.log' \
    -czf "$OUT" .
echo "$OUT"

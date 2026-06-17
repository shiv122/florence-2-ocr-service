#!/usr/bin/env bash
# Run the Florence-2 OCR service. Single process: uvicorn serves the FastAPI
# app; the model loads in a background warmup (see app/main.py) so /health is
# reachable immediately and reports readiness (loading -> ok).
set -euo pipefail
export PYTHONUNBUFFERED=1

echo "[entrypoint] starting Florence-2 OCR API on :${PORT:-8080}..."
exec python -m uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8080}"

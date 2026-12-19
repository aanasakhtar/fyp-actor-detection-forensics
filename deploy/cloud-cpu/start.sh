#!/usr/bin/env bash
# Container entry point for the CPU cloud image.
set -euo pipefail
cd /app

# A public host must not serve actor photos, evidence frames or uploads without a sign-in.
if [[ -z "${FYP_ACCESS_PASSWORD:-}" && "${FYP_ALLOW_NO_PASSWORD:-0}" != "1" ]]; then
  echo "Refusing to start: set FYP_ACCESS_PASSWORD (12+ characters) as a secret on the host." >&2
  echo "For a private test only, FYP_ALLOW_NO_PASSWORD=1 starts it without a login." >&2
  exit 1
fi

mkdir -p "${FYP_DATA_DIR:-/home/user/data}"
# Cloud Run sets PORT (8080); a Hugging Face Space uses app_port from its README (also 8080 here).
exec uvicorn prototype.backend.app:app --host 0.0.0.0 --port "${PORT:-8080}" \
  --proxy-headers --forwarded-allow-ips='*' --timeout-keep-alive 75

#!/usr/bin/env bash
# Starts the prototype server inside a GitHub Codespace and makes port 8080 public.
# Runs on every codespace start (postStartCommand); safe to run again by hand:
#   bash deploy/codespaces/start.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
REPO="$PWD"
export PYTHONPATH="$REPO:$REPO/src"
export HF_HUB_DISABLE_XET=1
DATA="${FYP_DATA_DIR:-$REPO/prototype/data}"
mkdir -p "$DATA"
chmod 700 "$DATA"

# Paste-a-link: yt-dlp needs a current release, its EJS add-on and a JavaScript runtime (Deno) for YouTube.
if [[ ! -x "$HOME/.deno/bin/deno" ]] && ! command -v deno >/dev/null 2>&1; then
  echo "Installing Deno for yt-dlp..."
  python3 - <<'PY' || echo "Deno install failed; YouTube links may not work."
import io, os, urllib.request, zipfile
url = "https://github.com/denoland/deno/releases/latest/download/deno-x86_64-unknown-linux-gnu.zip"
d = os.path.expanduser("~/.deno/bin")
os.makedirs(d, exist_ok=True)
zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url, timeout=300).read())).extract("deno", d)
os.chmod(os.path.join(d, "deno"), 0o755)
PY
fi
export PATH="$HOME/.deno/bin:$HOME/.local/bin:$PATH"
pip install --user -q --disable-pip-version-check -U "yt-dlp[default]" || echo "Could not update yt-dlp."

# Access password and GPU worker token: Codespaces secrets win; otherwise generate once and keep in the data folder.
secret() {  # name, file, length
  local name="$1" file="$DATA/$2"
  if [[ -n "${!name:-}" ]]; then return; fi
  if [[ ! -s "$file" ]]; then
    python3 -c "import secrets; print(secrets.token_urlsafe($3), end='')" > "$file"
    chmod 600 "$file"
  fi
  export "$name=$(cat "$file")"
}
secret FYP_ACCESS_PASSWORD .access-password 12
secret FYP_WORKER_TOKEN .worker-token 32

# Restart the server if it is already running.
if [[ -f "$DATA/server.pid" ]] && kill -0 "$(cat "$DATA/server.pid")" 2>/dev/null; then
  kill "$(cat "$DATA/server.pid")" && sleep 2
fi
nohup uvicorn prototype.backend.app:app --host 0.0.0.0 --port 8080 --proxy-headers --forwarded-allow-ips='*' \
  > "$DATA/server.log" 2>&1 < /dev/null &
echo $! > "$DATA/server.pid"

for _ in $(seq 60); do
  python3 -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8080/api/auth/status', timeout=3)" 2>/dev/null && break
  sleep 2
done

URL="http://127.0.0.1:8080"
if [[ -n "${CODESPACE_NAME:-}" ]]; then
  URL="https://${CODESPACE_NAME}-8080.${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN:-app.github.dev}"
  public=no
  for _ in 1 2 3 4 5 6; do
    if gh codespace ports visibility 8080:public -c "$CODESPACE_NAME" >/dev/null 2>&1; then public=yes; break; fi
    sleep 5
  done
fi

cat > "$DATA/ACCESS.txt" <<TXT
Likeness prototype in this codespace
  Public link:      $URL
  Access password:  $FYP_ACCESS_PASSWORD
  GPU worker token: $FYP_WORKER_TOKEN
  Server log:       $DATA/server.log
TXT
chmod 600 "$DATA/ACCESS.txt"
cat "$DATA/ACCESS.txt"
if [[ "${public:-}" == "no" ]]; then
  echo "Could not make port 8080 public automatically. In the Ports tab, right-click 8080 > Port Visibility > Public."
fi

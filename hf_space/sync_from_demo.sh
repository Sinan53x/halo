#!/usr/bin/env bash
# Build demo-app/ and copy its static bundle into hf_space/dist/ for a one-command Hugging Face Space upload.
#
# What it does:
#   1. Builds demo-app/ (npm ci only if node_modules is missing, then npm run build).
#   2. Refuses to continue if the bundle contains anything that looks like an API key.
#   3. Replaces hf_space/dist/ with a clean copy of demo-app/dist/ (no stale files).
#   4. Prints the upload command. It does NOT upload or push anything.
#
# Usage (from anywhere):   bash hf_space/sync_from_demo.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
DEMO="$REPO/demo-app"
SRC="$DEMO/dist"
DEST="$HERE/dist"

log() { printf '[sync_from_demo] %s\n' "$*"; }
die() { printf '[sync_from_demo] ERROR: %s\n' "$*" >&2; exit 1; }

command -v npm >/dev/null 2>&1 || die "npm not found; install Node.js to build demo-app/."
[[ -f "$DEMO/package.json" ]] || die "demo-app/package.json not found at $DEMO."

# 1. Build -------------------------------------------------------------------------------------------------------
if [[ ! -d "$DEMO/node_modules" ]]; then
  log "installing demo-app dependencies (npm ci)"
  (cd "$DEMO" && npm ci)
fi
log "building demo-app"
(cd "$DEMO" && npm run build)
[[ -f "$SRC/index.html" ]] || die "build did not produce $SRC/index.html"

# 2. Secret scan: names of matching files only, never the matched text --------------------------------------------
# Patterns: OpenRouter keys (sk-or-v1-...), OpenAI-style keys (sk-...), Hugging Face tokens (hf_...),
# White Circle keys (wc-...), and long values assigned to an API_KEY / TOKEN / SECRET name.
SECRET_RE='sk-or-v1-[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{32,}|hf_[A-Za-z0-9]{30,}|wc-[A-Za-z0-9]{24,}|(API_KEY|TOKEN|SECRET)[=:][A-Za-z0-9_-]{24,}'
LEAKS="$(grep -RIlE "$SECRET_RE" "$SRC" || true)"
if [[ -n "$LEAKS" ]]; then
  printf '%s\n' "$LEAKS" | sed 's/^/[sync_from_demo]   possible secret in: /' >&2
  die "refusing to copy a bundle that contains secret-like strings. Remove them from demo-app/ and rebuild."
fi
log "secret scan clean"

# 3. Copy --------------------------------------------------------------------------------------------------------
mkdir -p "$DEST"
if command -v rsync >/dev/null 2>&1; then
  rsync -a --delete --exclude '.DS_Store' --exclude '*.map' "$SRC/" "$DEST/"
else
  rm -rf "$DEST"
  mkdir -p "$DEST"
  cp -R "$SRC/." "$DEST/"
  find "$DEST" \( -name '.DS_Store' -o -name '*.map' \) -delete
fi

FILES="$(find "$DEST" -type f | wc -l | tr -d ' ')"
SIZE="$(du -sh "$DEST" | cut -f1)"
log "copied $FILES files ($SIZE) to hf_space/dist/"
[[ -f "$DEST/index.html" ]] || die "hf_space/dist/index.html missing after copy."

# 4. Upload hint (not executed) -----------------------------------------------------------------------------------
cat <<EOF

[sync_from_demo] Ready. To publish to a Hugging Face Space (run this yourself; nothing was pushed):

    hf upload <HF_NAMESPACE>/comicloc-agent "$HERE" . --repo-type space

Replace <HF_NAMESPACE> with your Hugging Face user or org. Create the Space first (sdk: static) if it does not exist.
EOF

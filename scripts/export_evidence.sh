#!/usr/bin/env bash
# Export runtime evidence from the running `app` container into the repository:
#   evidence/runtime_export/<UTC timestamp>/{evidence,models}/ + SHA256SUMS
# Copies the jsonl logs, a consistent SQLite backup of state.db, raw snapshots and model
# metadata (current.json, */meta.json, small artifacts). Files > 5 MB are skipped.
# Never copies .env or anything secret-looking; Slack webhook URLs are redacted defensively.
set -euo pipefail

COMPOSE=${COMPOSE:-docker compose}
MAX_BYTES=${MAX_BYTES:-5242880}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT="$ROOT/evidence/runtime_export/$STAMP"

cd "$ROOT"
if ! $COMPOSE ps --status running --services 2>/dev/null | grep -qx app; then
  echo "error: the app service is not running (start it with 'make up')" >&2
  exit 1
fi

mkdir -p "$OUT"
echo "exporting to $OUT"

# 1. Consistent SQLite snapshot (state.db runs in WAL mode; copying the raw file could miss data).
$COMPOSE exec -T app python - <<'PY'
import os, sqlite3
src = os.path.join(os.environ.get("EVIDENCE_PATH", "/evidence"), "state.db")
dst = "/tmp/nvda_state_export.db"
if os.path.exists(dst):
    os.remove(dst)
if os.path.exists(src):
    s = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    d = sqlite3.connect(dst)
    s.backup(d)
    d.close(); s.close()
PY

# 2. Copy the volumes out of the container.
$COMPOSE cp app:/evidence "$OUT/evidence" >/dev/null
$COMPOSE cp app:/models "$OUT/models" >/dev/null
rm -f "$OUT"/evidence/state.db "$OUT"/evidence/state.db-wal "$OUT"/evidence/state.db-shm
if $COMPOSE exec -T app test -f /tmp/nvda_state_export.db; then
  $COMPOSE cp app:/tmp/nvda_state_export.db "$OUT/evidence/state.db" >/dev/null
  $COMPOSE exec -T app rm -f /tmp/nvda_state_export.db
fi

# 3. Drop secrets-looking files and large binaries.
find "$OUT" -type f \( -name '.env' -o -name '.env.*' -o -name '*.pem' -o -name '*.key' \
  -o -name 'slack_url' -o -iname '*secret*' -o -iname '*credential*' \) -print -delete
find "$OUT" -type f -size +"${MAX_BYTES}"c -print -delete | sed 's/^/skipped (>5MB): /'

# 4. Redact Slack webhook URLs in text files (defence in depth; none are expected).
{ grep -rlIE 'hooks\.slack\.com/services/' "$OUT" 2>/dev/null || true; } | while read -r f; do
  sed -i -E 's#https?://hooks\.slack\.com/services/[A-Za-z0-9/_-]+#https://hooks.slack.com/services/REDACTED#g' "$f"
  echo "redacted Slack webhook in ${f#$OUT/}"
done

# 5. Checksums.
(cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
echo "done: $(wc -l < "$OUT/SHA256SUMS") files, checksums in ${OUT#$ROOT/}/SHA256SUMS"

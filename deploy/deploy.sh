#!/usr/bin/env bash
# Idempotent deploy/update script for the VPS (OP-02).
#
# Builds the public frontend, syncs backend dependencies using system Python 3.12,
# seeds the live diary on initial bootstrap (or explicit RESEED=1) using this week's
# Monday in Europe/Madrid without touching the fixed eval anchor or orphaning active
# public review links, installs/reloads systemd units and Caddy, and runs post-deploy
# health and isolation checks.
#
# Usage:
#   SITE_DOMAIN=demo.example.com ./deploy/deploy.sh
#   RESEED=1 SITE_DOMAIN=demo.example.com ./deploy/deploy.sh
#   ./deploy/deploy.sh --print-anchor [ISO_TIMESTAMP]
#   ./deploy/deploy.sh --check-env [/path/to/clinic.env]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${APP_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
APP_USER="${APP_USER:-clinic}"
ENV_FILE="${ENV_FILE:-/etc/clinic-voice/clinic.env}"
CADDY_ENV_FILE="${CADDY_ENV_FILE:-/etc/caddy/clinic-voice.env}"
SITE_DOMAIN="${SITE_DOMAIN:-}"
SKIP_SYSTEMD="${SKIP_SYSTEMD:-0}"
RESEED="${RESEED:-0}"
FORCE_RESEED="${FORCE_RESEED:-0}"
HEALTH_TIMEOUT_SECS="${HEALTH_TIMEOUT_SECS:-90}"

print_anchor() {
	local ref_ts="${1:-}"
	python3 - "$ref_ts" <<'PY'
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import sys

tz = ZoneInfo("Europe/Madrid")
raw = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else ""
if raw:
    parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise SystemExit("timestamp must include timezone offset or Z")
    now = parsed.astimezone(tz)
else:
    now = datetime.now(tz)
monday = now.date() - timedelta(days=now.date().weekday())
print(monday.isoformat())
PY
}

run_as_app() {
	if [[ "$(id -un)" == "$APP_USER" ]]; then
		"$@"
	else
		sudo -u "$APP_USER" -H -- "$@"
	fi
}

run_root() {
	if [[ "$(id -u)" -eq 0 ]]; then
		"$@"
	else
		sudo "$@"
	fi
}

validate_env_file() {
	local env_path="${1:-$ENV_FILE}"
	local runner=()
	if [[ -r "$env_path" ]]; then
		runner=(python3)
	elif run_as_app test -r "$env_path" 2>/dev/null; then
		runner=(run_as_app python3)
	else
		echo "ERROR: Environment file missing or unreadable: $env_path" >&2
		exit 1
	fi

	"${runner[@]}" - "$env_path" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
values: dict[str, str] = {}
for raw_line in path.read_text(encoding="utf-8").splitlines():
    line = raw_line.strip()
    if not line or line.startswith("#") or "=" not in line:
        continue
    key, val = line.split("=", 1)
    key = key.strip()
    val = val.strip().strip('"').strip("'")
    values[key] = val

errors: list[str] = []
if values.get("CLIPS_VOICE_SET"):
    errors.append("CLIPS_VOICE_SET must be unset in production (contracts §6.1)")
if values.get("VOICE") == "none":
    errors.append("VOICE=none is for plumbing tests only and must not run in production (contracts §3.2)")
if values.get("TURNSTILE_DISABLED") == "1":
    errors.append("TURNSTILE_DISABLED must not be 1 in production")
if not values.get("TURNSTILE_SITE_KEY") or not values.get("TURNSTILE_SECRET_KEY"):
    errors.append("TURNSTILE_SITE_KEY and TURNSTILE_SECRET_KEY must be set in production")
daily = values.get("CALLS_PER_VISITOR_PER_DAY", "5")
try:
    if int(daily) <= 0:
        errors.append("CALLS_PER_VISITOR_PER_DAY must be positive in production")
except ValueError:
    errors.append("CALLS_PER_VISITOR_PER_DAY must be a positive integer")
host = values.get("HOST", "127.0.0.1")
if host not in ("127.0.0.1", "::1", "localhost"):
    errors.append("HOST should be loopback (127.0.0.1) behind Caddy")
port = values.get("PORT", "7860")
if port != "7860":
    errors.append("PORT must be 7860 to match Caddyfile and systemd")
console_port = values.get("CONSOLE_PORT", "7861")
if console_port != "7861":
    errors.append("CONSOLE_PORT must be 7861 to match systemd isolation checks")
proxies = {p.strip() for p in values.get("TRUSTED_PROXIES", "127.0.0.1,::1").split(",") if p.strip()}
if "127.0.0.1" not in proxies:
    errors.append("TRUSTED_PROXIES must include 127.0.0.1 so Caddy X-Forwarded-For works")

if errors:
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    raise SystemExit(1)
PY
}

resolve_site_domain() {
	if [[ -z "$SITE_DOMAIN" && -r "$CADDY_ENV_FILE" ]]; then
		SITE_DOMAIN="$(
			python3 - "$CADDY_ENV_FILE" <<'PY'
from pathlib import Path
import sys
for raw in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    line = raw.strip()
    if line.startswith("SITE_DOMAIN="):
        print(line.split("=", 1)[1].strip().strip('"').strip("'"))
        break
PY
		)"
	fi
	if [[ "$SKIP_SYSTEMD" != "1" && -z "$SITE_DOMAIN" ]]; then
		echo "ERROR: SITE_DOMAIN must be set (or present in $CADDY_ENV_FILE) before configuring Caddy" >&2
		exit 1
	fi
}

seed_or_preserve_db() {
	local anchor="$1"
	local db_path="$APP_DIR/data/clinic.db"

	if ! run_as_app test -f "$db_path"; then
		echo "==> Initial bootstrap: seeding live clinic diary with ANCHOR=$anchor"
		run_as_app make -C "$APP_DIR/backend" seed "ANCHOR=$anchor"
		return 0
	fi

	if [[ "$RESEED" != "1" ]]; then
		echo "==> Existing $db_path preserved to protect active /r/<token> review links and WAL state."
		echo "    (Nightly timer runs 'make reset-demo'; pass RESEED=1 to stop services and reseed to ANCHOR=$anchor.)"
		return 0
	fi

	count_active_review_links() {
		run_as_app "$APP_DIR/backend/.venv/bin/python" - "$db_path" <<'PY'
import sqlite3, sys
from datetime import UTC, datetime
conn = sqlite3.connect(sys.argv[1])
try:
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    row = conn.execute("SELECT COUNT(*) FROM review_links WHERE expires_utc > ?", (now,)).fetchone()
    print(row[0] if row else 0)
finally:
    conn.close()
PY
	}

	echo "==> Purging expired public calls before reseed"
	run_as_app env PYTHONPATH="$APP_DIR/backend" \
		"$APP_DIR/backend/.venv/bin/python" -m scripts.purge_expired

	# Check active links BEFORE stopping live services so a safety refusal causes zero downtime.
	local active_links
	active_links="$(count_active_review_links)"
	if [[ "$active_links" -gt 0 && "$FORCE_RESEED" != "1" ]]; then
		echo "ERROR: Refusing RESEED=1 while $active_links non-expired review_links exist." >&2
		echo "       Rebuilding clinic.db would break active /r/<token> links and orphan public recordings (D10 / §11)." >&2
		echo "       Wait until expiry, or re-run with RESEED=1 FORCE_RESEED=1 to purge active public call files before reseeding." >&2
		exit 1
	fi

	# Stop live services before unlinking SQLite WAL files.
	if [[ "$SKIP_SYSTEMD" != "1" ]]; then
		echo "==> Stopping clinic services before reseeding $db_path"
		run_root systemctl stop clinic-call-server.service clinic-console-api.service || true
	fi

	# Re-check after stop in case a public call started during the window above.
	active_links="$(count_active_review_links)"
	if [[ "$active_links" -gt 0 && "$FORCE_RESEED" != "1" ]]; then
		if [[ "$SKIP_SYSTEMD" != "1" ]]; then
			run_root systemctl start clinic-call-server.service clinic-console-api.service || true
		fi
		echo "ERROR: New public review link appeared before stop; services restarted and reseed aborted." >&2
		exit 1
	fi

	if [[ "$FORCE_RESEED" == "1" ]]; then
		echo "==> FORCE_RESEED=1: removing public call files referenced by review_links so none are orphaned"
		run_as_app "$APP_DIR/backend/.venv/bin/python" - "$db_path" "$APP_DIR" <<'PY'
import sqlite3, sys
from pathlib import Path

db_path, app_dir = Path(sys.argv[1]), Path(sys.argv[2])
conn = sqlite3.connect(db_path)
try:
    cids = [r[0] for r in conn.execute("SELECT call_id FROM review_links").fetchall()]
finally:
    conn.close()

for cid in cids:
    for path in (
        app_dir / "data" / "calls" / f"{cid}.jsonl",
        app_dir / "recordings" / f"{cid}.wav",
        app_dir / "recordings" / f"{cid}.timing.json",
    ):
        path.unlink(missing_ok=True)
PY
	fi

	echo "==> Reseeding live clinic diary for this week's Monday in Europe/Madrid: ANCHOR=$anchor"
	run_as_app make -C "$APP_DIR/backend" seed "ANCHOR=$anchor"
}

wait_for_health() {
	local url="$1"
	local label="$2"
	local attempts="${3:-30}"
	local body=""
	for ((i = 1; i <= attempts; i++)); do
		if body="$(curl --silent --show-error --fail --max-time 3 "$url" 2>/dev/null)"; then
			if python3 -c 'import json, sys; d = json.loads(sys.argv[1]); assert d.get("ok") is True' "$body" 2>/dev/null; then
				echo "OK: $label ($url)"
				printf '%s\n' "$body"
				return 0
			fi
		fi
		sleep 1
	done
	echo "ERROR: $label failed health check at $url" >&2
	return 1
}

verify_post_deploy() {
	local call_health
	call_health="$(wait_for_health "http://127.0.0.1:7860/health" "call server (loopback)" "$HEALTH_TIMEOUT_SECS" | tail -n 1)"
	python3 - "$call_health" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
if data.get("turnstile") != "on":
    raise SystemExit("ERROR: call server reports turnstile != on")
if data.get("daily_limit") != "on":
    raise SystemExit("ERROR: call server reports daily_limit != on")
PY

	wait_for_health "http://127.0.0.1:7861/health" "console API (loopback)" 15 >/dev/null

	# Confirm the console API listens strictly on loopback, never on 0.0.0.0 or [::].
	if command -v ss >/dev/null 2>&1; then
		local listeners
		listeners="$(ss -ltnH '( sport = :7861 )')"
		if [[ -z "$listeners" ]]; then
			echo "ERROR: console API is not listening on :7861" >&2
			exit 1
		fi
		if grep -Eq '(0\.0\.0\.0:7861|\*:7861|\[::\]:7861)' <<<"$listeners"; then
			echo "ERROR: console API is bound to a non-loopback address!" >&2
			echo "$listeners" >&2
			exit 1
		fi
		echo "OK: console API socket is strictly bound to loopback"
	fi

	if [[ -n "$SITE_DOMAIN" ]]; then
		local public_base="https://${SITE_DOMAIN}"
		wait_for_health "${public_base}/health" "public HTTPS /health" 15 >/dev/null

		local root_code
		root_code="$(curl --silent --output /dev/null --write-out '%{http_code}' --max-time 5 "${public_base}/")"
		if [[ "$root_code" != "200" ]]; then
			echo "ERROR: public frontend ${public_base}/ returned HTTP $root_code" >&2
			exit 1
		fi
		echo "OK: public frontend ${public_base}/ returned HTTP 200"

		# Confirm private console API paths and dev static page are NOT exposed through Caddy.
		for blocked_path in /api/calls /api/overview /api/appointments /static/call.html; do
			local code
			code="$(curl --silent --output /dev/null --write-out '%{http_code}' --max-time 5 "${public_base}${blocked_path}")"
			if [[ "$code" != "404" ]]; then
				echo "ERROR: blocked path ${blocked_path} returned HTTP ${code} (expected 404)" >&2
				exit 1
			fi
		done
		echo "OK: private console routes and dev static routes return HTTP 404 publicly"

		# Confirm port 7861 is unreachable on the public host.
		if curl --silent --output /dev/null --max-time 3 "http://${SITE_DOMAIN}:7861/health" 2>/dev/null \
			|| curl --silent --output /dev/null --max-time 3 "https://${SITE_DOMAIN}:7861/health" 2>/dev/null; then
			echo "ERROR: console API port 7861 is reachable externally on ${SITE_DOMAIN}!" >&2
			exit 1
		fi
		echo "OK: console API port 7861 is not reachable externally on ${SITE_DOMAIN}"
	fi
}

main() {
	if [[ "${1:-}" == "--print-anchor" ]]; then
		print_anchor "${2:-}"
		exit 0
	fi

	if [[ "${1:-}" == "--check-env" ]]; then
		validate_env_file "${2:-$ENV_FILE}"
		exit 0
	fi

	if [[ "$SKIP_SYSTEMD" != "1" && "$APP_DIR" != "/opt/clinic-voice" ]]; then
		echo "ERROR: systemd units expect APP_DIR=/opt/clinic-voice (got $APP_DIR)" >&2
		exit 1
	fi

	if [[ -e "$APP_DIR/.env" ]]; then
		echo "ERROR: Remove $APP_DIR/.env in production; use $ENV_FILE so load_dotenv cannot inject dev flags" >&2
		exit 1
	fi

	resolve_site_domain

	echo "==> Validating production environment ($ENV_FILE)"
	validate_env_file "$ENV_FILE"

	echo "==> Ensuring private data/recordings directories (0700) and readable app root (0755)"
	run_as_app chmod 0755 "$APP_DIR" "$APP_DIR/frontend"
	run_as_app mkdir -p "$APP_DIR/data/calls" "$APP_DIR/recordings"
	run_as_app chmod 0700 "$APP_DIR/data" "$APP_DIR/data/calls" "$APP_DIR/recordings"

	echo "==> Building public frontend (pnpm install --frozen-lockfile && pnpm build)"
	run_as_app pnpm --dir "$APP_DIR/frontend" install --frozen-lockfile
	run_as_app pnpm --dir "$APP_DIR/frontend" build
	run_as_app chmod -R a+rX "$APP_DIR/frontend/dist"

	echo "==> Syncing backend dependencies with system Python (uv sync --locked)"
	run_as_app env UV_PYTHON_PREFERENCE=only-system uv --directory "$APP_DIR/backend" sync --locked

	local anchor
	anchor="$(print_anchor)"
	seed_or_preserve_db "$anchor"

	if [[ "$SKIP_SYSTEMD" != "1" ]]; then
		echo "==> Installing systemd unit and timer files"
		for unit in "$APP_DIR"/deploy/systemd/*; do
			run_root install -m 0644 "$unit" "/etc/systemd/system/$(basename "$unit")"
		done
		run_root systemctl daemon-reload

		echo "==> Installing and validating Caddyfile"
		run_root install -m 0644 "$APP_DIR/deploy/Caddyfile" /etc/caddy/Caddyfile
		run_root install -d -m 0755 /etc/caddy
		printf 'SITE_DOMAIN=%s\nSITE_ROOT=%s/frontend/dist\n' "$SITE_DOMAIN" "$APP_DIR" \
			| run_root tee "$CADDY_ENV_FILE" >/dev/null
		run_root chmod 0644 "$CADDY_ENV_FILE"
		run_root env SITE_DOMAIN="$SITE_DOMAIN" SITE_ROOT="$APP_DIR/frontend/dist" \
			caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile

		echo "==> Enabling timers and restarting services"
		run_root systemctl enable --now clinic-reset-demo.timer clinic-purge-expired.timer
		run_root systemctl enable clinic-call-server.service clinic-console-api.service
		run_root systemctl restart clinic-call-server.service clinic-console-api.service
		run_root systemctl reload-or-restart caddy.service
	fi

	echo "==> Running post-deploy checks"
	verify_post_deploy
	echo "==> Deploy complete (ANCHOR=$anchor)"
}

main "$@"

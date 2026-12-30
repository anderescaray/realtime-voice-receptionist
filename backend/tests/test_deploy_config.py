"""Offline validation of OP-02 VPS deployment config, systemd units, Caddyfile, and workflow."""

from __future__ import annotations

import configparser
import re
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_DIR = REPO_ROOT / "deploy"
SYSTEMD_DIR = DEPLOY_DIR / "systemd"
CADDYFILE = DEPLOY_DIR / "Caddyfile"
DEPLOY_SH = DEPLOY_DIR / "deploy.sh"
DEPLOY_README = DEPLOY_DIR / "README.md"
DEPLOY_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "deploy.yml"


def _read_unit(name: str) -> configparser.ConfigParser:
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.optionxform = str  # preserve systemd key casing
    text = (SYSTEMD_DIR / name).read_text(encoding="utf-8")
    parser.read_string(text)
    return parser


def _strip_caddy_comments(text: str) -> str:
    return "\n".join(line.split("#", 1)[0] for line in text.splitlines())


def test_caddyfile_structure_and_public_allowlist():
    raw = CADDYFILE.read_text(encoding="utf-8")
    code = _strip_caddy_comments(raw)

    # Balanced braces and domain env var for automatic HTTPS.
    assert code.count("{") > 0 and code.count("{") == code.count("}")
    assert "{$SITE_DOMAIN}" in code
    assert "file_server" in code
    assert "frontend/dist" in code

    # Allowlisted public call-server routes proxied strictly to 127.0.0.1:7860.
    for route in ("/api/offer", "/api/call-config", "/api/heard", "/api/review-link", "/health"):
        assert route in code, f"missing public route {route} in Caddyfile"
    assert "/r/*" in code
    assert "log_skip @review" in code

    # Every reverse_proxy target must be 127.0.0.1:7860 (never 7861 or 0.0.0.0).
    targets = re.findall(r"reverse_proxy\s+([^\s{]+)", code)
    assert targets and set(targets) == {"127.0.0.1:7860"}

    # Console API port and private endpoints must never appear in active Caddy config.
    assert "7861" not in raw
    for private_path in ("/api/calls", "/api/appointments", "/api/overview"):
        assert private_path not in code

    # Non-allowlisted /api/* and dev /static/* routes are explicitly blocked with 404.
    assert "/api/*" in code
    assert "/static/*" in code
    assert "404" in code


def test_systemd_call_server_unit():
    unit = _read_unit("clinic-call-server.service")
    assert {"Unit", "Service", "Install"}.issubset(unit.sections())
    svc = unit["Service"]
    assert svc["User"] not in ("", "root")
    assert svc["Group"] not in ("", "root")
    assert svc["Restart"] == "on-failure"
    assert "EnvironmentFile" in svc and svc["EnvironmentFile"].startswith("/")
    assert "app.server" in svc["ExecStart"]
    # Loopback bind and port are enforced via env(1) so EnvironmentFile cannot override them.
    assert "HOST=127.0.0.1" in svc["ExecStart"]
    assert "PORT=7860" in svc["ExecStart"]
    assert svc.get("UnsetEnvironment") == "CLIPS_VOICE_SET"
    # Kokoro cache requires a writable HOME under ProtectHome=yes.
    assert svc.get("CacheDirectory") == "clinic-voice"
    assert "HOME=/var/cache/clinic-voice" in svc.get("Environment", "")

    raw = (SYSTEMD_DIR / "clinic-call-server.service").read_text(encoding="utf-8")
    assert "7861" not in raw

    # Basic systemd hardening.
    for key, expected in (
        ("NoNewPrivileges", "yes"),
        ("PrivateTmp", "yes"),
        ("ProtectSystem", "strict"),
        ("ProtectHome", "yes"),
        ("UMask", "0077"),
    ):
        assert svc.get(key) == expected


def test_systemd_console_api_unit_is_separate_and_loopback_only():
    unit = _read_unit("clinic-console-api.service")
    assert {"Unit", "Service", "Install"}.issubset(unit.sections())
    svc = unit["Service"]
    assert svc["User"] not in ("", "root")
    assert svc["Restart"] == "on-failure"
    assert "app.console_api" in svc["ExecStart"]
    assert "app.server" not in svc["ExecStart"]
    assert "CONSOLE_PORT=7861" in svc["ExecStart"]

    raw = (SYSTEMD_DIR / "clinic-console-api.service").read_text(encoding="utf-8")
    assert "0.0.0.0" not in raw
    for key, expected in (
        ("NoNewPrivileges", "yes"),
        ("PrivateTmp", "yes"),
        ("ProtectSystem", "strict"),
        ("ProtectHome", "yes"),
        ("UMask", "0077"),
    ):
        assert svc.get(key) == expected


def test_systemd_reset_demo_service_and_madrid_0400_timer():
    service = _read_unit("clinic-reset-demo.service")
    timer = _read_unit("clinic-reset-demo.timer")
    svc = service["Service"]
    assert svc["Type"] == "oneshot"
    assert svc["User"] not in ("", "root")
    assert "make reset-demo" in svc["ExecStart"]
    raw = (SYSTEMD_DIR / "clinic-reset-demo.service").read_text(encoding="utf-8")
    assert "Environment=HOME=/tmp" in raw
    assert "Environment=UV_PYTHON_PREFERENCE=only-system" in raw
    assert svc.get("UMask") == "0077"

    assert timer["Timer"]["OnCalendar"] == "*-*-* 04:00:00 Europe/Madrid"
    assert timer["Timer"]["Unit"] == "clinic-reset-demo.service"
    assert timer["Timer"].get("Persistent") == "true"
    assert timer["Install"]["WantedBy"] == "timers.target"


def test_systemd_purge_expired_service_and_hourly_timer():
    service = _read_unit("clinic-purge-expired.service")
    timer = _read_unit("clinic-purge-expired.timer")
    assert service["Service"]["Type"] == "oneshot"
    assert service["Service"]["User"] not in ("", "root")
    assert "scripts.purge_expired" in service["Service"]["ExecStart"]
    assert service["Service"].get("UMask") == "0077"

    assert timer["Timer"]["OnCalendar"] == "hourly"
    assert timer["Timer"]["Unit"] == "clinic-purge-expired.service"
    assert timer["Timer"].get("Persistent") == "true"
    assert timer["Install"]["WantedBy"] == "timers.target"


def test_deploy_script_syntax_and_required_steps():
    text = DEPLOY_SH.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash")
    assert "set -euo pipefail" in text

    res = subprocess.run(["bash", "-n", str(DEPLOY_SH)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    # Required idempotent deploy steps, reseed safety, and post-deploy checks.
    assert "pnpm build" in text
    assert "UV_PYTHON_PREFERENCE=only-system" in text
    assert "uv --directory" in text and "sync --locked" in text
    assert "make -C" in text and 'seed "ANCHOR=$anchor"' in text
    assert "review_links" in text  # protects active public review links on redeploy/reseed
    assert 'PYTHONPATH="$APP_DIR/backend"' in text
    assert text.index("count_active_review_links") < text.index(
        "systemctl stop clinic-call-server.service clinic-console-api.service"
    )
    assert 'chmod 0755 "$APP_DIR" "$APP_DIR/frontend"' in text
    non_comments = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )
    assert "2026-11-16" not in non_comments  # eval anchor stays fixed in seed/build.py
    assert "/health" in text
    assert "7861" in text  # checked locally on loopback and verified blocked externally
    assert "CLIPS_VOICE_SET" in text
    assert "TURNSTILE_DISABLED" in text
    assert 'chmod 0700 "$APP_DIR/data"' in text
    assert 'chmod -R a+rX "$APP_DIR/frontend/dist"' in text


def test_deploy_script_env_validation_fails_closed(tmp_path: Path):
    good = tmp_path / "good.env"
    good.write_text(
        "HOST=127.0.0.1\n"
        "PORT=7860\n"
        "CONSOLE_PORT=7861\n"
        "VOICE=cascade\n"
        "TRUSTED_PROXIES=127.0.0.1,::1\n"
        "TURNSTILE_DISABLED=0\n"
        "TURNSTILE_SITE_KEY=site-123\n"
        "TURNSTILE_SECRET_KEY=secret-456\n"
        "CALLS_PER_VISITOR_PER_DAY=5\n",
        encoding="utf-8",
    )
    ok = subprocess.run(
        ["bash", str(DEPLOY_SH), "--check-env", str(good)],
        capture_output=True,
        text=True,
    )
    assert ok.returncode == 0, ok.stderr

    bad_cases = [
        ("CLIPS_VOICE_SET=kokoro-ef_dora\n", "CLIPS_VOICE_SET"),
        ("VOICE=none\n", "VOICE=none"),
        ("TURNSTILE_DISABLED=1\n", "TURNSTILE_DISABLED"),
        ("CALLS_PER_VISITOR_PER_DAY=0\n", "CALLS_PER_VISITOR_PER_DAY"),
        ("HOST=0.0.0.0\n", "HOST"),
        ("PORT=9000\n", "PORT"),
        ("CONSOLE_PORT=9001\n", "CONSOLE_PORT"),
        ("TRUSTED_PROXIES=10.0.0.1\n", "TRUSTED_PROXIES"),
    ]
    base = good.read_text(encoding="utf-8")
    for override, expected_err in bad_cases:
        env_file = tmp_path / f"bad_{expected_err.replace('=', '_')}.env"
        env_file.write_text(base + override, encoding="utf-8")
        res = subprocess.run(
            ["bash", str(DEPLOY_SH), "--check-env", str(env_file)],
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0
        assert expected_err in res.stderr


@pytest.mark.parametrize(
    "timestamp,expected_monday",
    [
        # Regular Monday in Madrid (CET, UTC+1)
        ("2026-11-16T09:00:00+01:00", "2026-11-16"),
        # Mid-week Wednesday in Madrid
        ("2026-12-30T15:30:00+01:00", "2026-12-28"),
        # Sunday afternoon in Madrid -> still previous Monday
        ("2026-07-05T21:30:00Z", "2026-06-29"),
        # Sunday 23:30 UTC in summer (CEST, UTC+2) -> already Monday 01:30 in Madrid!
        ("2026-07-05T23:30:00Z", "2026-07-06"),
        # Year boundary: Thursday 2026-01-01 -> Monday 2025-12-29
        ("2026-01-01T12:00:00+01:00", "2025-12-29"),
    ],
)
def test_deploy_script_computes_this_monday_in_madrid(timestamp: str, expected_monday: str):
    res = subprocess.run(
        ["bash", str(DEPLOY_SH), "--print-anchor", timestamp],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == expected_monday


def test_deploy_workflow_is_manual_minimal_and_validates_secrets():
    data = yaml.safe_load(DEPLOY_WORKFLOW.read_text(encoding="utf-8"))
    # PyYAML parses bare `on:` as boolean True.
    triggers = data.get("on", data.get(True))
    assert isinstance(triggers, dict)
    assert list(triggers.keys()) == ["workflow_dispatch"]
    assert data["permissions"] == {"contents": "read"}

    steps = data["jobs"]["deploy"]["steps"]
    validate_step = steps[0]
    assert "secret" in validate_step["name"].lower()
    for secret_name in (
        "VPS_HOST",
        "VPS_USER",
        "VPS_SSH_KEY",
        "VPS_SSH_KNOWN_HOSTS",
        "SITE_DOMAIN",
    ):
        assert secret_name in validate_step["run"]

    # Ensure inputs.ref is actually resolved from the checked-out commit (not github.sha).
    all_runs = "\n".join(s.get("run", "") for s in steps)
    assert "git rev-parse HEAD" in all_runs
    deploy_step = next(s for s in steps if s["name"] == "Deploy commit on VPS")
    assert deploy_step["env"]["DEPLOY_SHA"] == "${{ steps.resolve.outputs.sha }}"
    assert 'echo "$VPS_SSH_KEY"' not in all_runs
    assert "StrictHostKeyChecking=yes" in all_runs


def test_deploy_readme_includes_d10_compliance_table_and_safe_permissions():
    readme = DEPLOY_README.read_text(encoding="utf-8")
    assert "D10" in readme
    for provider in ("Anthropic", "Deepgram", "ElevenLabs", "Google Gemini", "xAI", "OpenAI"):
        assert provider in readme, f"D10 table missing provider {provider}"
    assert "CLIPS_VOICE_SET" in readme
    assert "127.0.0.1:7861" in readme
    # Covers Ubuntu 24.04's ephemeral UDP range (32768-60999) for WebRTC media.
    assert "32768:65535/udp" in readme
    # App root must be traversable by Caddy (0755) while data/recordings stay 0700.
    assert "-m 0755 /opt/clinic-voice" in readme
    assert "-m 0700 /opt/clinic-voice/data /opt/clinic-voice/recordings" in readme


def test_no_deploy_file_leaks_secrets_or_exposes_console_port():
    secret_patterns = [
        re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
        re.compile(r"\bAIza[A-Za-z0-9_-]{20,}\b"),
        re.compile(r"\bxai-[A-Za-z0-9_-]{16,}\b"),
        re.compile(r"BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY"),
    ]
    files = [*DEPLOY_DIR.rglob("*"), DEPLOY_WORKFLOW]
    for path in files:
        if not path.is_file():
            continue
        content = path.read_text(encoding="utf-8")
        for pat in secret_patterns:
            assert not pat.search(content), f"Possible secret leaked in {path}"
        # Never expose 7861 on 0.0.0.0 or via ufw allow or reverse_proxy.
        assert not re.search(r"ufw\s+allow\s+7861", content), f"Firewall opens 7861 in {path}"
        assert not re.search(r"reverse_proxy\s+\S*:7861", content), f"Proxy exposes 7861 in {path}"
        assert not re.search(r"(?:0\.0\.0\.0|\*|\[::\]):7861", content) or path == DEPLOY_SH

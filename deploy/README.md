# VPS Deployment Guide (OP-02)

Production infrastructure-as-code for hosting the dental clinic voice demo on one small Ubuntu 24.04 VPS.

## Architecture and Isolation

- **Caddy (`deploy/Caddyfile`)**: terminates automatic HTTPS (Let's Encrypt) for `{$SITE_DOMAIN}`, serves the built public frontend (`frontend/dist/`), and reverse-proxies **only** the allowlisted public routes to `127.0.0.1:7860`:
  - `/api/offer`, `/api/call-config`, `/api/heard`, `/api/review-link`, `/health`
  - `/r/*` (CO-05 single-call public review page, JSON timeline, and WAV audio stream — excluded from Caddy access logs via `log_skip @review` so bearer tokens never hit disk logs)
  - Any other `/api/*` or dev `/static/*` route returns `404`.
- **Call server (`clinic-call-server.service`)**: listens strictly on `127.0.0.1:7860` (enforced via `env(1)`), runs as unprivileged user `clinic`, unsets `CLIPS_VOICE_SET` (contracts §6.1), uses `CacheDirectory=clinic-voice` (`HOME=/var/cache/clinic-voice`) under `ProtectHome=yes`, and purges expired public calls on startup.
- **Staff console API (`clinic-console-api.service`)**: separate process bound strictly to `127.0.0.1:7861` (`TrustedHostMiddleware` allows `127.0.0.1`/`localhost` only). Never proxied by Caddy and never exposed by the firewall. Access it privately via SSH port-forwarding:
  ```bash
  ssh -L 7861:127.0.0.1:7861 <VPS_USER>@<VPS_HOST>
  ```
- **Nightly demo reset (`clinic-reset-demo.timer`)**: runs `make reset-demo` at `04:00:00 Europe/Madrid` daily to restore seeded appointments while preserving call logs until expiry.
- **Hourly expiry purge (`clinic-purge-expired.timer`)**: runs `python -m scripts.purge_expired` every hour to delete expired public call logs, WAV recordings, timing files, and call-created database rows (Decision D10 / contracts §11).

---

## Step-by-Step VPS Provisioning (Ubuntu 24.04)

### 1. Base OS, firewall, and unprivileged user

```bash
sudo apt-get update && sudo apt-get upgrade -y
sudo apt-get install -y git curl make ufw ca-certificates gnupg python3 python3-venv

# Firewall: allow SSH, HTTP (ACME/redirect), HTTPS, and ephemeral UDP media ports for WebRTC ICE.
# Ubuntu 24.04's default net.ipv4.ip_local_port_range is 32768-60999 (and RFC 6335 is 49152-65535),
# so opening 32768:65535/udp ensures aiortc's OS-assigned UDP sockets are never silently dropped.
# NEVER open TCP 7860 or 7861.
sudo ufw default deny incoming
sudo ufw default allow outgoing
sudo ufw allow 22/tcp
sudo ufw allow 80/tcp
sudo ufw allow 443/tcp
sudo ufw allow 32768:65535/udp
sudo ufw enable

# Create dedicated unprivileged service user.
# /opt/clinic-voice is 0755 so the `caddy` user can read frontend/dist/ WITHOUT joining the
# `clinic` group (NEVER add `caddy` to group `clinic`, which can read clinic.env).
# Private runtime directories (data/, recordings/) are strictly 0700 clinic:clinic.
sudo useradd --system --create-home --shell /bin/bash clinic
sudo install -d -o clinic -g clinic -m 0755 /opt/clinic-voice
sudo install -d -o clinic -g clinic -m 0700 /opt/clinic-voice/data /opt/clinic-voice/recordings
sudo install -d -o root -g clinic -m 0750 /etc/clinic-voice
```

### 2. Install Caddy, `uv`, and Node 22 + `pnpm`

```bash
# Caddy >= 2.8 (official apt repo; Ubuntu universe's older 2.6 lacks log_skip)
sudo apt-get install -y debian-keyring debian-archive-keyring apt-transport-https
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | sudo gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' | sudo tee /etc/apt/sources.list.d/caddy-stable.list
sudo apt-get update && sudo apt-get install -y caddy

# Let Caddy read SITE_DOMAIN and SITE_ROOT from /etc/caddy/clinic-voice.env
sudo install -d -m 0755 /etc/systemd/system/caddy.service.d
cat <<'EOF' | sudo tee /etc/systemd/system/caddy.service.d/clinic-voice.conf
[Service]
EnvironmentFile=-/etc/caddy/clinic-voice.env
EOF
sudo systemctl daemon-reload

# uv (system-wide under /usr/local/bin)
curl -LsSf https://astral.sh/uv/install.sh | sudo env UV_INSTALL_DIR=/usr/local/bin sh

# Node.js 22 + pnpm 10
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
sudo apt-get install -y nodejs
sudo corepack enable
sudo corepack prepare pnpm@10 --activate
```

### 3. Clone repository and create `/etc/clinic-voice/clinic.env`

```bash
sudo -u clinic git clone https://github.com/anderescaray/realtime-voice-receptionist.git /opt/clinic-voice
sudo install -o root -g clinic -m 0640 /opt/clinic-voice/.env.example /etc/clinic-voice/clinic.env
sudo nano /etc/clinic-voice/clinic.env
```

Do **not** leave a `.env` file inside `/opt/clinic-voice/` (production config lives solely in `/etc/clinic-voice/clinic.env`; `deploy.sh` refuses to deploy if `/opt/clinic-voice/.env` exists).

Required production values in `/etc/clinic-voice/clinic.env`:

- `HOST=127.0.0.1`
- `PORT=7860`
- `CONSOLE_PORT=7861`
- `TRUSTED_PROXIES=127.0.0.1,::1`
- `TURNSTILE_DISABLED=0`
- `TURNSTILE_SITE_KEY=<Cloudflare Turnstile site key>`
- `TURNSTILE_SECRET_KEY=<Cloudflare Turnstile secret key>`
- `CALLS_PER_VISITOR_PER_DAY=5` (must be `> 0`)
- `CLIPS_VOICE_SET=` **must remain unset** (contracts §6.1; the matching committed clip set for the chosen `VOICE` must exist in `backend/app/voice/clips/`)
- `VOICE=<selected voice after VO-12, never "none">` and the corresponding paid-tier provider API keys.

### 4. First deploy

Run `deploy.sh` as a user with `sudo` privileges (or as `clinic` with narrowly scoped sudoers rules for installing units/Caddyfile and restarting the clinic services + Caddy):

```bash
SITE_DOMAIN=demo.example.com /opt/clinic-voice/deploy/deploy.sh
```

`deploy/deploy.sh` is idempotent and will:
1. Validate `/etc/clinic-voice/clinic.env` fails closed (Turnstile on, daily limit positive, `CLIPS_VOICE_SET` unset, `VOICE != none`, `TRUSTED_PROXIES` includes `127.0.0.1`, loopback bind, and no stray `/opt/clinic-voice/.env`).
2. Build `frontend/dist/` (`pnpm install --frozen-lockfile && pnpm build`) and ensure `a+rX` permissions for Caddy while keeping `data/` and `recordings/` strictly `0700 clinic:clinic`.
3. Sync `backend/.venv` using system Python 3.12 (`UV_PYTHON_PREFERENCE=only-system uv sync --locked`).
4. On initial bootstrap (no `data/clinic.db` yet), compute this week's Monday in `Europe/Madrid` and run `make seed ANCHOR=<YYYY-MM-DD>` (the fixed eval anchor `2026-11-16` in `seed/build.py` is never modified). On subsequent deploys, the existing `clinic.db` is preserved so live calls and active 7-day `/r/<token>` links are never broken or orphaned; pass `RESEED=1` (stopping services cleanly first, and `FORCE_RESEED=1` if active review links exist) only when intentionally shifting the anchor Monday.
5. Install the `systemd` services/timers and `/etc/caddy/Caddyfile`, validate Caddy config, enable timers, and restart services.
6. Verify `/health` locally and over HTTPS, confirm `/api/calls`, `/api/overview`, `/api/appointments`, and `/static/call.html` return `404` publicly, and confirm port `7861` is bound strictly to loopback and unreachable externally.

---

## Secrets Checklist

### VPS (`/etc/clinic-voice/clinic.env`, mode `0640`, `root:clinic`, never committed)

- [ ] `TURNSTILE_SITE_KEY` (Cloudflare Turnstile widget for `SITE_DOMAIN`)
- [ ] `TURNSTILE_SECRET_KEY` (Cloudflare Turnstile secret)
- [ ] `TURNSTILE_DISABLED=0`
- [ ] `ANTHROPIC_API_KEY` (paid tier, if active voice uses Claude brain or cascade)
- [ ] `DEEPGRAM_API_KEY` (paid tier, if `VOICE=cascade`)
- [ ] `ELEVENLABS_API_KEY` (paid tier with data-use opt-out, if `VOICE=cascade` + `CASCADE_TTS=elevenlabs`)
- [ ] `GOOGLE_API_KEY` (paid Gemini API billing tier, if `VOICE=gemini`)
- [ ] `XAI_API_KEY` (paid tier with zero-training terms verified, if `VOICE=grok` after VO-12)
- [ ] `OPENAI_API_KEY` (paid tier with `store=False`, if `VOICE=openai`)
- [ ] Provider spending hard limits configured in each provider console as budget backstop

### GitHub Actions (`.github/workflows/deploy.yml`, manual `workflow_dispatch`)

- [ ] `VPS_HOST` — VPS public IP or hostname
- [ ] `VPS_USER` — SSH deploy user (with `sudo -u clinic` and service-restart permissions)
- [ ] `VPS_SSH_KEY` — Dedicated Ed25519 private key for deploy only
- [ ] `VPS_SSH_KNOWN_HOSTS` — Output of `ssh-keyscan -t ed25519 <VPS_HOST>`
- [ ] `SITE_DOMAIN` — Public FQDN (e.g. `demo.example.com`)
- [ ] `VPS_PORT` *(optional, defaults to `22`)*

---

## Launch Gate: D10 Provider Compliance Table

> **Contracts §3.1 & Decision D10:** The public demo may go live **only** when every provider a public call reaches runs on terms under which the provider **does not** use call audio or transcripts to train or improve its models. Free tiers whose terms permit training are allowed for scripted bench callers only and must **never** serve a visitor.

Fill in every active row before enabling public traffic:

| Provider | Role | Active in launch config? | Plan / Billing Tier | Zero-training / Data-use Terms Relied On | Account Setting Verified? | Verified By & Date | Status |
|---|---|---|---|---|---|---|---|
| Anthropic (Claude) | Brain / LLM (`claude-haiku-5-5`) | _TBD (VO-12)_ | _Commercial API (paid)_ | _API Commercial Terms: inputs/outputs not used for model training_ | _[ ] Verified_ | _TBD_ | **PENDING** |
| Deepgram | Speech-to-text (`flux-general-multi` / `nova-3`) | _TBD (VO-12)_ | _Pay-as-you-go / Paid_ | _Model Improvement Program opted out_ | _[ ] Opt-out verified_ | _TBD_ | **PENDING** |
| ElevenLabs | Text-to-speech (`eleven_flash_v2_5`, B2) | _TBD (VO-12)_ | _Paid API / Plan_ | _"Improve the models for everyone" disabled (Terms & privacy -> Data use)_ | _[ ] Opt-out verified_ | _TBD_ | **PENDING** |
| Kokoro (local) | Text-to-speech (local ONNX, B) | _TBD (VO-12)_ | _Self-hosted (no external transfer)_ | _Runs locally on VPS; zero audio leaves server_ | _N/A (local)_ | _N/A_ | **READY** |
| Google Gemini API | Speech-to-speech (`gemini-3.8-live`, A1) | _TBD (VO-12)_ | _Paid tier (Cloud Billing linked)_ | _Gemini API Paid Services Terms: prompts/audio not used to improve products_ | _[ ] Paid billing verified_ | _TBD_ | **PENDING** |
| xAI (Grok Voice 3.0, upcoming VO-12 candidate) | Speech-to-speech (`grok-voice-latest`) | _TBD (VO-12)_ | _Paid API tier_ | _xAI API Data Privacy / Enterprise non-training terms_ | _[ ] Data sharing disabled_ | _TBD_ | **PENDING** |
| OpenAI Live API | Speech-to-speech (`gpt-live-1`, A2) | _TBD (VO-12)_ | _Paid API tier (`store=False`)_ | _OpenAI API Business Terms: API data not used for training_ | _[ ] Zero retention / `store=False`_ | _TBD_ | **PENDING** |
| Cloudflare Turnstile | Bot / abuse verification | **Yes** | _Turnstile widget_ | _Receives visitor IP + challenge token only; no call audio or transcripts_ | _[ ] Site/secret keys set_ | _TBD_ | **PENDING** |

### Pre-Launch Smoke Test (Live on VPS)

Once provisioned and deployed:
1. Open `https://<SITE_DOMAIN>` from a mobile phone browser (not localhost).
2. Confirm the disclosure and non-real-data warning appear before microphone permission is requested.
3. Complete a short voice call, hang up, and open the single-use `/r/<token>` review link from the page.
4. Confirm `curl -sI https://<SITE_DOMAIN>/api/calls` returns `404` and port `7861` is unreachable from outside.
5. Confirm `systemctl list-timers clinic-*` shows both `clinic-reset-demo.timer` (`04:00` Madrid) and `clinic-purge-expired.timer` (hourly) active.

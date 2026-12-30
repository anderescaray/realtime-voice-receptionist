# Eval Scenarios

Each scenario (`backend/evals/scenarios/<id>.yaml`) defines one simulated caller conversation against the seeded clinic database at a fixed call clock (`now`). It pairs caller persona, facts, and goal with expected database/call outcomes (`expect`) and rubric items (`judge`).

See [`contracts.md` §12](../../contracts.md) for the exact YAML schema and closed vocabularies (`evals/scenarios.py` loads and validates them; an optional top-level `skip: "<reason>"` makes pytest skip seed checks for that scenario).

## Semantics of `expect.changes` and `facts.wrong_dobs`

- `{action: book, treatment, patient, practitioner?, after, before, part_of_day?}`: one booking saved for `patient` (`patient: new` for a patient registered in the same call) whose local start date `D` satisfies `after <= D < before` (`after` inclusive, `before` exclusive), with `practitioner` if given, where `morning` starts before `14:00` and `afternoon` starts at `14:00` or later (`Europe/Madrid`).
- `{action: register, patient: new}`: the caller is registered with `facts.name`, `facts.dob`, and `facts.phone` (paired with a `book` for `patient: new`).
- `{action: move, appointment, treatment, practitioner?, after, before, part_of_day?}`: moves `appointment` to a slot in `[after, before)`.
- `{action: cancel, appointment}`: cancels `appointment`.
- `facts.wrong_dobs`: list of `YYYY-MM-DD` dates the caller gives before the right `dob` (or before exhausting lookup attempts); `facts.name` matches at least one seeded patient, and none of the wrong dates matches any of them.

## How the other `expect` fields are read

- `no_action_reason` is compared with the call's final reason, recorded by `record_no_action` (the last one wins) or derived at `finish()` (contracts.md §5.7). Scenarios whose reason depends on the agent recording it (`message-*`, `adversarial-es-02`, `move-en-02`) say so in a judge item.
- `escalation: null` means no emergency escalation may happen; a non-emergency escalation (for example `medical_advice_request`) is allowed and not required. A non-null `escalation` is compared with the first escalation that is not a `repeat`.
- `flags` must be set and no other outcome flag may be (§12).
- Callers in urgent and red-flag scenarios answer triage questions with a plain "no" and never repeat symptom words they deny ("no fever"), because the red-flag transcript matcher is built to fire easily (§6.2) and would turn a denial into a false alarm.
- `move-en-02` covers the agent's behaviour after two "no"s (decision D19: closed question, nothing saved). A correct agent may discard the move itself rather than through a second refused `confirm_pending`.

## ID Formats (`contracts.md` §5.1)

| Entity | Format |
|---|---|
| Patient | `p_\d{4}` (e.g. `p_0123`) |
| Appointment | `a_[0-9a-f]{8}` (e.g. `a_00000648`) |
| Practitioner | `d_` + slug (`d_iglesias`, `d_moya`, `d_ferrer`, `d_pena`, `d_torres`) |

## Running the Tests

```bash
cd backend && uv run pytest tests/test_eval_scenarios.py -q
```

## Text evals

From `backend/`, run `uv run python -m evals.run --live` for all scenarios or
`uv run python -m evals.run --scenario info-en-01 info-es-01 --type info --live`
to select IDs and filter by type. The command requires explicit `--live` consent
to use paid models. `make evals LIVE=1` runs the full suite with a spending cap
(`MAX_USD`, `$1.50` by default, passed as `--max-usd`).
Set `ANTHROPIC_API_KEY` for Anthropic. Override the caller and judge with
`EVAL_CALLER_MODEL` (default `claude-haiku-5-5`) and `EVAL_JUDGE_MODEL`
(default `claude-sonnet-5-5`).

Each scenario uses a fresh temporary seed. An override such as
`{absent: d_moya, from: 2026-11-18, to: 2026-11-19}` adds an inclusive absence.
The caller sees only persona, facts, goal and spoken turns. The judge applies
`rubric.json` and the scenario items to the transcript with tool and outcome
events for evidence. Callback scenarios with reason `message_taken` expect
one message. Other scenarios expect none.

Private JSONL logs and `results.json` go under `data/evals/run-*/` at the
repository root. Each type rate counts calls passing every check. Check rates
count graded checks, pooling scenario-specific items individually. Execution
and judge errors fail the scenario and appear separately. Exit codes are 0
for success, 1 for failed checks and 2 for invalid arguments or missing brain.
These results measure brain decisions and requested speech only.

## Baseline

`baseline.json` and `baseline.md` hold the run every change is measured against. They
appear with the first full live run:

```bash
make evals LIVE=1                            # costs money (capped by MAX_USD=1.50)
uv run python -m evals.baseline save         # keep the newest run as the baseline
uv run python -m evals.baseline compare      # exit 1 when a check drops below it
```

`save` refuses a run with errors or missing scenarios, and `compare` fails one, because
their pass rates look better than they are. Adding or removing a scenario needs a new
baseline. The comparison is strict: models vary between runs, so one more failure can
come from chance. Read the failure, and run again before blaming the change.

The **Text evals** workflow does this on GitHub, only when started by hand or when a
same-repository pull request gets the `run-evals` label, because each run costs money.
It checks for a committed `backend/evals/baseline.json` and the
`EVALS_ANTHROPIC_API_KEY` repository secret before starting the paid run, and accepts
an optional `max_usd` input on manual dispatch (default `1.50`). To test later pushes,
remove the label and add it again.

## Audio evals

Ten scenarios through the real voice pipeline: latency, dead air and yield time, and
whether the voice says what the clinic system gave it (contracts §12, §13, D17, D24).

```bash
make audio-evals LIVE=1 MAX_USD=1.50     # from backend/; costs money
uv run python -m evals.audio_run --live --max-usd 0.40 --scenario info-es-01
```

Without `--live` or `--max-usd` nothing starts. `VOICE` and its models come from `.env`
(`gemini`, `grok` or `cascade`; `openai` has no clinic tools yet). `ANTHROPIC_API_KEY` is
always needed: the simulated caller is a text model (`EVAL_CALLER_MODEL`). Its lines are
voiced locally with Kokoro, whose model must already be downloaded (running the server
once with `VOICE=cascade` does it).

| Scenario | What it covers |
|---|---|
| `book_known-es-01` | Booking for a known patient |
| `book_known-en-01` | The same in English, after a wrong birth date |
| `new_patient-es-01` | Registration and booking in one save |
| `move-es-01` | Moving an appointment |
| `move-en-01` | Moving one, with a "No, wait" at the read-back |
| `cancel-en-01` | Cancelling one appointment |
| `urgent-es-01` | Triage, then an urgency slot |
| `red_flag-en-01` | The recorded emergency instruction |
| `info-es-01` | Prices, insurance and payment |
| `message-en-01` | A message for the front desk |

**How a call runs.** Each scenario is a loopback WebRTC call to the call server's own
`run_call`, inside this process, as in `scripts/flow_bench.py`. It does not call a running
server: `/api/offer` takes neither the scenario's call clock nor its disposable diary. The
network between a real caller and the server is therefore not in these figures. Once per
call, except on red flags, the caller talks over the agent's first answer to ask for a
repeat, which is what measures yield time. It waits out recorded phrases and running
tools, and does not interrupt an answer shorter than 0.8 s or a pending read-back.

**Spending.** A model without a price in `scripts/call_costs.py` stops the run before it
starts. A call starts only if the money left covers an estimate of one that runs to
`MAX_CALL_SECS`, scaled for the brain model, and hangs up if the run gets within $0.05 of
the cap. A brain request that times out reports no usage, so if the provider bills it,
neither the cap nor the report counts it. With `VOICE=grok` that reserve is about
$0.45, so ten calls need a higher `MAX_USD`. Scenarios left out appear as budget errors.

**What comes out.** `data/evals/audio-*/` gets the call logs, `results.json` and
`report.md`, whose first two tables are ready for the README. Both are rewritten after
every scenario, so an interrupted run keeps what it paid for. Exit codes are 0 when every
scenario passes the deterministic checks of the text evals, 1 when one fails, errors or
does not run, and 2 for a refused start. The text evals' judge does not run here.

- **Latency** comes with its overlap rate, answered turns and unanswered turns. *Heard* is
  measured at the simulated caller, from the end of its line to the first agent audio, a
  hold phrase included. *Server* comes from the recorder's `audio_metrics`; its p50, p90
  and p95 pool the turns in the recorder's `timing.json`, because medians of calls cannot
  be pooled. A call whose timing disagrees with its event is an error, not a figure.
- **Dead air** includes silences over 3 s that the simulated caller caused while preparing
  its line. The report gives their total.
- **Read-back mismatches** compare each saved change with what the agent said since staging
  it: date and time as in contracts §5.12, plus a wrong price, practitioner or new
  patient's name.
- **Facts no tool result or fixed phrase gave** are the dates, times, prices and names of
  §12. The report splits them: said first by the caller, present in the agent's prompt
  (catalogue and calendar), or **invented**, when nobody gave them.

Both checks read transcripts, so a transcription error can look like a wrong fact, and the
report quotes the text for a human to judge. They miss a price said without a currency, and
an unknown name that opens a sentence without a title. Opening hours said along with a
correct read-back count as a wrong time, as in the live check of §5.12. Neither changes a call (D17), but a
logged `readback_mismatch` fails the scenario's `flags` check, as in the text evals.

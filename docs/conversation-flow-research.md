# Conversation flow and latency

23 December 2026 · VO-10 · Spanish browser calls on Gemini Live with Haiku

## What the caller waited for

The new-patient call lasted 301.0 seconds. The 17 brain requests took 34.506 s
in total. Even eliminating all of that would leave a call over four minutes.
The last two full summaries alone occupied about 34 s of agent speech. Aim first
to remove questions and shorten read-backs, then address the pauses within turns.

| Sample | Heard at the caller (§13) | Duration | Brain requests / seconds | Missing segments |
|---|---|---:|---:|---:|
| Booking B | p50 3710 / p90 5840 ms (n = 16 answered, overlap 0%, 1 unanswered) | 301.0 | 17 / 34.506 | 7 |
| Referral R | p50 3506 / p90 4741 ms (n = 4 answered, overlap 0%, 0 unanswered) | 77.8 | 2 / 4.783 | 4 |
| Move M | p50 2945 / p90 4680 ms (n = 4 answered, overlap 20%, 1 unanswered) | 105.8 | 4 / 13.772 | 5 |
| Pooled | p50 3710 / p90 5502 ms (n = 24 answered, overlap 4%, 2 unanswered) | | 23 / 53.061 | 16 |
| Gemini voice only, 30 scripted calls | p50 1400 / p90 1525 ms (n = 119 answered, overlap 0%, 1 unanswered) | | | |
| OpenAI voice only, 30 scripted calls | p50 1641 / p90 1874 ms (n = 114 answered, overlap 3%, 3 unanswered) | | | |

All times below in seconds from call start or elapsed seconds. Ask is the provider
tool call time, Δ is final transcript minus ask, brain is brain_reply.secs, server
is latency_breakdown.total_secs, handler is its function_handler contribution.
Every user_silence row has 0.200 endpointing wait, with the remaining time charged
to pipeline. Tail is server first audio event time minus brain reply time, so it
includes timing in the output path. Heard is the nearest browser reading for that
response. A dash means no sample. These logs lack shared turn IDs.

|Turn|Intent|Ask|Δ|Brain|Server|Handler|Tail|Heard|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|B1|Pain|18.218|0|2.163|3.556|2.165|.470|4.970|
|B2|No swelling|33.829|0|.520|–|–|–|2.080|
|B3|No fever|51.239|0|1.037|2.709|1.037|.499|3.360|
|B4|Triage and search|61.885|0|3.290|4.486|3.290|.461|4.770|
|B5|Another day|86.795|0|1.974|22.743*|1.976|.406|4.350|
|B6|Accept offer|100.689|0|.817|2.376|.818|.420|2.650|
|B7|Name|116.301|−.224|.602|21.847*|.603|.458|2.640|
|B8|Birth date and lookup|124.175|.997|2.226|3.822|2.248|.470|4.060|
|B9|New patient|141.975|0|1.129|2.881|1.130|.668|3.200|
|B10|Incomplete number|155.013|0|1.249|2.936|1.250|.465|3.200|
|B11|Invalid number|169.809|1.001|1.452|3.088|1.453|.519|3.350|
|B12|Register and stage|184.335|0|2.575|4.229|2.576|.451|4.540|
|B13|Correct name|202.690|0|4.964|6.590|4.545|.681|7.150|
|B14|Change to afternoon|230.729|0|3.624|5.399|3.622|.738|5.730|
|B15|Later time|249.341|0|1.319|2.891|1.319|.539|3.190|
|B16|Restage|263.324|0|3.919|5.708|3.920|.654|5.950|
|B17|Save, cut at cap|288.011|0|1.646|–|–|–|–|
|R0|Opening collision|–|–|–|–|–|–|–|
|R1|Swelling|19.301|0|2.292|4.422|2.293|.487|4.721|
|R2|Fever|38.422|0|2.491|4.354|2.492|.759|4.750|
|R3|Acknowledgement|–|–|–|2.079|–|–|2.290|
|R4|Farewell|–|–|–|1.140|–|–|1.400|
|M1|Move request|19.948|0|.807|2.837|.807|.439|1.490|
|M2|Identify, list, search|34.121|0|9.708|11.888|9.707|.637|timeout, 4.800†|
|M3|Stage move|65.732|0|1.836|3.392|1.837|.501|.010 overlap|
|M4|Confirm|85.642|0|1.421|4.087|1.422|.602|4.400|
|M5|Farewell|–|–|–|1.157|–|–|1.460|

\* B5 and B7 imply impossible silence anchors during earlier agent speech.
Subtracting the latest logged speech end from audio onset gives 3.965 and
3.069 s. Pipecat 1.15 takes a wall timestamp from the VAD frame and defaults
its latency clock to wall time. Neither reading is protected by patching the
VAD controller alone. Use the same monotonic call clock at both ends. Preserve
real long waits like M2. B2 and B17 reused the previous segment despite intervening
agent audio. A very short answer can escape local VAD. In that case omit speech.

† The browser timed out at 41.177, then logged 4.800 at 46.817. There is only
one brain request here. Both browser observations count in the pooled statistics.
B17 has no final browser sample. Count it as unanswered for consistency with
the test notes even though the interrupted agent transcript shows partial speech.
R0 has two interrupted agent transcripts and a second client_connected breakdown.
R2 logged two playback failures, so the model supplied the emergency instruction.

Two of 23 matched finals were late (median .999 s, p90 1.001 s, max 1.001 s
among those two). Twenty zeros reflect flushing fragments at hand-off. Keep
the confirmation wait. A local pause within a longer Gemini sentence can start
a false missing timer. Group contiguous bursts while the caller continues,
but still report genuinely untranscribed speech. The B17 parser extracted the
birth **day and month** as another appointment, and parsed 17:00 correctly.
Exclude only explicitly labelled birth dates from appointment comparison.

## Evidence and design

- [OpenAI's chat and supervisor example](https://github.com/openai/openai-realtime-agents)
  separates easy conversation from tool decisions. [Realtime prompting](https://developers.openai.com/api/docs/guides/voice-prompting)
  describes short progress updates and explicit confirmation boundaries.
  Let Gemini gather missing details together, carry them forward verbatim,
  and hand off symptoms, corrections, consent, refusals and clinic questions.
  Retain exactly one blocking tool. [Gemini's tool guide](https://ai.google.dev/gemini-api/docs/live-api/tools)
  explains why an async declaration can let speech continue before the answer.
  A second model improvising during a write risks premature confirmation.
- [LiveKit's tool loop guide](https://docs.livekit.io/agents/logic/tools/design/)
  recommends bounded calls and speech during slow work. Delay a short local
  status clip until a noticeable wait, varying by task. Cancel stale timers on
  resumed speech and stop interruptible clips on barge-in. Brain work continues
  under the clip. Avoid automatic agreement and filler on every hand-off.
  Keep a separate measure of time to the actual answer. The [Spanish telephone
  study](https://arxiv.org/abs/2611.19118) measured from the listener and found
  that added tool calls could matter more than switching voice architectures.
- [Flux eager turns](https://developers.deepgram.com/docs/flux/voice-agent-eager-eot)
  can retract an early end. [Preemptive generation](https://docs.livekit.io/agents/multimodality/audio/)
  can discard work when context changes. Here even a lookup can spend a DOB
  attempt or populate offered slots. Do no speculative tool calls. Batch independent
  requests in one model response, execute tools in order, and avoid re-searching
  valid offers. Use [Claude prefix caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
  for stable tools and instructions. Keep [Haiku](https://platform.claude.com/docs/en/models/haiku-5-5/overview)
  and compare measured calls before considering a model change.
- [Confirmation design](https://developers.google.com/assistant/conversation-design/confirmations)
  distinguishes acknowledging input from confirming a consequential action.
  Ask one grouped symptom question, clarify incomplete answers, and summarise
  a staged action once. On correction, keep the changed fields and a short slot
  anchor so the caller still knows what a fresh yes authorises. Never recite
  DOB, length or address as routine confirmation. After saving, give a receipt.
- [Pipecat turn strategies](https://docs.pipecat.ai/pipecat/learn/speech-input)
  distinguish a speech boundary from an intention to yield. In the installed
  [1.15.0 source](https://github.com/pipecat-ai/pipecat/tree/v1.15.0/src/pipecat),
  Flux exposes eager/resumed turns, Gemini aggregates by sentence with a 500 ms
  flush, and the output transport preserves non-interruptible audio across
  interruptions. Use those queues. Keep the mic open during one protected
  recorded disclosure. Keep OpenAI voice-only with provider-owned turns.
  Use local Kokoro clips for development under the voice-set override, with
  no paid generation. Matching production sets still need D18 approval.
- [LiveKit's playout example](https://docs.livekit.io/agents/multimodality/audio/)
  waits for speech to finish before ending. Warn around 4:30, stop taking new
  requests at the cap, drain the active response and play the closing clip
  before disconnect. Keep the D22 caller interruption exception. A normal
  goodbye after a completed action gets a reopen window. Only the server
  finishes the session. A disconnected peer cannot be made to hear a goodbye.

## Replaying a call

Run from `backend` with the local Kokoro model cached and provider keys
available. The live commands incur charges. Use fictitious data only. The
benchmark creates a disposable seeded database for each call and runs both
ends of a WebRTC call locally. No running call server is required.

```bash
export VOICE=gemini CLIPS_VOICE_SET=kokoro-ef_dora
uv run python -m scripts.flow_bench --max-usd 0.75 --cases book move cancel
MAX_CALL_SECS=49 uv run python -m scripts.flow_bench --max-usd 0.18 --cases audio
make evals LIVE=1 MAX_USD=0.65
```

The audio probe also works with `VOICE=cascade` and `VOICE=openai`. OpenAI
remains a voice-only line. Normal calls retain the 300 s deadline. Use
`make verify` for offline tests. The bench writes the event log and
stereo recording to ignored `data/flow/` and deletes the temporary database.
Text evals keep their logs and report in ignored `data/evals/`. The time in the
benchmark comes from the caller microphone and received PCM. A progress
recording is a real first response. The separate content estimate skips its
duration and looks for the next voiced sample. This approximation can include
a trailing syllable or lose the beginning of a closely following answer.
Longest silence includes the gap after a hold. The intentional hello over the
disclosure is a setup action in the audio probe, outside the timed turns.

The booking caller reports pain, denies the grouped symptoms, requests
Wednesday morning, gives their details, corrects the surname, switches to
17:00, confirms, then says goodbye. The first six steps can span several
turns depending on what the agent asks. The script checks the database,
including the corrected surname, phone, birth date and time. It checks the
other two appointment IDs, successful confirmation, offered slots, discarded
operations and a single outcome. Missing answers or failed checks give a
nonzero exit. The move caller can clarify the week if asked for a preference.

## Measurements from the iterations

These are individual scripted calls with synthetic speech. The main build was
`746f74a`. The comparison with B above is illustrative because a human and
the script speak at different speeds and may volunteer different details.
The first queue version overused the recorded lines. The adaptive trial
reduced them, but disabling Haiku thinking also made tool decisions worse.
Keep the model's default reasoning for the hand-off. The [Haiku guidance](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-haiku-5-5)
describes the latency and tool-choice trade-off.

| Script and build | Duration | Turns | Holds | Longest silence | Heard at peer (§13) |
|---|---:|---:|---:|---:|---|
| Book, main | 230.8 s | 12 | 0 | 6.21 s | p50 3896 / p90 6023 ms (n = 12 answered, overlap 0%, 0 unanswered) |
| Book, first queue | 176.9 s | 12 | 11 | 2.72 s | p50 1886 / p90 1925 ms (n = 12 answered, overlap 0%, 0 unanswered) |
| Book, adaptive trial | 169.3 s | 12 | 6 | 3.04 s | p50 1817 / p90 2287 ms (n = 12 answered, overlap 0%, 0 unanswered) |
| Book, default reasoning restored | 171.6 s | 12 | 9 | 2.26 s | p50 1817 / p90 2158 ms (n = 12 answered, overlap 0%, 0 unanswered) |
| Book, more local collection | 132.3 s | 10 | 6 | 2.31 s | p50 1766 / p90 2306 ms (n = 10 answered, overlap 0%, 0 unanswered) |
| Book, start-time check | 152.7 s | 11 | 7 | 2.53 s | p50 1787 / p90 2226 ms (n = 11 answered, overlap 0%, 0 unanswered) |
| Move, main | 90.8 s | 5 | 0 | 6.25 s | p50 3326 / p90 5126 ms (n = 5 answered, overlap 0%, 0 unanswered) |
| Move, default reasoning restored | 66.0 s | 5 | 3 | 2.86 s | p50 1786 / p90 2030 ms (n = 5 answered, overlap 0%, 0 unanswered) |
| Cancel, main | 63.2 s | 4 | 0 | 5.23 s | p50 3055 / p90 4674 ms (n = 4 answered, overlap 0%, 0 unanswered) |
| Cancel, default reasoning restored | 52.2 s | 4 | 2 | 2.23 s | p50 1806 / p90 2101 ms (n = 4 answered, overlap 0%, 0 unanswered) |

| Latest observation for each script | Estimated start of substantive speech (§13) | Brain calls / total time | Estimated USD per call / minute |
|---|---|---:|---:|
| Book | p50 2946 / p90 4606 ms (n = 11 answered, overlap 0%, 0 unanswered) | 9 / 17.03 s | 0.24656 / 0.09688 |
| Move | p50 3346 / p90 4678 ms (n = 5 answered, overlap 0%, 0 unanswered) | 4 / 6.50 s | 0.06973 / 0.06342 |
| Cancel | p50 2767 / p90 3586 ms (n = 4 answered, overlap 0%, 0 unanswered) | 3 / 4.09 s | 0.04985 / 0.05725 |

The agent spoke 396 words in the scripted main booking and 240 in the
latest booking, **including** the disclosure and seven waits (whitespace
counts on the agent transcripts). The longest reply fell from 59 to 26 words.
The receipt went from 43 words to four. The brain handled 11 requests in
26.383 s on main and 9 in 17.032 s in the latest run. It logged 137,265
cache-read tokens versus zero on main. These are joint effects of wording,
model behaviour, caching and fewer requests. They do not isolate cache speed.

The last booking took 34% less time than the scripted baseline. The preceding
run was 43% shorter, with one fewer turn. Neither result predicts the length
of a human call. All voice runs predate the final prompt, practitioner and move
overview refinements. The caller heard a progress line on seven out of eleven turns in
the last booking, including three short ones, never the same one twice in a
row. A listener should check whether this still feels repetitive. It is still
possible to spend several seconds waiting for the actual result. The agent
asks for several missing details together. In this script the caller gives
the birth date first and waits to be asked for the phone number again. A
corrected registration is discarded and staged again. A successful combined
registration and booking can use its tool summary immediately. A subsequent
correction repeats the changed details and a time anchor. A successful save
gets a one-sentence receipt.

The latest booking, move and cancellation had no missing transcripts or read-back
mismatches. All three passed the persistent-state checks. A short synthetic
mic check was misheard by multilingual Flux. A longer Spanish question was
understood. Gemini, OpenAI and cascade all completed the shortened cap probe
with exactly one disclosure, warning and closing. With a 49 s deadline the
warning began at 19.1–19.5 s, the closing began at 49.0 s and agent hangup
followed at 54.4 s on all three providers. This probe exercised an idle
deadline after a spoken answer. The active-receipt case uses a fake clock
and audio events in the offline suite. The recorded caller channel
contained the overlapping hello. The peer audio contained the full greeting
and closing waveforms. Streaming silent packets from OpenAI initially built
a queue behind the greeting. Dropping redundant silent padding after the
speech-stop detector's tail fixed this. On caller barge-in, D22 protects
the disclosure and emergency audio. An interrupted cap closing still ends
the call. A disconnected peer cannot receive queued speech.

Rates are estimates using [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing)
and [Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing)
as recorded in `scripts/call_costs.py` and `evals/budget.py` (price
snapshot 2026-11-07, all calls priced at paid rates, actual billing unknown).
The main booking, move and cancellation cost an estimated $0.38424, $0.10282
and $0.06780 per call, respectively ($0.09988, $0.06792 and $0.06433 per
minute). Text runs reserve for each request before sending it. Failed
requests can retain that reserve. Voice runs monitor usage reports, leave a margin for the next report
and stop before starting a case that lacks a reserve. Provider reporting can
lag. These amounts are conservative planning figures, subject to billing tier.

## Text evaluation and remaining checks

The last full live run on the start-time check passed the nine deterministic
checks in 30/30 scenarios and passed all checks in 23/30. Two judge replies
were invalid JSON. The other failures concerned a language switch, callback
digits, the duration of a consultation and two appointment moves. The
database check at that point counted callbacks without checking the number.
The judge found a missing area code even though the saved string passed
phone format validation.

Subsequent changes preserve a single clearly labelled international number
in a caller transcript and check callback numbers against fixture facts.
They also pair named practitioners with parsed slot times in simple offers,
follow an explicit language switch during a cancellation retry and clarify
the original visit when discussing a move. The spoken-offer check does not
parse every phrasing. Slot IDs and fresh confirmation remain mandatory.
The judge gets catalogue durations and appointment lookup results. It uses
[structured output](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)
for the grade document. The rubric, scenarios, models and passing threshold
are unchanged. A valid negative grade is final for that run.

The seven failed cases were rerun with the same Haiku caller and brain and
Sonnet judge. Five passed immediately. The next two runs on information and
rescheduling scored 0/2 and 1/2. With a brief overview of upcoming dates for
a verified patient moving one of several visits, the remaining move passed
1/1. The cumulative estimate at that point was $4.934948.

## Final review

An independent review found these problems, now fixed with regression tests:

- Speech over a progress line dropped the reply but not the staged change, so
  the next "vale" could save an appointment whose read-back nobody heard. A
  marker now travels in the audio queue ahead of each hand-off's reply. A yes
  only saves a change whose read-back started to play. Otherwise the code reads
  it back again.
- A pause inside a reply lost its first half on the way to the brain.
- "Yes, and where are you?" only got the receipt.
- A valid second alternative, or a date given as context, could be replaced.
- A lost audio event could hold the call open past the cap. The drain is now
  bounded (27 s for the reply, then the closing plus 15 s).
- "Hola, buenas tardes" over the greeting triggered a second hello.
- A number said without "más" ("cuatro cuatro, dos cero...") was refused.
- The visit overview for a move was lost when the caller gave the new week in
  a later turn, and offers ignored an unknown time of day.

One capped live cancellation ran on the audio marker before the last text
changes: 54.7 s, 4 turns, 1 hold, longest silence 2.05 s, heard p50 1469 /
p90 1972 ms (n = 4 answered, overlap 0%, 0 unanswered). One yes saved it after
a read-back that followed a hold line. The booking was not repeated on the
final revision.

| Text run, 30 scenarios once each | Passed | USD |
|---|---:|---:|
| After the review fixes | 26/30 | 0.427020 |
| After the overview, time-of-day and grade-order changes | 29/30 | 0.429822 |
| Final code (`8a079c3`) | 29/30 | 0.427452 |

The first run passed every deterministic check. In two of its four failures the
judge's own reason said the criterion was met: the structured output made it
write the verdict before the reason. It now writes the reason first. The
rubric, scenarios, models and thresholds did not change. The second run's
failure was the phone number above. That scenario then passed on its own.
Between the runs, the move scenario passed a focused check, and the
new-patient one ran out of its small budget before grading. Scenarios ran in
parallel groups.

The final run passed every deterministic check in all 30 scenarios. Its one
failure is a judge item in `new_patient-es-01`: the agent offered 9:00 before
the caller had said she could only come in the afternoon, then offered 14:00
and booked it. The prompt asks for the time of day first, but the model does
not always follow it. **No run reached 30/30.** The cumulative estimate is
$6.303748 of the approved $6.50.

## Browser listening check

Use an isolated demo database with a recent Monday anchor. Run from `backend`
with the same provider environment used for development. The browser uses
the real date. The December script assumes a call on 23 December 2026.
Adjust the anchor and requested weekday together on later dates.

```bash
demo=$(mktemp -d)
uv run python -m seed.build --db "$demo/clinic.db" --anchor 2026-12-21
CLINIC_DB="$demo/clinic.db" VOICE=gemini make run
```

Open [the local call page](http://localhost:7860/) and use headphones.

1. Say “Hola” in the first second. The disclosure should finish once.
   Follow with “Me duele una muela. Quiero cita para la semana que viene.”
   Wait for the symptom check, then say “No, nada de eso. ¿Puede ser el
   miércoles treinta por la mañana?” Try talking over a progress line.
2. Take a real offer with “La primera. Soy nueva, Laura Prado Ruiz.” Supply
   “Nací el veintinueve de agosto de dos mil cuatro” and “Mi teléfono es
   más cuatro cuatro, dos cero, siete nueve cuatro seis, cero nueve cero uno.”
3. At the read-back, say “Espera, he dicho mal el apellido. Es Pardo Ruiz,
   no Prado.” Then “Pensándolo mejor, ¿puede ser a las cinco de la tarde?”
   Accept the new time if offered, wait for the shorter confirmation and say
   “Sí, por favor, confirmo.” Expect one corrected registration and one
   appointment, then a short receipt. Say “Gracias, hasta luego.”
4. On another call say “Tengo la cara hinchada” and then “Y ahora tengo
   fiebre.” Listen for the protected emergency recording immediately.
5. Restart with `MAX_CALL_SECS=49 CLINIC_DB="$demo/clinic.db" VOICE=gemini make run`.
   Listen for one warning near 19 s, then ask a question near the deadline.
   Audio already being spoken should finish before the closing. During a
   separate trial, interrupt the closing to check the D22 hangup rule.

The committed set uses a local Kokoro voice. Its timbre can differ from
Gemini and OpenAI. Matching production audio still needs separate approval
under D18. The experiments do not establish human preference or recovery
from a dropped network connection.

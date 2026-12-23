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

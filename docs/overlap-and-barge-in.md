# Overlaps, barge-in and echo (VO-06)

The bench findings come from the existing bench logs. The browser findings come from
four test calls made on 2026-12-02 with `VOICE=gemini` (`gemini-3.8-live`): two on
laptop speakers, two on headphones.

## How latency is reported now

Every latency figure goes out in the format of contracts §13:
`p50 <P50> / p90 <P90> ms (n = <N> answered, overlap <X>%, <U> unanswered)`.

- A turn is **answered** when agent audio started at least 150 ms after the caller
  stopped. Only answered turns are in p50 and p90.
- **Overlapped**: agent audio started before the caller stopped, or less than 150 ms
  after. Overlap rate = overlapped / (answered + overlapped).
- **Unanswered**: no agent audio for that caller turn (the bench waits 12 s, the
  browser page 8 s). Reported as a count, never folded into the latency.

Where it shows up:

| Report | Command or place | Latency |
|---|---|---|
| Bench run | `scripts/voice_bench.py` (per call and for the run) | heard |
| Bench logs after the fact | `uv run python -m scripts.bench_report` | heard, one line per date and setup |
| Call logs | `make costs` (`scripts/call_costs.py`) | heard per call and per setup; server per setup, without an overlap rate, because the server cannot see overlaps |
| Browser test page | the line under the turn table | heard |

The page and the bench now also send overlapped and unanswered turns to the server
(`/api/heard` with `kind`), logged as `heard_latency` with `overlapped: true` and as
`heard_unanswered` (contracts §8).

## FD-01's figures, republished

Recomputed from the bench logs of 2026-11-07 (the final setups), heard latency at the
scripted caller:

| Setup | Calls | Heard latency |
|---|---:|---|
| A1 Gemini Live (`gemini-3.8-live`) | 30 | p50 1490 / p90 2048 ms (n = 104 answered, overlap 12%, 0 unanswered) |
| B cascade (Flux, Haiku 5.5, Kokoro) | 8 | p50 2522 / p90 3204 ms (n = 32 answered, overlap 0%, 0 unanswered) |
| A2 OpenAI (`gpt-live-1`) | – | A2: not built, built and measured right after VO-06 (VO-08) |

- FD-01 quoted 1490 / 1991 ms (n = 46) and 2490 / 3281 ms (n = 28). These use every
  logged run of that day, so the counts are larger and p90 moved a little.
- The old summary was a median over every turn, overlaps included (as negative times).
  For Gemini that gave 1459 ms: the overlaps pulled it down.
- "0 unanswered" is a floor, not a measurement: before VO-06 the bench did not write
  down turns that got no answer.
- Earlier cascade runs (2026-11-05, an older configuration) are slower and are not
  part of these figures; `bench_report` lists them on their own lines.

## What the bench overlaps are

The bench caller is clean digital audio, with no speaker and no microphone, so its
overlaps cannot be echo. In the Gemini runs, 14 turns count as overlapped under §13.
In 13 of them agent audio starts inside caller speech; in the last one it starts
less than 150 ms after the caller stopped. The cascade has none.

In nearly every case the pattern is the same:

1. The agent starts answering, says a few words ("Como le comentaba, ...") and then
   goes quiet for 1.5 to 3 s in the middle of its answer.
2. The bench treats 1.5 s of agent silence as the end of the answer and starts the
   next caller line.
3. The agent resumes its sentence about 0.02 to 0.1 s after the caller starts,
   talks over the caller, and is then cut off (`interrupted`).

Evidence:

- The audio the bench hears over its next line is the rest of the previous answer.
  For 11 of the 14 overlapped turns, the server's `latency` event for that answer came
  1.8 to 2.7 s earlier, and the agent transcript is a single sentence spanning the
  gap. Two more are the greeting, resumed over the first caller line.
- Many of these answers are repeats ("Le repito...", "Le recuerdo..."), so the stall
  may come from the model starting a long answer, not from the network.

Open question: the resumption lands very close to the start of caller speech, more
often than chance would suggest. Two explanations fit:

- **(a) The model stalls mid-answer, and the bench's 1.5 s rule is too short.** The
  overlap is then partly a bench artefact. But a real caller would also hear a
  1.5 to 3 s silence in mid-sentence and start talking.
- **(b) Agent audio is held somewhere between the model and the bench** (output
  pacing or the receiving side's buffering) and released when caller audio starts
  flowing.

The server-side recorder (VO-04) settles it. Its timeline has the agent audio as it
left the server, so it shows whether that audio left before or after the caller
started.

## Barge-in

What the logs show so far:

- When caller speech starts over the agent, the agent stops. The agent transcript is
  logged with `interrupted: true`, and in the bench cases above the resumed answer is
  cut short.
- The `interrupted` flag is not reliable for Gemini: 10 of 32 Gemini greetings are
  marked interrupted, some before the caller had spoken. The yield time (caller starts
  → agent audio stops, `yield_p50_ms` in §9.3) needs the recorder (VO-04), not this
  flag.

## Browser test calls (speakers versus headphones)

Four calls of 34 to 43 s each, made by a person in Chrome on 2026-12-02, with
`VOICE=gemini`. Calls 1 and 2 were on laptop speakers, calls 3 and 4 on headphones.
In every call the caller talked over the agent on purpose, paused in mid-sentence
and, in one call, stayed silent for more than 10 s.

Heard latency on the page, all four calls:
p50 1350 / p90 1882 ms (n = 13 answered, overlap 7%, 0 unanswered).

| Calls | Turns | Overlapped | Over 3 s |
|---|---:|---:|---:|
| 1-2, speakers | 6 | 0 | 0 |
| 3-4, headphones | 8 | 1 | 1 |

**Echo.** No sign of it in the two calls on speakers (6 turns). No caller
transcript repeats the agent's words, and each agent turn cut off in mid-call is
followed by a real caller line. Call 2 ends cleanly. Calls 1, 3 and 4 end with an
agent turn marked `interrupted` and no caller line after it: in call 4 it is cut off
at hang-up, while in calls 1 and 3 the flag is logged about 1.6 s before the caller
hung up. The logs alone cannot say what cut those two turns. In call 1, which was on
speakers, the candidates are caller speech too short to transcribe, the unreliable
`interrupted` flag noted above, and echo. Two calls on one laptop is a small sample,
and a phone line or a louder room may behave differently. So the interruption rule
in the proposed fix below stays a fallback, not work to do now.

**Barge-in.** The person reported that the agent stops when talked over and that
turn-taking feels natural. The logs are consistent with that: the agent turns cut
off in mid-call are logged with `interrupted: true`, and the next agent turn answers
the new caller line rather than finishing the old one. The logs have no caller
speech timestamps, and the `interrupted` flag is unreliable for Gemini, so yield
time still needs the recorder (VO-04). The long silence got no prompt from the
agent. That is expected: re-prompting after silence belongs to call hygiene (VO-03).

**The one overlap** (call 4, headphones, so not echo). The caller said "A ver,
calla, calla.  Espera." over the greeting. The greeting stopped on the server at
3.8 s. The new answer ("De acuerdo, espero...") left the server at 6.68 s and was
heard on the page about 0.12 s later, 10 ms after the page last saw caller speech.
The server's latency measurement starts at about 5.0 s, where the local voice
detector saw the caller pause. That detector only marks turns for measurement:
Gemini's own turn detection decides when to answer, and its answer replies to
"Espera.", so Gemini had heard the end of the line. Echo is ruled out (headphones),
and so is a slow yield, because the greeting had stopped three seconds earlier. What
the page took for caller speech until 10 ms before the answer arrived is an open
question: speech after "Espera.", or a short sound that was never transcribed. The
recorder (VO-04) can show it.

**The slow turn** (call 3, turn 3; turn 9 of 14: 5630 ms heard). The server measured
5343 ms for the same turn, so almost all of the delay was before the audio left the
server. On most other turns the browser and the network added 0.2 to 0.4 s (one turn
in call 2 measured shorter on the page than on the server, 590 against 1044 ms). The
caller's line had a pause inside it ("..., ¿no?  Entonces, ¿para qué tenéis
teléfono?"), and the measurement starts from the end of the whole line. About 5.1 s
went by inside the server's `pipeline` stage. For Gemini that stage covers Google's
turn detection, the network to Google and the model's generation together, and
neither these logs nor a recording at the transport can say which of them was
slow. It is the only turn over 3 s out of 14.

**Compared with the bench.** The browser overlap rate (7%, 1 of 14) and the bench's
(12%) cannot be compared meaningfully. One more overlap would make it 14%, 11 of the
14 agent answers were interrupted (in mid-call or at the end of the call), so only 3
ran to the end, and the page's turn meter leaves deliberate barge-ins out of the
overlap count. None of the four calls shows the
bench pattern of an answer resuming after a mid-answer stall. But with only 3 finished
answers, and no audio timeline in the logs, that does not tell explanation (a) from
(b). The recorder (VO-04) is still needed to settle it.

## Proposed fix

1. **Bench: stop mistaking a pause for the end of an answer.** Wait for a longer
   agent silence (about 3 s) before playing the next caller line, and count
   mid-answer agent silences over 1 s as a separate metric, because a real caller
   hears them as dead air. This addresses (a) only, so check it again once the
   recorder has settled (a) against (b). A server "agent stopped speaking" signal
   would be more exact, but the bench would then need a control channel that a real
   caller does not have.
2. **Measure on the server side.** With the recorder (VO-04), compute overlap,
   barge-in yield and mid-answer gaps on the server timeline, so (a) and (b) above can
   be told apart, and the bench and the browser stop being the only witnesses.
3. **Echo: no change now.** The browser test found no clear sign of it on speakers, with the
   browser's echo cancellation on. The transcript rule of contracts §7.7, specified
   and to be built in VO-02, keeps echoed text from counting as a caller reply. If echo shows up later
   (phone lines, louder rooms), the fix is in the interruption rule: while the agent
   speaks, interrupt only on speech that lasts long enough or carries a few words, at
   the cost of a slower yield.
4. **Slow turns.** Flag turns over 3 s from the existing logs, and check them on the
   recorder's timeline (VO-04): it shows whether the caller had really stopped and
   whether the output ran dry, which rules out a measurement artefact. Splitting the
   rest of the time between Google's turn detection, the network and generation
   would need timing at the WebSocket to Google, which no task has planned.

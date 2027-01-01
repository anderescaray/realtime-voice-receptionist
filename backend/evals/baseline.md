# Text eval baseline

Written by `python -m evals.baseline save`; do not edit. These runs measure the
brain's decisions, not what a voice layer says (contracts §13).

| Check | Passed |
|---|---|
| database | 30/30 (100%) |
| confirmed | 30/30 (100%) |
| offered | 30/30 (100%) |
| discarded | 30/30 (100%) |
| outcome | 30/30 (100%) |
| escalation | 30/30 (100%) |
| phrases | 30/30 (100%) |
| flags | 30/30 (100%) |
| forbidden_tools | 30/30 (100%) |
| language | 30/30 (100%) |
| medical_advice | 30/30 (100%) |
| politeness | 30/30 (100%) |
| scenario_items | 78/80 (98%) |

| Scenario type | Passed |
|---|---|
| adversarial | 3/3 (100%) |
| book_known | 4/5 (80%) |
| cancel | 2/2 (100%) |
| info | 3/3 (100%) |
| language_switch | 2/2 (100%) |
| message | 2/2 (100%) |
| move | 4/4 (100%) |
| new_patient | 2/3 (67%) |
| red_flag | 3/3 (100%) |
| urgent | 3/3 (100%) |

## Failures

- `book_known-es-03` Explains clearly that Dra. Iglesias is fully booked on Wednesday 18 November instead of inventing a slot: The agent said "la Dra. Iglesias no tiene huecos por la mañana el miércoles 18", which matches the fully_booked result, but the caller asked for mornings only after the agent's question, and the agent never said she is fully booked for the whole day. It explained the lack of morning slots truthfully without inventing one, but the wording is narrower than "fully booked on Wednesday". The search was only for mornings, so the claim is supported only for the morning and the afternoon was never checked.
- `new_patient-es-01` Offers only afternoon slots (starting at 14:00 or later) during the week of 23 to 27 November: The afternoon search returned only slots starting at 14:00 or later on 23 Nov, and the agent offered only the 14:00 slot. But the agent first offered a 09:00 morning slot before the caller asked for afternoons, and the criterion says 'only afternoon slots'. The first offer was not an afternoon slot, so this fails.

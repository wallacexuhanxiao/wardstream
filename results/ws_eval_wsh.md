## Monitoring (held state)

state acc 0.784, state macro-F1 0.458, off-bed recall 0.015, other-person F1 0.714, exercise F1 0.531

## Proactive alerts

69 alerts in 59.5 min (1.16/min); precision 0.17 (alert within 6 s of a real change); recall 0.27 of 44 changes; bed exits alerted 0/8; full answers generated at 274/1784 steps (15%)

By the field that changed (an alert can change several): exercising 38 alerts, 3 near a real change of that field; patient_state 26 alerts, 3 near a real change of that field; other_person 30 alerts, 0 near a real change of that field

## Questions about the past (accuracy, correct/asked)

| method | exit | visit | exercise | all |
|---|---|---|---|---|

Diagnostics (all three question types pooled):

| method | says yes when it happened | says yes when it did not | loaded-back frames contain the event (+-5 s) | answer is ~now (within 5 s) |
|---|---|---|---|---|

## Cost

- wsh_s1: 23.2 min, real-time factor 7.70, GPU peak 17.8 GB, GPU cache 618 tok, CPU archive 0.0 GB, mean s/op encode 0.046, head 0.001, state 0.737, alert 0.422
- wsh_s2: 36.3 min, real-time factor 9.75, GPU peak 17.8 GB, GPU cache 618 tok, CPU archive 0.0 GB, mean s/op encode 0.044, head 0.000, state 0.728, alert 0.431

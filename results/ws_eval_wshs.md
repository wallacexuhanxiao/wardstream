## Monitoring (held state)

state acc 0.768, state macro-F1 0.458, off-bed recall 0.067, other-person F1 0.733, exercise F1 0.522

## Proactive alerts

107 alerts in 59.5 min (1.80/min); precision 0.28 (alert within 6 s of a real change); recall 0.61 of 44 changes; bed exits alerted 3/8; full answers generated at 193/1784 steps (11%)

By the field that changed (an alert can change several): exercising 48 alerts, 3 near a real change of that field; patient_state 44 alerts, 11 near a real change of that field; other_person 32 alerts, 1 near a real change of that field

## Questions about the past (accuracy, correct/asked)

| method | exit | visit | exercise | all |
|---|---|---|---|---|

Diagnostics (all three question types pooled):

| method | says yes when it happened | says yes when it did not | loaded-back frames contain the event (+-5 s) | answer is ~now (within 5 s) |
|---|---|---|---|---|

## Cost

- wshs_s1: 23.2 min, real-time factor 9.08, GPU peak 17.8 GB, GPU cache 618 tok, CPU archive 0.0 GB, mean s/op encode 0.045, head 0.000, state 0.752, alert 0.409
- wshs_s2: 36.3 min, real-time factor 10.46, GPU peak 17.8 GB, GPU cache 618 tok, CPU archive 0.0 GB, mean s/op encode 0.044, head 0.000, state 0.730, alert 0.433

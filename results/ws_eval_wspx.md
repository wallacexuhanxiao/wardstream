## Monitoring (held state)

state acc 0.865, state macro-F1 0.702, off-bed recall 0.515, other-person F1 0.785, exercise F1 0.565

## Proactive alerts

36 alerts in 59.5 min (0.61/min); precision 0.39 (alert within 6 s of a real change); recall 0.65 of 20 changes; bed exits alerted 8/8; full answers generated at 309/1784 steps (17%)

By the field that changed (an alert can change several): patient_state 36 alerts, 14 near a real change of that field

Alerts by wake-up source (an alert can have several): detector 27 alerts, 11 near a real change; diff 5 alerts, 3 near a real change; head 10 alerts, 3 near a real change

Announced changes by who proposed them: detector 21, 9 near a real change of that field; vlm 15, 5 near a real change of that field

Checks before speaking: accepted 36 (14 near a real change of that field); rejected 53 (5 near a real change of that field), of which the VLM said no to 46 (5 near a real change of that field) and the detector disagreed with 32 (4 near a real change of that field)

## Questions about the past (accuracy, correct/asked)

| method | exit | visit | exercise | all |
|---|---|---|---|---|

Diagnostics (all three question types pooled):

| method | says yes when it happened | says yes when it did not | loaded-back frames contain the event (+-5 s) | answer is ~now (within 5 s) |
|---|---|---|---|---|

## Cost

- wspx_s1: 23.2 min, real-time factor 6.14, GPU peak 17.8 GB, GPU cache 739 tok, CPU archive 0.0 GB, mean s/op encode 0.050, head 0.000, state 0.742, verify 0.029, alert 0.289
- wspx_s2: 36.3 min, real-time factor 11.24, GPU peak 17.8 GB, GPU cache 739 tok, CPU archive 0.0 GB, mean s/op encode 0.044, head 0.000, state 0.742, verify 0.027, alert 0.259

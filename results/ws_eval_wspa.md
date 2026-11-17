## Monitoring (held state)

state acc 0.865, state macro-F1 0.702, off-bed recall 0.515, other-person F1 0.785, exercise F1 0.565

## Proactive alerts

124 alerts in 59.5 min (2.08/min); precision 0.27 (alert within 6 s of a real change); recall 0.55 of 44 changes; bed exits alerted 8/8; full answers generated at 309/1784 steps (17%)

By the field that changed (an alert can change several): other_person 54 alerts, 4 near a real change of that field; exercising 43 alerts, 3 near a real change of that field; patient_state 46 alerts, 18 near a real change of that field

Alerts by wake-up source (an alert can have several): (none) 14 alerts, 1 near a real change; detector 71 alerts, 21 near a real change; diff 18 alerts, 7 near a real change; head 33 alerts, 9 near a real change

Announced changes by who proposed them: detector 65, 16 near a real change of that field; vlm 78, 9 near a real change of that field

Checks before speaking: accepted 143 (25 near a real change of that field); rejected 115 (5 near a real change of that field), of which the VLM said no to 94 (5 near a real change of that field) and the detector disagreed with 59 (3 near a real change of that field)

## Questions about the past (accuracy, correct/asked)

| method | exit | visit | exercise | all |
|---|---|---|---|---|

Diagnostics (all three question types pooled):

| method | says yes when it happened | says yes when it did not | loaded-back frames contain the event (+-5 s) | answer is ~now (within 5 s) |
|---|---|---|---|---|

## Cost

- wspa_s1: 23.2 min, real-time factor 4.30, GPU peak 17.8 GB, GPU cache 739 tok, CPU archive 0.0 GB, mean s/op encode 0.073, head 0.000, state 0.940, verify 0.031, alert 0.387
- wspa_s2: 36.3 min, real-time factor 7.47, GPU peak 17.8 GB, GPU cache 739 tok, CPU archive 0.0 GB, mean s/op encode 0.070, head 0.000, state 0.932, verify 0.033, alert 0.377

## Monitoring (held state)

state acc 0.865, state macro-F1 0.702, off-bed recall 0.515, other-person F1 0.785, exercise F1 0.565

## Proactive alerts

188 alerts in 59.5 min (3.16/min); precision 0.22 (alert within 6 s of a real change); recall 0.73 of 44 changes; bed exits alerted 8/8; full answers generated at 309/1784 steps (17%)

By the field that changed (an alert can change several): other_person 97 alerts, 4 near a real change of that field; exercising 60 alerts, 4 near a real change of that field; patient_state 83 alerts, 18 near a real change of that field

Alerts by wake-up source (an alert can have several): (none) 19 alerts, 2 near a real change; detector 103 alerts, 21 near a real change; diff 25 alerts, 9 near a real change; head 58 alerts, 15 near a real change

Announced changes by who proposed them: detector 101, 14 near a real change of that field; vlm 139, 12 near a real change of that field

Checks before speaking: accepted 240 (26 near a real change of that field); rejected 0 (0 near a real change of that field), of which the VLM said no to 0 (0 near a real change of that field) and the detector disagreed with 0 (0 near a real change of that field)

## Questions about the past (accuracy, correct/asked)

| method | exit | visit | exercise | all |
|---|---|---|---|---|

Diagnostics (all three question types pooled):

| method | says yes when it happened | says yes when it did not | loaded-back frames contain the event (+-5 s) | answer is ~now (within 5 s) |
|---|---|---|---|---|

## Cost

- wspn_s1: 23.2 min, real-time factor 4.19, GPU peak 17.8 GB, GPU cache 739 tok, CPU archive 0.0 GB, mean s/op encode 0.072, head 0.000, state 0.937, alert 0.395
- wspn_s2: 36.3 min, real-time factor 7.25, GPU peak 17.8 GB, GPU cache 739 tok, CPU archive 0.0 GB, mean s/op encode 0.071, head 0.000, state 0.924, alert 0.392

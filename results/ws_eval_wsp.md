## Monitoring (held state)

state acc 0.873, state macro-F1 0.708, off-bed recall 0.441, other-person F1 0.812, exercise F1 0.691

## Proactive alerts

194 alerts in 59.5 min (3.26/min); precision 0.25 (alert within 6 s of a real change); recall 0.80 of 44 changes; bed exits alerted 8/8; full answers generated at 1442/1784 steps (81%)

By the field that changed (an alert can change several): exercising 92 alerts, 5 near a real change of that field; patient_state 76 alerts, 22 near a real change of that field; other_person 53 alerts, 4 near a real change of that field

## Questions about the past (accuracy, correct/asked)

| method | exit | visit | exercise | all |
|---|---|---|---|---|
| window | 0.29 (4/14) | 0.36 (5/14) | 0.00 (0/14) | 0.21 (9/42) |
| uniform | 0.29 (4/14) | 0.36 (5/14) | 0.14 (2/14) | 0.26 (11/42) |
| rekv | 0.21 (3/14) | 0.36 (5/14) | 0.36 (5/14) | 0.31 (13/42) |

Diagnostics (all three question types pooled):

| method | says yes when it happened | says yes when it did not | loaded-back frames contain the event (+-5 s) | answer is ~now (within 5 s) |
|---|---|---|---|---|
| window | 7/32 | 2/10 | - | 9/42 |
| uniform | 16/32 | 3/10 | 15/32 | 17/42 |
| rekv | 25/32 | 5/10 | 20/32 | 14/42 |

## Cost

- wsp_s1: 23.2 min, real-time factor 1.25, GPU peak 18.8 GB, GPU cache 739 tok, CPU archive 28.2 GB, mean s/op encode 0.144, trigger 0.050, state 1.317, alert 0.713, qa_window 0.572, qa_rekv 0.878, qa_uniform 0.828
- wsp_s2: 36.3 min, real-time factor 1.36, GPU peak 19.2 GB, GPU cache 739 tok, CPU archive 44.4 GB, mean s/op encode 0.140, trigger 0.050, state 1.280, alert 0.667, qa_window 0.520, qa_rekv 0.845, qa_uniform 0.812

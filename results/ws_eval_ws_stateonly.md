## Monitoring (held state)

state acc 0.743, state macro-F1 0.450, off-bed recall 0.081, other-person F1 0.777, exercise F1 0.685

## Proactive alerts

98 alerts in 59.5 min (1.65/min); precision 0.12 (alert within 6 s of a real change); recall 0.40 of 20 changes; bed exits alerted 3/8; full answers generated at 1411/1784 steps (79%)

By the field that changed (an alert can change several): patient_state 98 alerts, 12 near a real change of that field

## Questions about the past (accuracy, correct/asked)

| method | exit | visit | exercise | all |
|---|---|---|---|---|
| window | 0.21 (3/14) | 0.50 (7/14) | 0.00 (0/14) | 0.24 (10/42) |
| uniform | 0.14 (2/14) | 0.21 (3/14) | 0.21 (3/14) | 0.19 (8/42) |
| rekv | 0.00 (0/14) | 0.21 (3/14) | 0.07 (1/14) | 0.10 (4/42) |

Diagnostics (all three question types pooled):

| method | says yes when it happened | says yes when it did not | loaded-back frames contain the event (+-5 s) | answer is ~now (within 5 s) |
|---|---|---|---|---|
| window | 6/32 | 1/10 | - | 7/42 |
| uniform | 21/32 | 6/10 | 15/32 | 22/42 |
| rekv | 26/32 | 10/10 | 12/32 | 17/42 |

## Cost

- ws_s1: 23.2 min, real-time factor 2.31, GPU peak 18.7 GB, GPU cache 618 tok, CPU archive 24.7 GB, mean s/op encode 0.058, trigger 0.026, state 0.756, alert 0.424, qa_window 0.324, qa_rekv 0.605, qa_uniform 0.508
- ws_s2: 36.3 min, real-time factor 2.50, GPU peak 19.2 GB, GPU cache 618 tok, CPU archive 38.7 GB, mean s/op encode 0.057, trigger 0.026, state 0.751, alert 0.435, qa_window 0.317, qa_rekv 0.508, qa_uniform 0.494

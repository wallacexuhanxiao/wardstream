## Monitoring (held state)

state acc 0.853, state macro-F1 0.640, off-bed recall 0.337, other-person F1 0.795, exercise F1 0.541

## Proactive alerts

217 alerts in 59.5 min (3.65/min); precision 0.21 (alert within 6 s of a real change); recall 0.80 of 44 changes; bed exits alerted 8/8; full answers generated at 1416/1784 steps (79%)

By the field that changed (an alert can change several): other_person 79 alerts, 2 near a real change of that field; exercising 105 alerts, 11 near a real change of that field; patient_state 69 alerts, 15 near a real change of that field

## Questions about the past (accuracy, correct/asked)

| method | exit | visit | exercise | all |
|---|---|---|---|---|
| window | 0.29 (4/14) | 0.36 (5/14) | 0.00 (0/14) | 0.21 (9/42) |
| uniform | 0.29 (4/14) | 0.21 (3/14) | 0.21 (3/14) | 0.24 (10/42) |
| rekv | 0.36 (5/14) | 0.50 (7/14) | 0.21 (3/14) | 0.36 (15/42) |

Diagnostics (all three question types pooled):

| method | says yes when it happened | says yes when it did not | loaded-back frames contain the event (+-5 s) | answer is ~now (within 5 s) |
|---|---|---|---|---|
| window | 6/32 | 2/10 | - | 8/42 |
| uniform | 11/32 | 4/10 | 15/32 | 12/42 |
| rekv | 24/32 | 4/10 | 21/32 | 9/42 |

## Cost

- wspm_s1: 23.2 min, real-time factor 1.21, GPU peak 18.8 GB, GPU cache 770 tok, CPU archive 28.2 GB, mean s/op encode 0.139, trigger 0.050, state 1.295, alert 0.658, qa_window 0.560, qa_rekv 0.826, qa_uniform 0.801
- wspm_s2: 36.3 min, real-time factor 1.42, GPU peak 19.2 GB, GPU cache 770 tok, CPU archive 44.4 GB, mean s/op encode 0.143, trigger 0.051, state 1.306, alert 0.631, qa_window 0.522, qa_rekv 0.858, qa_uniform 0.797

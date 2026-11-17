## Monitoring (held state)

state acc 0.748, state macro-F1 0.389, off-bed recall 0.067, other-person F1 0.757, exercise F1 0.501

## Proactive alerts

203 alerts in 59.5 min (3.41/min); precision 0.23 (alert within 6 s of a real change); recall 0.91 of 44 changes; bed exits alerted 6/8; full answers generated at 1440/1784 steps (81%)

By the field that changed (an alert can change several): exercising 106 alerts, 9 near a real change of that field; other_person 78 alerts, 4 near a real change of that field; patient_state 74 alerts, 12 near a real change of that field

## Questions about the past (accuracy, correct/asked)

| method | exit | visit | exercise | all |
|---|---|---|---|---|
| window | 0.29 (4/14) | 0.50 (7/14) | 0.00 (0/14) | 0.26 (11/42) |
| uniform | 0.29 (4/14) | 0.21 (3/14) | 0.07 (1/14) | 0.19 (8/42) |
| rekv | 0.29 (4/14) | 0.29 (4/14) | 0.29 (4/14) | 0.29 (12/42) |

Diagnostics (all three question types pooled):

| method | says yes when it happened | says yes when it did not | loaded-back frames contain the event (+-5 s) | answer is ~now (within 5 s) |
|---|---|---|---|---|
| window | 4/32 | 0/10 | - | 4/42 |
| uniform | 22/32 | 4/10 | 15/32 | 18/42 |
| rekv | 30/32 | 7/10 | 16/32 | 14/42 |

## Cost

- wsm_s1: 23.2 min, real-time factor 1.19, GPU peak 18.7 GB, GPU cache 649 tok, CPU archive 24.7 GB, mean s/op encode 0.136, trigger 0.047, state 1.298, alert 0.765, qa_window 0.578, qa_rekv 0.980, qa_uniform 0.968
- wsm_s2: 36.3 min, real-time factor 1.40, GPU peak 19.2 GB, GPU cache 649 tok, CPU archive 38.7 GB, mean s/op encode 0.141, trigger 0.049, state 1.289, alert 0.765, qa_window 0.531, qa_rekv 0.961, qa_uniform 0.867

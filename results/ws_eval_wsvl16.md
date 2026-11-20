## Monitoring (held state)

state acc 0.857, state macro-F1 0.709, off-bed recall 0.615, other-person F1 0.800, exercise F1 0.608

## Proactive alerts

37 alerts in 59.5 min (0.62/min); precision 0.38 (alert within 6 s of a real change); recall 0.60 of 20 changes; bed exits alerted 8/8; full answers generated at 309/1784 steps (17%)

By the field that changed (an alert can change several): patient_state 37 alerts, 14 near a real change of that field

Alerts by wake-up source (an alert can have several): detector 27 alerts, 11 near a real change; diff 4 alerts, 3 near a real change; head 13 alerts, 4 near a real change

Announced changes by who proposed them: detector 21, 9 near a real change of that field; vlm 16, 5 near a real change of that field

Checks before speaking: accepted 37 (14 near a real change of that field); rejected 33 (2 near a real change of that field), of which the VLM said no to 29 (2 near a real change of that field) and the detector disagreed with 16 (2 near a real change of that field)

## Questions about the past (accuracy, correct/asked)

| method | exit | visit | exercise | all |
|---|---|---|---|---|

Diagnostics (all three question types pooled):

| method | says yes when it happened | says yes when it did not | loaded-back frames contain the event (+-5 s) | answer is ~now (within 5 s) |
|---|---|---|---|---|

## Cost

- wsvl16_s1: 23.2 min, real-time factor 17.44, vllm 0.11.0, GPU reserved 50.0 GB, mean s/op state 0.363, verify 0.025, alert 0.113
- wsvl16_s2: 36.3 min, real-time factor 40.13, vllm 0.11.0, GPU reserved 50.0 GB, mean s/op state 0.390, verify 0.027, alert 0.111

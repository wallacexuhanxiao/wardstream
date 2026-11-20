## Monitoring (held state)

state acc 0.858, state macro-F1 0.713, off-bed recall 0.6, other-person F1 0.812, exercise F1 0.572

## Proactive alerts

38 alerts in 59.5 min (0.64/min); precision 0.34 (alert within 6 s of a real change); recall 0.65 of 20 changes; bed exits alerted 8/8; full answers generated at 309/1784 steps (17%)

By the field that changed (an alert can change several): patient_state 38 alerts, 13 near a real change of that field

Alerts by wake-up source (an alert can have several): (none) 1 alerts, 0 near a real change; detector 25 alerts, 10 near a real change; diff 6 alerts, 3 near a real change; head 13 alerts, 4 near a real change

Announced changes by who proposed them: detector 18, 8 near a real change of that field; vlm 20, 5 near a real change of that field

Checks before speaking: accepted 38 (13 near a real change of that field); rejected 44 (5 near a real change of that field), of which the VLM said no to 35 (4 near a real change of that field) and the detector disagreed with 20 (3 near a real change of that field)

## Questions about the past (accuracy, correct/asked)

| method | exit | visit | exercise | all |
|---|---|---|---|---|

Diagnostics (all three question types pooled):

| method | says yes when it happened | says yes when it did not | loaded-back frames contain the event (+-5 s) | answer is ~now (within 5 s) |
|---|---|---|---|---|

## Cost

- wsvl8_s1: 23.2 min, real-time factor 19.53, vllm 0.11.0, GPU reserved 50.0 GB, mean s/op state 0.316, verify 0.020, alert 0.118
- wsvl8_s2: 36.3 min, real-time factor 45.65, vllm 0.11.0, GPU reserved 50.0 GB, mean s/op state 0.332, verify 0.022, alert 0.118

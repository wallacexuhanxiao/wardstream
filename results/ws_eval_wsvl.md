## Monitoring (held state)

state acc 0.853, state macro-F1 0.656, off-bed recall 0.341, other-person F1 0.804, exercise F1 0.520

## Proactive alerts

40 alerts in 59.5 min (0.67/min); precision 0.30 (alert within 6 s of a real change); recall 0.55 of 20 changes; bed exits alerted 8/8; full answers generated at 309/1784 steps (17%)

By the field that changed (an alert can change several): patient_state 40 alerts, 12 near a real change of that field

Alerts by wake-up source (an alert can have several): detector 26 alerts, 9 near a real change; diff 6 alerts, 3 near a real change; head 14 alerts, 3 near a real change

Announced changes by who proposed them: detector 20, 7 near a real change of that field; vlm 20, 5 near a real change of that field

Checks before speaking: accepted 40 (12 near a real change of that field); rejected 39 (8 near a real change of that field), of which the VLM said no to 31 (6 near a real change of that field) and the detector disagreed with 27 (4 near a real change of that field)

## Questions about the past (accuracy, correct/asked)

| method | exit | visit | exercise | all |
|---|---|---|---|---|

Diagnostics (all three question types pooled):

| method | says yes when it happened | says yes when it did not | loaded-back frames contain the event (+-5 s) | answer is ~now (within 5 s) |
|---|---|---|---|---|

## Cost

- wsvl_s1: 23.2 min, real-time factor 21.66, vllm 0.11.0, GPU reserved 50.0 GB, mean s/op state 0.284, verify 0.018, alert 0.111
- wsvl_s2: 36.3 min, real-time factor 52.01, vllm 0.11.0, GPU reserved 50.0 GB, mean s/op state 0.291, verify 0.022, alert 0.105

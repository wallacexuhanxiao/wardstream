| stream | engine | real-time factor | run s | per call: state / check / alert (s) | time in frame encoding / state / checks / alerts (s) | VLM calls | checks | alerts | GPU |
|---|---|---|---|---|---|---|---|---|---|
| s1 | ours (transformers, KV reuse) | 6.14 | 227 | 0.742 / 0.029 / 0.289 | 70 / 142 / 2 / 6 | 191 | 58 | 22 | 17.8 GB (allocated) |
| s1 | vllm 0.11.0 | 21.66 | 64 | 0.284 / 0.018 / 0.111 | 0 / 54 / 1 / 3 | 191 | 57 | 24 | 50.0 GB (reserved by vLLM) |
| s2 | ours (transformers, KV reuse) | 11.24 | 194 | 0.742 / 0.027 / 0.259 | 95 / 87 / 1 / 4 | 118 | 31 | 14 | 17.8 GB (allocated) |
| s2 | vllm 0.11.0 | 52.01 | 42 | 0.291 / 0.022 / 0.105 | 0 / 34 / 0 / 2 | 118 | 22 | 16 | 50.0 GB (reserved by vLLM) |

| stream | steps where both called | same patient_state | same other_person | same exercising | same JSON (3 fields) |
|---|---|---|---|---|---|
| s1 | 191 (ours 191, vLLM 191) | 0.91 | 0.88 | 0.92 | 0.74 |
| s2 | 118 (ours 118, vLLM 118) | 0.86 | 0.90 | 0.91 | 0.74 |

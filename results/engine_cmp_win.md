| stream | engine | real-time factor | run s | per call: state / check / alert (s) | time in frame encoding / state / checks / alerts (s) | VLM calls | checks | alerts | GPU |
|---|---|---|---|---|---|---|---|---|---|
| s1 | ours (transformers, KV reuse) | 6.14 | 227 | 0.742 / 0.029 / 0.289 | 70 / 142 / 2 / 6 | 191 | 58 | 22 | 17.8 GB (allocated) |
| s1 | vllm 0.11.0 | 19.53 | 71 | 0.316 / 0.020 / 0.118 | 0 / 60 / 1 / 3 | 191 | 56 | 23 | 50.0 GB (reserved by vLLM) |
| s2 | ours (transformers, KV reuse) | 11.24 | 194 | 0.742 / 0.027 / 0.259 | 95 / 87 / 1 / 4 | 118 | 31 | 14 | 17.8 GB (allocated) |
| s2 | vllm 0.11.0 | 45.65 | 48 | 0.332 / 0.022 / 0.118 | 0 / 39 / 1 / 2 | 118 | 28 | 15 | 50.0 GB (reserved by vLLM) |
| s1 | ours (transformers, KV reuse) | 6.14 | 227 | 0.742 / 0.029 / 0.289 | 70 / 142 / 2 / 6 | 191 | 58 | 22 | 17.8 GB (allocated) |
| s1 | vllm 0.11.0 | 17.44 | 80 | 0.363 / 0.025 / 0.113 | 0 / 69 / 1 / 3 | 191 | 43 | 23 | 50.0 GB (reserved by vLLM) |
| s2 | ours (transformers, KV reuse) | 11.24 | 194 | 0.742 / 0.027 / 0.259 | 95 / 87 / 1 / 4 | 118 | 31 | 14 | 17.8 GB (allocated) |
| s2 | vllm 0.11.0 | 40.13 | 54 | 0.390 / 0.027 / 0.111 | 0 / 46 / 1 / 2 | 118 | 29 | 14 | 50.0 GB (reserved by vLLM) |

| stream | steps where both called | same patient_state | same other_person | same exercising | same JSON (3 fields) |
|---|---|---|---|---|---|
| s1 | 191 (ours 191, vLLM 191) | 0.88 | 0.88 | 0.91 | 0.71 |
| s2 | 118 (ours 118, vLLM 118) | 0.86 | 0.90 | 0.90 | 0.72 |
| s1 | 191 (ours 191, vLLM 191) | 0.83 | 0.88 | 0.89 | 0.64 |
| s2 | 118 (ours 118, vLLM 118) | 0.87 | 0.89 | 0.90 | 0.70 |

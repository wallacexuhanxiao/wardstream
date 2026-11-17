# Informative head (MMDuet-style, frozen Qwen3-VL-8B, linear layer only)

3568 frames (3341 labelled, 160 positive = 0..3 s after one of 44 changes), 31 clips in 5 clip folds. Each clip is scored by the head that did not see it. C and threshold chosen on training folds only.

| fold | C | sum threshold |
|---|---|---|
| 0 | 0.001 | 0.7 |
| 1 | 0.001 | 0.7 |
| 2 | 0.001 | 1.0 |
| 3 | 0.001 | 1.1 |
| 4 | 0.001 | 0.5 |
| all (deploy) | 0.001 | 1.4 |

Trigger alone (before the full answer and the debounce). A fire is correct when a change lies within +-6 s; positives in the AP column are frames 0..3 s after a change; chance AP = 0.048.

| trigger | AP (even seconds) | AUROC | fires at % of 2 s steps | fires / min | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| trained head (cross-fitted) | 0.132 | 0.766 | 10% | 3.09 | 0.24 | 0.70 | 0.36 |
| zero-shot Yes/No (P(Yes) >= 0.5) | 0.151 | 0.783 | 77% | 23.12 | 0.16 | 1.00 | 0.28 |

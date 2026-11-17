# Informative head (MMDuet-style, frozen Qwen3-VL-8B, linear layer only)

3568 frames (3341 labelled, 160 positive = 0..3 s after one of 44 changes), 31 clips in 5 clip folds. Each clip is scored by the head that did not see it. C and threshold chosen on training folds only.

| fold | C | sum threshold |
|---|---|---|
| 0 | 0.001 | 1.2 |
| 1 | 0.001 | 1.5 |
| 2 | 0.001 | 1.0 |
| 3 | 0.001 | 1.4 |
| 4 | 0.001 | 0.8 |
| all (deploy) | 0.001 | 0.8 |

Trigger alone (before the full answer and the debounce). A fire is correct when a change lies within +-6 s; positives in the AP column are frames 0..3 s after a change; chance AP = 0.048.

| trigger | AP (even seconds) | AUROC | fires at % of 2 s steps | fires / min | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| trained head (cross-fitted) | 0.248 | 0.772 | 7% | 2.00 | 0.27 | 0.75 | 0.40 |
| zero-shot Yes/No (P(Yes) >= 0.5) | 0.169 | 0.810 | 74% | 22.23 | 0.17 | 1.00 | 0.29 |

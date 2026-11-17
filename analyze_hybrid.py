#!/usr/bin/env python3
"""Offline fast-slow simulation (no GPU needed).

Fast path = the original pipeline (always on, cheap). Slow path = a VLM run that was
called on every window. We replay the stream and only "call" the VLM at a window when
  - hybrid: the fast path changed its output (state / posture / nurse) since the last
    window, or a heartbeat of H seconds expired;
  - periodic: every k-th window, with k chosen to match the hybrid's call budget;
  - gate: the newest frame differs from the last called frame (needs a gated run instead).
Between calls the last VLM answer is held (causal).
"""
import argparse
import json
from pathlib import Path

from evaluate import load_gt, load_baseline, score


def load_windows(run_dir, clip):
    p = Path(run_dir) / clip / "windows.jsonl"
    if not p.exists():
        return None
    return [json.loads(l) for l in open(p)]


def replay(rows, dur, called_mask):
    n = int(dur) + 1
    out = dict(state=[], posture=[], other=[], exercise=[])
    cur = None; j = 0; rows = sorted(rows, key=lambda r: r["t"])
    sel = [r for r, c in zip(rows, called_mask) if c]
    for sec in range(n):
        while j < len(sel) and sel[j]["t"] <= sec + 1e-6:
            cur = sel[j]; j += 1
        r = cur or (sel[0] if sel else rows[0])
        out["state"].append(r["patient_state"])
        out["posture"].append(r["posture"] if r["posture"] in ("supine", "side") else None)
        out["other"].append(int(r["other_person"]))
        out["exercise"].append(int(r["exercising"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", required=True, help="run dir of an ungated VLM run")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--heartbeat", type=float, default=30.0)
    ap.add_argument("--ex-window", type=int, default=0, help="causal smoothing of exercise: past W seconds")
    ap.add_argument("--ex-thr", type=float, default=0.5, help="fraction of the past window that must be exercise")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    gt, ev = load_gt(args.gt)
    man = {m["id"]: m for m in json.load(open(args.manifest))}
    preds = {"vlm_every_window": {}, "hybrid": {}, "periodic_same_budget": {}, "fast_only": {}}
    calls = {"hybrid": 0, "all": 0}
    masks = {}
    for c in gt:
        rows = load_windows(args.vlm, c)
        base = load_baseline(args.baseline, c, man[c]["fps"], man[c]["dur"])
        if rows is None or base is None:
            continue
        rows = sorted(rows, key=lambda r: r["t"])
        dur = man[c]["dur"]
        preds["vlm_every_window"][c] = replay(rows, dur, [True] * len(rows))
        preds["fast_only"][c] = base
        key = lambda t: (base["state"][min(int(t), len(base["state"]) - 1)],
                         base["posture"][min(int(t), len(base["posture"]) - 1)],
                         base["other"][min(int(t), len(base["other"]) - 1)])
        mask = []; last_call = -1e9; prev_t = -1
        for i, r in enumerate(rows):
            t = r["t"]
            changed = any(key(s) != key(s - 1) for s in range(max(1, int(prev_t) + 1), int(t) + 1))
            m = i == 0 or changed or (t - last_call >= args.heartbeat)
            if m:
                last_call = t
            mask.append(m); prev_t = t
        masks[c] = mask
        preds["hybrid"][c] = replay(rows, dur, mask)
        calls["hybrid"] += sum(mask); calls["all"] += len(mask)
    # fusion: geometry (state / posture / other person) from the pipeline, semantics (exercise)
    # from the VLM, and the VLM is only consulted while the pipeline says the patient is on the bed.
    preds["fusion"] = {}; calls["fusion"] = 0
    for c in preds["hybrid"]:
        rows = sorted(load_windows(args.vlm, c), key=lambda r: r["t"])
        base = preds["fast_only"][c]
        # consult the VLM unless the pipeline is sure the patient is off the bed ("unknown" still asks)
        on_bed = [base["state"][min(int(r["t"]), len(base["state"]) - 1)] != "off_bed" for r in rows]
        vlm = replay(rows, man[c]["dur"], on_bed if any(on_bed) else [True] * len(rows))
        n = len(base["state"])
        raw = vlm["exercise"][:n] + [0] * max(0, n - len(vlm["exercise"]))
        if args.ex_window > 0:  # causal: only the past W seconds are used
            raw = [int(sum(raw[max(0, t - args.ex_window + 1): t + 1]) / min(args.ex_window, t + 1) >= args.ex_thr)
                   for t in range(n)]
        ex = [raw[t] if base["state"][t] != "off_bed" else 0 for t in range(n)]
        preds["fusion"][c] = dict(state=base["state"], posture=base["posture"], other=base["other"], exercise=ex)
        # a gated run already skipped some windows: only windows the VLM really ran count as calls
        calls["fusion"] += sum(1 for r, ob in zip(rows, on_bed) if ob and r.get("called", True))
    ratio = calls["hybrid"] / max(calls["all"], 1)
    k = max(1, round(1 / max(ratio, 1e-6)))
    for c in preds["hybrid"]:
        rows = sorted(load_windows(args.vlm, c), key=lambda r: r["t"])
        preds["periodic_same_budget"][c] = replay(rows, man[c]["dur"], [i % k == 0 for i in range(len(rows))])
    res = {name: score(p, gt, ev) for name, p in preds.items()}
    res["_calls"] = dict(hybrid_call_ratio=ratio, periodic_every_k_windows=k,
                         fusion_call_ratio=calls["fusion"] / max(calls["all"], 1))
    json.dump(res, open(args.out + ".json", "w"), indent=1)
    for name, r in res.items():
        if name.startswith("_"):
            continue
        print(f"{name:22s} state acc {r['state']['acc']:.3f} mF1 {r['state']['macro_f1']:.3f} | posture mF1 "
              f"{r['posture']['macro_f1']:.3f} | other F1 {r['other']['f1']:.3f} | exercise F1 {r['exercise']['f1']:.3f} | "
              f"turn F1 {r['event_turning']['f1']:.2f} | exit F1 {r['event_getting_out_of_bed']['f1']:.2f}")
    print(res["_calls"])


if __name__ == "__main__":
    main()

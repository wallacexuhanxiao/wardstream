#!/usr/bin/env python3
"""Paired clip-level bootstrap: is run X really better than reference run R?

Clips are resampled with replacement (the clip is the unit: seconds inside a clip are not
independent), metrics are recomputed from pooled counts, and the difference X - R is
reported with a 95% interval and the share of resamples in which X wins.
Also prints which clips carry the off-bed seconds and how each run does on them.

  python compare.py --runs runs --gt gt --manifest clips_manifest.json \
      --ref kvj_window4 --cmp kvj_event_w4_a8,kvj_evpipe_a8 --out logs/compare
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import load_gt, load_vlm, load_baseline, transitions, event_f1  # noqa: E402

STATES = ["lying", "sitting", "off_bed"]
POSTURES = ["supine", "side"]


def clip_counts(p, g, evs):
    """Per-clip confusion counts, same rules as evaluate.score."""
    c = Counter()
    n = min(len(g["state"]), len(p["state"]))
    for t in range(n):
        y = g["state"][t]
        if y is not None:
            pv = p["state"][t]
            for l in STATES:
                c[f"state_{l}_tp"] += (y == l) and (pv == l)
                c[f"state_{l}_fp"] += (y != l) and (pv == l)
                c[f"state_{l}_fn"] += (y == l) and (pv != l)
            c["state_n"] += 1; c["state_ok"] += y == pv
        y = g["posture"][t]
        if y is not None:
            pv = p["posture"][t] if (p["state"][t] == "lying" and p["posture"][t] is not None) else "none"
            for l in POSTURES:
                c[f"posture_{l}_tp"] += (y == l) and (pv == l)
                c[f"posture_{l}_fp"] += (y != l) and (pv == l)
                c[f"posture_{l}_fn"] += (y == l) and (pv != l)
        for k in ("other", "exercise"):
            y = g[k][t]
            if y is not None:
                pv = p[k][t]
                c[f"{k}_tp"] += (y == 1) and (pv == 1)
                c[f"{k}_fp"] += (y == 0) and (pv == 1)
                c[f"{k}_fn"] += (y == 1) and (pv == 0)
    turns = transitions([p["posture"][t] if p["state"][t] == "lying" else None for t in range(n)], {"supine"}, {"side"})
    exits = [t for t in transitions(p["state"][:n], {"lying", "sitting"}, {"off_bed"})
             if p["state"][min(n - 1, t + 1)] == "off_bed"]
    for name, pr in (("turn", turns), ("exit", exits)):
        gts = [t for t, e in evs if e == ("turning" if name == "turn" else "getting_out_of_bed")]
        tp, fp, fn = event_f1(gts, pr)
        c[f"{name}_tp"] += tp; c[f"{name}_fp"] += fp; c[f"{name}_fn"] += fn
    return c


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def metrics(c):
    m = {}
    f = [f1(c[f"state_{l}_tp"], c[f"state_{l}_fp"], c[f"state_{l}_fn"]) for l in STATES
         if c[f"state_{l}_tp"] + c[f"state_{l}_fn"] > 0]
    m["state_mF1"] = float(np.mean(f)) if f else 0.0
    m["state_acc"] = c["state_ok"] / c["state_n"] if c["state_n"] else 0.0
    s = c["state_off_bed_tp"] + c["state_off_bed_fn"]
    m["offbed_recall"] = c["state_off_bed_tp"] / s if s else float("nan")
    f = [f1(c[f"posture_{l}_tp"], c[f"posture_{l}_fp"], c[f"posture_{l}_fn"]) for l in POSTURES
         if c[f"posture_{l}_tp"] + c[f"posture_{l}_fn"] > 0]
    m["posture_mF1"] = float(np.mean(f)) if f else 0.0
    for k in ("other", "exercise", "turn", "exit"):
        m[f"{k}_F1"] = f1(c[f"{k}_tp"], c[f"{k}_fp"], c[f"{k}_fn"])
    return m


def load_run(runs, name, gt, man):
    out = {}
    for c in gt:
        p = (load_baseline(Path(runs) / name, c, man[c]["fps"], man[c]["dur"]) if name.startswith("baseline")
             else load_vlm(Path(runs) / name, c))
        if p is not None:
            out[c] = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cmp", required=True, help="comma-separated run names")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    gt, ev = load_gt(args.gt)
    man = {m["id"]: m for m in json.load(open(args.manifest))}
    names = [args.ref] + [n for n in args.cmp.split(",") if n]
    counts = {}
    for n in names:
        preds = load_run(args.runs, n, gt, man)
        counts[n] = {c: clip_counts(preds[c], gt[c], ev.get(c, [])) for c in preds}
    clips = sorted(set.intersection(*(set(v) for v in counts.values())))
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, len(clips), size=(args.boot, len(clips)))
    keys = ["state_mF1", "state_acc", "offbed_recall", "posture_mF1", "other_F1", "exercise_F1", "exit_F1", "turn_F1"]

    def boot(n):
        per = [counts[n][c] for c in clips]
        out = []
        for row in idx:
            tot = Counter()
            for i in row:
                tot.update(per[i])
            out.append(metrics(tot))
        return out

    ref_point = metrics(sum((counts[args.ref][c] for c in clips), Counter()))
    ref_boot = boot(args.ref)
    res = {"clips": len(clips), "ref": args.ref, "ref_point": ref_point, "cmp": {}}
    lines = [f"Paired clip bootstrap ({args.boot} resamples of {len(clips)} clips), reference = {args.ref}", "",
             "| run | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys),
             f"| {args.ref} (ref) | " + " | ".join(f"{ref_point[k]:.3f}" for k in keys) + " |"]
    for n in names[1:]:
        pt = metrics(sum((counts[n][c] for c in clips), Counter()))
        bb = boot(n)
        cells, rr = [], {}
        for k in keys:
            d = np.array([b[k] - r[k] for b, r in zip(bb, ref_boot)], dtype=float)
            d = d[~np.isnan(d)]
            lo, hi = np.percentile(d, [2.5, 97.5]); win = float((d > 0).mean())
            rr[k] = dict(point=pt[k], delta=pt[k] - ref_point[k], lo=float(lo), hi=float(hi), p_win=win)
            star = "*" if lo > 0 or hi < 0 else ""
            cells.append(f"{pt[k]:.3f} ({pt[k] - ref_point[k]:+.3f} [{lo:+.2f},{hi:+.2f}]{star})")
        res["cmp"][n] = rr
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    lines += ["", "cell = value (difference vs ref [95% interval]); * = interval excludes 0", "",
              "Off-bed seconds per clip (recall per run):", "",
              "| clip | off-bed s | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for c in clips:
        s = counts[args.ref][c]["state_off_bed_tp"] + counts[args.ref][c]["state_off_bed_fn"]
        if s:
            lines.append(f"| {c} | {s} | " + " | ".join(
                f"{counts[n][c]['state_off_bed_tp'] / s:.2f}" for n in names) + " |")
    json.dump(res, open(args.out + ".json", "w"), indent=1)
    open(args.out + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

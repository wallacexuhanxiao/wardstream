#!/usr/bin/env python3
"""Train an MMDuet-style informative head for wardstream.py (frozen Qwen3-VL).

MMDuet (Wang et al., 2024) puts a linear layer on the final hidden state of each frame's last
visual token and trains it to say "this frame brings information worth responding to";
at inference the per-frame scores are summed and the model responds when the sum passes a
threshold. Here the backbone stays frozen; only that linear layer (logistic regression) is fit.

  features  runs/<name>/features.npy from `wardstream.py --features-only --dump-features`
            (the same stitched streams, cache policy and resolution as the live system)
  labels    a frame is positive if a reportable change happened 0..POS_AFTER s before it
            (state change, person arrives/leaves, exercise starts/stops, turning: the same
            change list eval_wardstream.py scores alerts against). The 3 s after a clip cut
            and unlabelled seconds are left out.
  folds     clips are split into --folds groups; the head for fold f never sees fold f's
            clips. Regularisation C and the sum threshold are chosen on the training folds
            only (inner clip-grouped CV). A last head is fit on everything for deployment.
  report    frame-level AP / AUROC and trigger behaviour (2 s steps, fire when the sum passes
            the threshold) vs the zero-shot Yes/No runs on the same seconds.

  python train_head.py --runs runs --names wsf_s1,wsf_s2 --gt gt --yesno ws_s1,ws_s2 \
      --out heads/info_head.npz --report logs/head_report
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import load_gt  # noqa: E402
from eval_wardstream import TOL, changes, near_cut, stitch  # noqa: E402

POS_AFTER = 3
CS = (1e-3, 1e-2, 1e-1)
THRS = np.round(np.arange(0.1, 4.01, 0.1), 2)
STEP = 2


def load(args, gt, ev):
    rows = defaultdict(list)
    X = []
    for name in args.names.split(","):
        rd = Path(args.runs) / name
        st = json.load(open(rd / "stats.json"))
        meta = json.load(open(rd / "features.json"))
        F = np.load(rd / "features.npy").astype(np.float32)
        g, events, cuts = stitch(st, gt, ev)
        ch = [t for t, _ in changes(g, events, cuts)]
        for i, (t, c) in enumerate(zip(meta["t"], meta["clip"])):
            s = int(round(t))
            lab = s < len(g["state"]) and any(g[k][s] is not None for k in g)
            rows["stream"].append(name); rows["t"].append(float(t)); rows["clip"].append(c)
            rows["y"].append(int(any(tc <= t <= tc + POS_AFTER for tc in ch)))
            rows["valid"].append(bool(lab and not near_cut(t, cuts)))
        X.append(F)
        rows["changes"] += [(name, tc) for tc in ch]
        rows["cuts"] += [(name, c) for c in cuts]
    d = {k: np.array(v) for k, v in rows.items() if k not in ("changes", "cuts")}
    return np.concatenate(X), d, rows["changes"], rows["cuts"]


def fit(X, y, C):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=3000)
    clf.fit((X - mu) / sd, y)
    return mu, sd, clf.coef_[0].astype(np.float32), float(clf.intercept_[0])


def predict(X, mu, sd, w, b):
    return 1 / (1 + np.exp(-(((X - mu) / sd) @ w + b)))


def oof(X, y, groups, C, k=4):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(min(k, len(set(groups)))).split(X, y, groups):
        p[te] = predict(X[te], *fit(X[tr], y[tr], C))
    return p


def fires_from_scores(t, p, thr):
    """MMDuet rule on 2 s steps: sum per-frame scores, fire and reset when the sum passes thr."""
    acc, out = 0.0, []
    for ti, pi in zip(t, p):
        acc += pi
        if int(round(ti)) % STEP == 0 and acc >= thr:
            out.append(ti); acc = 0.0
    return out


def trig_counts(fires, ch, cuts):
    fires = [f for f in fires if not near_cut(f, cuts)]
    hit_f = sum(any(abs(f - c) <= TOL for c in ch) for f in fires)
    hit_c = sum(any(abs(f - c) <= TOL for f in fires) for c in ch)
    return np.array([len(fires), hit_f, len(ch), hit_c])


def f1(c):
    p = c[1] / max(c[0], 1); r = c[3] / max(c[2], 1)
    return 2 * p * r / max(p + r, 1e-9), p, r


def sim(d, p, sel_clips, thr, chg, cut):
    """Trigger counts over the given clips (each clip simulated on its own)."""
    tot = np.zeros(4)
    for c in sel_clips:
        m = d["clip"] == c
        s = d["stream"][m][0]
        t = d["t"][m]
        lo, hi = t.min(), t.max()
        ch = [tc for n, tc in chg if n == s and lo <= tc <= hi]
        cuts = [x for n, x in cut if n == s]
        tot += trig_counts(fires_from_scores(t, p[m], thr), ch, cuts)
    return tot


def pick_thr(d, p, clips, chg, cut):
    best = max(THRS, key=lambda th: (f1(sim(d, p, clips, th, chg, cut))[0], -th))
    return float(best)


def pick_C(X, y, groups):
    best, bestC = -1, CS[0]
    for C in CS:
        p = oof(X, y, groups, C)
        ap = average_precision_score(y, p)
        if ap > best:
            best, bestC = ap, C
    return bestC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--names", required=True, help="feature runs (wardstream.py --dump-features)")
    ap.add_argument("--gt", required=True)
    ap.add_argument("--yesno", default="", help="zero-shot runs on the same streams, for comparison")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()
    gt, ev = load_gt(args.gt)
    X, d, chg, cut = load(args, gt, ev)
    v = d["valid"]
    clips = sorted(set(d["clip"]))
    print(f"[data] {len(X)} frames, {v.sum()} labelled, {d['y'][v].sum()} positive, {len(clips)} clips, "
          f"{len(chg)} changes, dim {X.shape[1]}", flush=True)

    # outer folds over clips (balanced by number of frames via GroupKFold)
    fold_of = {}
    for f, (_, te) in enumerate(GroupKFold(args.folds).split(X[v], d["y"][v], d["clip"][v])):
        for c in set(d["clip"][v][te]):
            fold_of[c] = f
    heads, p_out = [], np.zeros(len(X))
    for f in range(args.folds):
        tr = v & np.array([fold_of.get(c, -1) != f for c in d["clip"]])
        te = np.array([fold_of.get(c, -1) == f for c in d["clip"]])
        C = pick_C(X[tr], d["y"][tr], d["clip"][tr])
        p_tr = np.zeros(len(X)); p_tr[tr] = oof(X[tr], d["y"][tr], d["clip"][tr], C)
        # threshold on training clips with out-of-fold scores (all frames of those clips are
        # needed for the running sum; unlabelled frames get the score of the fitted head)
        h = fit(X[tr], d["y"][tr], C)
        tr_all = np.array([fold_of.get(c, -1) != f for c in d["clip"]])
        p_tr[tr_all & ~tr] = predict(X[tr_all & ~tr], *h)
        thr = pick_thr(d, p_tr, [c for c in clips if fold_of.get(c, -1) != f], chg, cut)
        p_out[te] = predict(X[te], *h)
        heads.append((*h, thr, C))
        print(f"[fold {f}] clips {sorted(c for c in clips if fold_of.get(c) == f)} C={C} thr={thr}", flush=True)
    # deployment head on everything; threshold from the cross-fitted scores
    C = pick_C(X[v], d["y"][v], d["clip"][v])
    h = fit(X[v], d["y"][v], C)
    thr = pick_thr(d, p_out, clips, chg, cut)
    heads.append((*h, thr, C))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, mu=np.stack([x[0] for x in heads]).astype(np.float32),
             sd=np.stack([x[1] for x in heads]).astype(np.float32), W=np.stack([x[2] for x in heads]),
             b=np.array([x[3] for x in heads], np.float32), thr=np.array([x[4] for x in heads], np.float32),
             C=np.array([x[5] for x in heads]), clips=np.array(list(fold_of)), fold=np.array(list(fold_of.values())),
             pos_after=POS_AFTER)

    # ---- report: cross-fitted head vs zero-shot Yes/No ------------------------------------
    out = ["# Informative head (MMDuet-style, frozen Qwen3-VL-8B, linear layer only)", "",
           f"{len(X)} frames ({v.sum()} labelled, {int(d['y'][v].sum())} positive = 0..{POS_AFTER} s after one of "
           f"{len(chg)} changes), {len(clips)} clips in {args.folds} clip folds. Each clip is scored by the head "
           f"that did not see it. C and threshold chosen on training folds only.", "",
           "| fold | C | sum threshold |", "|---|---|---|"]
    out += [f"| {f} | {heads[f][5]} | {heads[f][4]} |" for f in range(args.folds)]
    out += [f"| all (deploy) | {heads[-1][5]} | {heads[-1][4]} |", ""]
    even = v & (np.round(d["t"]).astype(int) % STEP == 0)
    tab = ["| trigger | AP (even seconds) | AUROC | fires at % of 2 s steps | fires / min | precision | recall | F1 |",
           "|---|---|---|---|---|---|---|---|"]

    def row(name, score_even, counts, steps, minutes):
        f, p, r = f1(counts)
        return (f"| {name} | {average_precision_score(d['y'][even], score_even):.3f} | "
                f"{roc_auc_score(d['y'][even], score_even):.3f} | {counts[0] / max(steps, 1):.0%} | "
                f"{counts[0] / max(minutes, 1e-9):.2f} | {p:.2f} | {r:.2f} | {f:.2f} |")

    steps = int(np.sum(np.round(d["t"]).astype(int) % STEP == 0))
    minutes = len(X) / 60
    # head: per clip with its own fold threshold
    cnt = np.zeros(4)
    for c in clips:
        cnt += sim(d, p_out, [c], heads[fold_of[c]][4], chg, cut)
    tab.append(row("trained head (cross-fitted)", p_out[even], cnt, steps, minutes))
    res = dict(head=dict(counts=cnt.tolist(), ap=float(average_precision_score(d["y"][even], p_out[even]))))
    if args.yesno:
        pyes = {}
        for name, fname in zip(args.yesno.split(","), args.names.split(",")):
            for l in open(Path(args.runs) / name / "steps.jsonl"):
                r = json.loads(l)
                pyes[(fname, int(round(r["t"])))] = r["p_yes"]
        key = [(s, int(round(t))) for s, t in zip(d["stream"], d["t"])]
        zs = np.array([pyes.get(k, np.nan) for k in key])
        ok = even & ~np.isnan(zs)
        cnt0 = np.zeros(4)
        for c in clips:
            m = (d["clip"] == c) & ~np.isnan(zs)
            s = d["stream"][m][0]; t = d["t"][m]
            ch = [tc for n, tc in chg if n == s and t.min() <= tc <= t.max()]
            cnt0 += trig_counts([ti for ti, z in zip(t, zs[m]) if z >= 0.5], ch, [x for n, x in cut if n == s])
        f, p, r = f1(cnt0)
        tab.append(f"| zero-shot Yes/No (P(Yes) >= 0.5) | {average_precision_score(d['y'][ok], zs[ok]):.3f} | "
                   f"{roc_auc_score(d['y'][ok], zs[ok]):.3f} | {cnt0[0] / max(steps, 1):.0%} | "
                   f"{cnt0[0] / max(minutes, 1e-9):.2f} | {p:.2f} | {r:.2f} | {f:.2f} |")
        res["yesno"] = dict(counts=cnt0.tolist(), ap=float(average_precision_score(d["y"][ok], zs[ok])))
    out += ["Trigger alone (before the full answer and the debounce). A fire is correct when a change lies "
            f"within +-{TOL} s; positives in the AP column are frames 0..{POS_AFTER} s after a change; "
            f"chance AP = {d['y'][even].mean():.3f}.", ""] + tab
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    open(args.report + ".md", "w").write("\n".join(out) + "\n")
    json.dump(res, open(args.report + ".json", "w"), indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()

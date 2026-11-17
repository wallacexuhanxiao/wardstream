#!/usr/bin/env python3
"""Score streaming runs (VLM timelines and the original pipeline) against silver labels.

Per-second metrics on the clips that have labels:
  state     lying / sitting / off_bed   accuracy + macro-F1
  posture   supine / side (only seconds labelled lying with a known posture)
  other     another person at the bedside (binary F1)
  exercise  patient exercising (binary F1)
Event metrics (+-TOL s): turning, getting_out_of_bed.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TOL = 6


def load_gt(gt_dir):
    seg = defaultdict(list)
    for row in csv.reader(open(Path(gt_dir) / "segments.csv")):
        if not row or row[0].startswith("#"):
            continue
        c, s, e, st, po, ot, ex = row
        seg[c].append((int(s), int(e), st, po, int(ot), int(ex)))
    gt = {}
    for c, rows in seg.items():
        n = max(r[1] for r in rows) + 1
        a = dict(state=[None] * n, posture=[None] * n, other=[None] * n, exercise=[None] * n)
        for s, e, st, po, ot, ex in rows:
            for t in range(s, e + 1):
                a["state"][t] = st if st in ("lying", "sitting", "off_bed") else None
                a["posture"][t] = po if (st == "lying" and po in ("supine", "side")) else None
                a["other"][t] = ot if ot in (0, 1) else None
                a["exercise"][t] = ex if ex in (0, 1) else None
        gt[c] = a
    ev = defaultdict(list)
    p = Path(gt_dir) / "events.csv"
    if p.exists():
        for row in csv.reader(open(p)):
            if row and not row[0].startswith("#"):
                ev[row[0]].append((int(row[1]), row[2]))
    return gt, ev


def load_vlm(run_dir, clip):
    p = Path(run_dir) / clip / "timeline.csv"
    if not p.exists():
        return None
    out = dict(state=[], posture=[], other=[], exercise=[])
    for r in csv.DictReader(open(p)):
        out["state"].append(r["patient_state"])
        out["posture"].append(r["posture"] if r["posture"] in ("supine", "side") else None)
        out["other"].append(int(r["other_person"]))
        out["exercise"].append(int(r["exercising"]))
    return out


def hms(s):
    h, m, x = (int(v) for v in s.split(":"))
    return h * 3600 + m * 60 + x


def load_baseline(run_dir, clip, fps, dur):
    d = Path(run_dir) / "input" / clip
    p = d / f"{clip}_posture_timeline.csv"
    if not p.exists():
        return None
    n = int(dur) + 1
    # seconds the pipeline did not cover (or marked unknown) count as "no answer" (always wrong)
    out = dict(state=["unknown"] * n, posture=[None] * n, other=[0] * n, exercise=[0] * n)
    for r in csv.DictReader(open(p)):
        s = int(int(r["frame_start"]) / fps); e = int(int(r["frame_end"]) / fps)
        po = r["posture"]
        st = {"supine": "lying", "left": "lying", "right": "lying", "sitting-edge": "sitting", "off-bed": "off_bed"}.get(po, "unknown")
        for t in range(max(0, s), min(n, e + 1)):
            out["state"][t] = st
            out["posture"][t] = "supine" if po == "supine" else "side" if po in ("left", "right") else None
            out["other"][t] = int(int(r["nurse_count"] or 0) > 0)
    # exercise intervals: the unified log has frame indices (its times, and exercise.csv's, are empty
    # because OCR is off), so read those; exercise.csv is only a fallback when it has times
    pu = d / f"{clip}_unified_log.csv"
    if pu.exists():
        for r in csv.DictReader(open(pu)):
            if r["activity"].endswith("exercise") and r["frame_start"] and r["frame_end"]:
                s = int(int(r["frame_start"]) / fps); e = int(int(r["frame_end"]) / fps)
                for t in range(max(0, s), min(n, e + 1)):
                    out["exercise"][t] = 1
    pe = d / f"{clip}_exercise.csv"
    if pe.exists():
        for r in csv.DictReader(open(pe)):
            try:
                s = hms(r.get("start_time") or r.get("start")); e = hms(r.get("end_time") or r.get("end"))
            except Exception:
                continue
            for t in range(max(0, s), min(n, e + 1)):
                out["exercise"][t] = 1
    return out


def f1_binary(y, p):
    y = np.array(y); p = np.array(p)
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return dict(f1=2 * pr * rc / (pr + rc) if pr + rc else 0.0, precision=pr, recall=rc,
                acc=float((y == p).mean()) if len(y) else 0.0, n=len(y))


def macro_f1(y, p, labels):
    f = []
    rec = {}
    for l in labels:
        yy = [int(a == l) for a in y]; pp = [int(b == l) for b in p]
        if sum(yy) == 0:
            continue
        m = f1_binary(yy, pp); f.append(m["f1"]); rec[l] = round(m["recall"], 3)
    return dict(macro_f1=float(np.mean(f)) if f else 0.0,
                acc=float(np.mean([a == b for a, b in zip(y, p)])) if y else 0.0, recall=rec, n=len(y))


def transitions(seq, a_vals, b_vals, min_hold=3):
    """Times where the (debounced) value moves between the two groups."""
    out = []; last = None; cand = None; cand_t = 0; cnt = 0
    for t, v in enumerate(seq):
        g = "a" if v in a_vals else "b" if v in b_vals else None
        if g is None:
            continue
        if g == cand:
            cnt += 1
        else:
            cand, cand_t, cnt = g, t, 1
        if cnt >= min_hold and g != last:
            if last is not None:
                out.append(cand_t)
            last = g
    return out


def event_f1(gt_times, pr_times):
    used = set(); tp = 0
    for g in gt_times:
        best = None
        for i, p in enumerate(pr_times):
            if i not in used and abs(p - g) <= TOL and (best is None or abs(p - g) < abs(pr_times[best] - g)):
                best = i
        if best is not None:
            used.add(best); tp += 1
    return tp, len(pr_times) - tp, len(gt_times) - tp


def score(pred_by_clip, gt, ev):
    agg = defaultdict(lambda: ([], []))
    evc = {"turning": [0, 0, 0], "getting_out_of_bed": [0, 0, 0]}
    for c, g in gt.items():
        p = pred_by_clip.get(c)
        if p is None:
            continue
        n = min(len(g["state"]), len(p["state"]))
        for k in ("state", "posture", "other", "exercise"):
            for t in range(n):
                if g[k][t] is None:
                    continue
                pv = p[k][t]
                if k == "posture" and (p["state"][t] != "lying" or pv is None):
                    pv = "none"
                agg[k][0].append(g[k][t]); agg[k][1].append(pv)
        turns = transitions([p["posture"][t] if p["state"][t] == "lying" else None for t in range(n)], {"supine"}, {"side"})
        exits = [t for t in transitions(p["state"][:n], {"lying", "sitting"}, {"off_bed"}) if p["state"][min(n - 1, t + 1)] == "off_bed"]
        for name, pr in (("turning", turns), ("getting_out_of_bed", exits)):
            gts = [t for t, e in ev.get(c, []) if e == name]
            tp, fp, fn = event_f1(gts, pr)
            evc[name][0] += tp; evc[name][1] += fp; evc[name][2] += fn
    res = {
        "state": macro_f1(*agg["state"], ["lying", "sitting", "off_bed"]),
        "posture": macro_f1(*agg["posture"], ["supine", "side"]),
        "other": f1_binary(*agg["other"]),
        "exercise": f1_binary(*agg["exercise"]),
    }
    for name, (tp, fp, fn) in evc.items():
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        res[f"event_{name}"] = dict(tp=tp, fp=fp, fn=fn, f1=2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    gt, ev = load_gt(args.gt)
    man = {m["id"]: m for m in json.load(open(args.manifest))}
    table = {}
    for rd in sorted(Path(args.runs).iterdir()):
        if not (rd / "stats.json").exists():
            continue
        preds = {}
        for c in gt:
            p = load_baseline(rd, c, man[c]["fps"], man[c]["dur"]) if rd.name.startswith("baseline") else load_vlm(rd, c)
            if p is not None:
                preds[c] = p
        if not preds:
            continue
        r = score(preds, gt, ev)
        st = json.load(open(rd / "stats.json"))
        r["clips_scored"] = len(preds)
        if "gpu_seconds" in st:
            r["gpu_s_per_video_s"] = st["gpu_seconds"] / max(st["video_seconds"], 1)
            r["call_ratio"] = st["calls"] / max(st["calls"] + st["skipped"], 1)
        if "mean_decision_latency" in st:
            r["decision_latency_s"] = st["mean_decision_latency"]; r["peak_mem_gb"] = st.get("peak_mem_gb")
        if rd.name.startswith("baseline"):
            tot = sum(v["seconds"] for v in st.values()); vid = sum(v["video_seconds"] for v in st.values())
            r["cpu_s_per_video_s"] = tot / max(vid, 1)
        table[rd.name] = r
    json.dump(table, open(args.out + ".json", "w"), indent=1)
    cols = ["run", "clips", "state acc", "state mF1", "sit rec", "off rec", "posture mF1", "other F1", "exercise F1",
            "turn F1", "exit F1", "cost"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for name, r in table.items():
        cost = (f"{r['gpu_s_per_video_s']:.2f} GPU-s/s, calls {r['call_ratio']:.0%}" if "gpu_s_per_video_s" in r else
                f"{r['decision_latency_s']:.2f} s/decision, {r['peak_mem_gb']:.0f} GB" if "decision_latency_s" in r else
                f"{r.get('cpu_s_per_video_s', 0):.2f} CPU-s/s")
        lines.append("| " + " | ".join([
            name, str(r["clips_scored"]), f"{r['state']['acc']:.3f}", f"{r['state']['macro_f1']:.3f}",
            str(r["state"]["recall"].get("sitting", "-")), str(r["state"]["recall"].get("off_bed", "-")),
            f"{r['posture']['macro_f1']:.3f}", f"{r['other']['f1']:.3f}", f"{r['exercise']['f1']:.3f}",
            f"{r['event_turning']['f1']:.2f} ({r['event_turning']['tp']}/{r['event_turning']['tp'] + r['event_turning']['fn']})",
            f"{r['event_getting_out_of_bed']['f1']:.2f} ({r['event_getting_out_of_bed']['tp']}/{r['event_getting_out_of_bed']['tp'] + r['event_getting_out_of_bed']['fn']})",
            cost]) + " |")
    open(args.out + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

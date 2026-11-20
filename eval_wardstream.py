#!/usr/bin/env python3
"""Sanity-level evaluation of wardstream.py runs (labels are silver, see gt/).

For each run the clip labels are stitched onto the stream timeline with the offsets saved in
stats.json, then:
  monitoring  state accuracy / macro-F1, other-person F1, exercise F1 of the held state
  alerts      a ground-truth change = state change, person arrives/leaves, exercise starts/
              stops, or a turning event. An alert is a hit when a change lies within +-TOL s.
              The 3 s after each clip boundary are ignored (scene cut, not a real change).
  questions   "when did X most recently happen?" is correct when the yes/no part is right and
              the time falls inside the most recent occurrence (+-QA_TOL s).
  cost        real-time factor, mean seconds per operation, GPU peak, CPU archive size

  concurrent  with --serve ws_serve: real-time factor and per-op seconds vs number of beds

  python eval_wardstream.py --runs runs --names ws_s1,ws_s2 --gt gt --out logs/ws_eval --serve ws_serve
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import load_gt, macro_f1, f1_binary  # noqa: E402

TOL = 6
QA_TOL = 15
RET_TOL = 5
CUT = 3


def stitch(stats, gt, ev):
    n = int(stats["stream_seconds"]) + 1
    g = {k: [None] * n for k in ("state", "other", "exercise")}
    events, cuts = [], []
    for seg in stats["segments"]:
        c, off = seg["clip"], seg["offset"]
        if off:
            cuts.append(off)
        a = gt.get(c)
        if a:
            for k in g:
                for t, v in enumerate(a[k]):
                    if off + t < n:
                        g[k][off + t] = v
        events += [(off + t, e) for t, e in ev.get(c, []) if off + t < n]
    return g, sorted(events), cuts


def near_cut(t, cuts):
    return any(0 <= t - c < CUT for c in cuts)


def changes(g, events, cuts):
    out = []
    for k in ("state", "other", "exercise"):
        prev, prev_t = None, None
        for t, v in enumerate(g[k]):
            if v is None:
                continue
            if prev is not None and v != prev and not near_cut(t, cuts) and t - prev_t <= 2:
                out.append((t, f"{k}:{prev}->{v}"))
            prev, prev_t = v, t
    out += [(t, e) for t, e in events if e == "turning" and not near_cut(t, cuts)]
    return sorted(out)


def intervals(seq):
    out, s = [], None
    for t, v in enumerate(seq + [0]):
        if v == 1 and s is None:
            s = t
        elif v != 1 and s is not None:
            out.append((s, t - 1)); s = None
    return out


def qa_truth(q, T, g, events):
    if q == "exit":
        ts = [t for t, e in events if e == "getting_out_of_bed" and t <= T]
        return (True, ts[-1], ts[-1]) if ts else (False, None, None)
    iv = [(s, e) for s, e in intervals([1 if v == 1 else 0 for v in g["other" if q == "visit" else "exercise"]]) if s <= T]
    return (True, iv[-1][0], min(iv[-1][1], T)) if iv else (False, None, None)


def serve_table(runs, prefix, res):
    """Concurrent beds on one GPU: one process per bed, each with its own model copy."""
    by_n = defaultdict(list)
    for d in sorted(runs.glob(f"{prefix}_n*_b*")):
        if (d / "stats.json").exists():
            st = json.load(open(d / "stats.json"))
            by_n[st["concurrent"]].append(st)
    out = ["", "## Concurrent beds on one GPU", "",
           "real-time factor = stream seconds / wall seconds (>= 1 keeps up with the camera). "
           "decision = trigger + full answer when generated.", "",
           "| beds | real-time factor worst / mean | encode s | trigger s | full answer s | alert s | "
           "full answers / steps | GPU (sum of processes) |", "|---|---|---|---|---|---|---|---|"]
    for n in sorted(by_n):
        S = by_n[n]
        rt = [s["realtime_factor"] for s in S]
        mean = lambda k: float(np.mean([s["mean_s"][k] for s in S if s["mean_s"][k] is not None]))
        fa = sum(s["full_answers"] for s in S) / max(sum(s["steps"] for s in S), 1)
        out.append(f"| {n} | {min(rt):.2f} / {np.mean(rt):.2f} | {mean('encode'):.3f} | {mean('trigger'):.3f} | "
                   f"{mean('state'):.2f} | {mean('alert'):.2f} | {fa:.0%} | {sum(s['gpu_peak_gb'] for s in S):.0f} GB |")
        res[f"serve_n{n}"] = dict(rt=rt, encode=mean("encode"), trigger=mean("trigger"), state=mean("state"),
                                  alert=mean("alert"), full_answer_ratio=fa)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--names", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alert-fields", default="", help="e.g. 'state': score only alerts that change these fields "
                    "against real changes of these fields (turning excluded); default all")
    ap.add_argument("--serve", default="", help="also summarise <runs>/<SERVE>_n*_b* (concurrent beds)")
    args = ap.parse_args()
    gt, ev = load_gt(args.gt)
    res, lines = {}, []
    qa_tab = defaultdict(lambda: [0, 0])
    # diagnostics per method: [said yes | happened, happened, said yes | not happened, not happened,
    #                          a loaded-back frame inside the true occurrence +-RET_TOL, answer within 5 s of "now"]
    qa_diag = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
    alert_tot = defaultdict(int)
    kind_tot = defaultdict(lambda: [0, 0])
    src_tot = defaultdict(lambda: [0, 0])      # alerts by wake-up source: [alerts, near a real change]
    orig_tot = defaultdict(lambda: [0, 0])     # announced field changes by who proposed them: [n, real change of that field near]
    ver_tot = defaultdict(int)                 # checks before speaking (verify.jsonl)
    mon = defaultdict(lambda: ([], []))
    for name in args.names.split(","):
        rd = Path(args.runs) / name
        st = json.load(open(rd / "stats.json"))
        g, events, cuts = stitch(st, gt, ev)
        # monitoring
        pred = {int(r["sec"]): r for r in csv.DictReader(open(rd / "timeline.csv"))}
        for t in range(len(g["state"])):
            p = pred.get(t)
            if p is None:
                continue
            for k, pk in (("state", "patient_state"), ("other", "other_person"), ("exercise", "exercising")):
                if g[k][t] is not None:
                    mon[k][0].append(g[k][t]); mon[k][1].append(p[pk] if k == "state" else int(p[pk]))
        # alerts
        ch = changes(g, events, cuts)
        al = [json.loads(l) for l in open(rd / "alerts.jsonl")]
        al = [a for a in al if not near_cut(a["t"], cuts)]
        if args.alert_fields:   # only alerts about these fields, against real changes of these fields
            AF = args.alert_fields.split(",")
            KF = {"state": "patient_state", "other": "other_person", "exercise": "exercising"}
            ch = [(t, c) for t, c in ch if c.split(":")[0] in AF]
            al = [a for a in al if any(a["before"][KF[k]] != a["after"][KF[k]] for k in AF)]
        hit_al = sum(any(abs(a["t"] - t) <= TOL for t, _ in ch) for a in al)
        hit_ch = sum(any(abs(a["t"] - t) <= TOL for a in al) for t, _ in ch)
        exits = [t for t, e in events if e == "getting_out_of_bed" and not near_cut(t, cuts)]
        hit_ex = sum(any(abs(a["t"] - t) <= TOL for a in al) for t in exits)
        for a in al:   # which field the alert is about, and whether a real change of that field is near
            for f, gk in (("patient_state", "state"), ("other_person", "other"), ("exercising", "exercise")):
                if a["before"][f] != a["after"][f] and (not args.alert_fields or gk in args.alert_fields.split(",")):
                    kind_tot[f][0] += 1
                    kind_tot[f][1] += int(any(abs(a["t"] - t) <= TOL and c.startswith(gk + ":") for t, c in ch))
        FG = {"patient_state": "state", "other_person": "other", "exercising": "exercise"}
        near_field = lambda t0, f: any(abs(t0 - t) <= TOL and c.startswith(FG[f] + ":") for t, c in ch)
        for a in al:
            hit = any(abs(a["t"] - t) <= TOL for t, _ in ch)
            for s_ in a.get("src") or ["(none)"]:
                src_tot[s_][0] += 1; src_tot[s_][1] += int(hit)
            for f, o in (a.get("origin") or {}).items():
                if args.alert_fields and FG[f] not in args.alert_fields.split(","):
                    continue
                orig_tot[o][0] += 1; orig_tot[o][1] += int(near_field(a["t"], f))
        vp = rd / "verify.jsonl"
        for l in (open(vp) if vp.exists() else []):
            r = json.loads(l)
            if near_cut(r["t"], cuts) or (args.alert_fields and FG[r["field"]] not in args.alert_fields.split(",")):
                continue
            real = near_field(r["t"], r["field"])
            ok = r.get("ok", True)
            ver_tot[("accepted" if ok else "rejected", real)] += 1
            if not ok:
                ver_tot[("vlm_no", real)] += int(r["p_yes"] < 0.5)
                ver_tot[("det_disagrees", real)] += int(r["detector"] is not None and r["detector"] != r["value"])
        for k, v in (("alerts", len(al)), ("alert_hits", hit_al), ("changes", len(ch)), ("change_hits", hit_ch),
                     ("exits", len(exits)), ("exit_hits", hit_ex), ("minutes", st["stream_seconds"] / 60),
                     ("steps", sum(1 for _ in open(rd / "steps.jsonl"))), ("full_answers", st["full_answers"])):
            alert_tot[k] += v
        # questions
        qa = [json.loads(l) for l in open(rd / "qa.jsonl")] if (rd / "qa.jsonl").exists() else []
        for r in qa:
            happened, lo, hi = qa_truth(r["question"], r["t"], g, events)
            ok = (r["happened"] is False or r["time_s"] is None) if not happened else (
                r["happened"] is not False and r["time_s"] is not None and lo - QA_TOL <= r["time_s"] <= hi + QA_TOL)
            qa_tab[(r["method"], r["question"])][0] += int(ok); qa_tab[(r["method"], r["question"])][1] += 1
            qa_tab[(r["method"], "all")][0] += int(ok); qa_tab[(r["method"], "all")][1] += 1
            d = qa_diag[r["method"]]
            yes = r["happened"] is not False and r["time_s"] is not None
            if happened:
                d[0] += int(yes); d[1] += 1
                d[4] += int(any(lo - RET_TOL <= x <= hi + RET_TOL for x in r["retrieved"]))
            else:
                d[2] += int(yes); d[3] += 1
            d[5] += int(yes and abs(r["time_s"] - r["t"]) <= 5)
        res[name] = dict(stats=st, alerts=len(al), changes=len(ch))
        gpu = (f"GPU peak {st['gpu_peak_gb']:.1f} GB, GPU cache {st['gpu_cache_tokens']} tok, "
               f"CPU archive {st['cpu_archive_gb']:.1f} GB" if "gpu_peak_gb" in st else
               f"{st.get('engine', '')}, GPU reserved {st.get('gpu_used_gb')} GB")   # vllm_stream.py runs
        lines.append(f"- {name}: {st['stream_seconds'] / 60:.1f} min, real-time factor {st['realtime_factor']:.2f}, "
                     f"{gpu}, mean s/op " + ", ".join(f"{k} {v:.3f}" for k, v in st["mean_s"].items() if v is not None))
    s = macro_f1(*mon["state"], ["lying", "sitting", "off_bed"])
    o = f1_binary(*mon["other"]); x = f1_binary(*mon["exercise"])
    A = alert_tot
    out = ["## Monitoring (held state)", "",
           f"state acc {s['acc']:.3f}, state macro-F1 {s['macro_f1']:.3f}, off-bed recall {s['recall'].get('off_bed', 0)}, "
           f"other-person F1 {o['f1']:.3f}, exercise F1 {x['f1']:.3f}", "",
           "## Proactive alerts", "",
           f"{A['alerts']} alerts in {A['minutes']:.1f} min ({A['alerts'] / max(A['minutes'], 1e-9):.2f}/min); "
           f"precision {A['alert_hits'] / max(A['alerts'], 1):.2f} (alert within {TOL} s of a real change); "
           f"recall {A['change_hits'] / max(A['changes'], 1):.2f} of {A['changes']} changes; "
           f"bed exits alerted {A['exit_hits']}/{A['exits']}; "
           f"full answers generated at {A['full_answers']}/{A['steps']} steps ({A['full_answers'] / max(A['steps'], 1):.0%})",
           "", "By the field that changed (an alert can change several): "
           + "; ".join(f"{f} {v[0]} alerts, {v[1]} near a real change of that field" for f, v in kind_tot.items()),
           ""]
    if any(k != "(none)" for k in src_tot):
        out += ["Alerts by wake-up source (an alert can have several): " + "; ".join(
            f"{k} {v[0]} alerts, {v[1]} near a real change" for k, v in sorted(src_tot.items())), ""]
    if orig_tot:
        out += ["Announced changes by who proposed them: " + "; ".join(
            f"{k} {v[0]}, {v[1]} near a real change of that field" for k, v in sorted(orig_tot.items())), ""]
    if ver_tot:
        V = lambda k: f"{ver_tot[(k, True)] + ver_tot[(k, False)]} ({ver_tot[(k, True)]} near a real change of that field)"
        out += [f"Checks before speaking: accepted {V('accepted')}; rejected {V('rejected')}, of which the VLM said "
                f"no to {V('vlm_no')} and the detector disagreed with {V('det_disagrees')}", ""]
    out += ["## Questions about the past (accuracy, correct/asked)", "",
           "| method | exit | visit | exercise | all |", "|---|---|---|---|---|"]
    for meth in ("window", "uniform", "rekv"):
        if (meth, "all") in qa_tab:
            out.append(f"| {meth} | " + " | ".join(
                f"{qa_tab[(meth, q)][0] / max(qa_tab[(meth, q)][1], 1):.2f} ({qa_tab[(meth, q)][0]}/{qa_tab[(meth, q)][1]})"
                for q in ("exit", "visit", "exercise", "all")) + " |")
    out += ["", "Diagnostics (all three question types pooled):", "",
            "| method | says yes when it happened | says yes when it did not | loaded-back frames contain the event "
            f"(+-{RET_TOL} s) | answer is ~now (within 5 s) |", "|---|---|---|---|---|"]
    for meth in ("window", "uniform", "rekv"):
        if meth in qa_diag:
            d = qa_diag[meth]; n = d[1] + d[3]
            out.append(f"| {meth} | {d[0]}/{d[1]} | {d[2]}/{d[3]} | "
                       + (f"{d[4]}/{d[1]}" if meth != "window" else "-") + f" | {d[5]}/{n} |")
    out += ["", "## Cost", ""] + lines
    if args.serve:
        out += serve_table(Path(args.runs), args.serve, res)
    res["summary"] = dict(state=s, other=o, exercise=x, alerts=dict(A), alert_src=dict(src_tot), alert_origin=dict(orig_tot),
                          verify={f"{k}/{r}": v for (k, r), v in ver_tot.items()}, qa={f"{m}/{q}": v for (m, q), v in qa_tab.items()},
                          qa_diag=dict(qa_diag))
    json.dump(res, open(args.out + ".json", "w"), indent=1, default=str)
    open(args.out + ".md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Ours (wardstream.py, KV reuse) vs vLLM (vllm_stream.py) on the same stream: cost and agreement.

For each pair of runs it reports where the time goes, how many VLM calls / checks / alerts each made,
and, on the steps where both called the VLM (the wake-up schedule is shared), how often the two
engines gave the same answer.

  python compare_engines.py --runs runs --pairs wspx_s1:wsvl_s1,wspx_s2:wsvl_s2 --out logs/engine_cmp
"""
import argparse
import json
from pathlib import Path


def jl(p):
    return [json.loads(l) for l in open(p)] if p.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res, lines = [], ["| stream | engine | real-time factor | run s | per call: state / check / alert (s) | "
                      "time in frame encoding / state / checks / alerts (s) | VLM calls | checks | alerts | GPU |",
                      "|---|---|---|---|---|---|---|---|---|---|"]
    agree_lines = ["| stream | steps where both called | same patient_state | same other_person | same exercising | "
                   "same JSON (3 fields) |", "|---|---|---|---|---|---|"]
    for pair in args.pairs.split(","):
        a, b = pair.split(":")
        r = {}
        for name in (a, b):
            d = Path(args.runs) / name
            st = json.load(open(d / "stats.json"))
            ms = st["mean_s"]
            n = dict(state=st["full_answers"], verify=st.get("verify_calls") or 0, alert=st["alerts"])
            sums = st.get("sum_s") or {k: (ms.get(k) or 0) * n[k] for k in n}
            enc = (ms.get("encode") or 0) * st["frames"]
            r[name] = dict(name=name, engine=st.get("engine", "ours (transformers, KV reuse)"),
                           rtf=st["realtime_factor"], run_s=st["run_seconds"], n=n,
                           per_call={k: ms.get(k) for k in ("state", "verify", "alert")},
                           time={"encode": enc, **{k: sums.get(k, 0) for k in ("state", "verify", "alert")}},
                           gpu=st.get("gpu_peak_gb") or st.get("gpu_used_gb"),
                           prompt_tokens=st.get("prompt_tokens_mean"), cached=st.get("cached_token_share"))
            x = r[name]
            pc = " / ".join(f"{v:.3f}" if v else "—" for v in x["per_call"].values())
            tt = " / ".join(f"{v:.0f}" for v in x["time"].values())
            g = f"{x['gpu']:.1f} GB" + (" (allocated)" if "gpu_peak_gb" in st else " (reserved by vLLM)") if x["gpu"] else "—"
            lines.append(f"| {a.split('_')[-1]} | {x['engine']} | {x['rtf']:.2f} | {x['run_s']:.0f} | {pc} | {tt} | "
                         f"{n['state']} | {n['verify']} | {n['alert']} | {g} |")
        sa = {s["t"]: s for s in jl(Path(args.runs) / a / "steps.jsonl") if s.get("called")}
        sb = {s["t"]: s for s in jl(Path(args.runs) / b / "steps.jsonl") if s.get("called")}
        both = sorted(set(sa) & set(sb))
        same = {f: sum(sa[t][f] == sb[t][f] for t in both) for f in ("patient_state", "other_person", "exercising")}
        all3 = sum(all(sa[t][f] == sb[t][f] for f in same) for t in both)
        k = max(len(both), 1)
        agree_lines.append(f"| {a.split('_')[-1]} | {len(both)} (ours {len(sa)}, vLLM {len(sb)}) | "
                           + " | ".join(f"{same[f] / k:.2f}" for f in same) + f" | {all3 / k:.2f} |")
        res.append(dict(pair=pair, runs=r, both_called=len(both), same={f: v / k for f, v in same.items()},
                        same_all=all3 / k))
    md = "\n".join(lines + [""] + agree_lines) + "\n"
    Path(args.out + ".md").write_text(md)
    json.dump(res, open(args.out + ".json", "w"), indent=1)
    print(md)


if __name__ == "__main__":
    main()

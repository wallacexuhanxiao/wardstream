#!/usr/bin/env python3
"""vLLM baseline for wardstream.py: the same proactive alert loop, served by vLLM instead.

Kept identical to wardstream.py (the recommended config: --perception text --trigger-detector
--trigger-diff 16 --alert-rule change --verify --alert-fields patient_state --flipback 10):
the frames (stream_vlm.load_clip), the detector text line before each frame, the prompts (system
prefix, frame lines, PROMPT_TAIL, the yes/no checks, the alert question), the wake-up rules and the
alert rule.

What differs is how the model is run. wardstream.py encodes every frame once into its own KV cache
(sink + sliding window, transformers) and rolls the cache back after each question. Here nothing
is kept between calls: each VLM call sends the prefix plus the last --window frames to vLLM as one
fresh request (automatic prefix caching on), so the window is re-encoded on every call, while the
calls made at the same step share their cached prefix.

The informative head reads the model's hidden states, which vLLM does not expose. Its wake-up
decisions are replayed from a wardstream.py run (--replay-head <run dir>), so both engines get the
same wake-up schedule and make their VLM calls at the same steps.

Outputs match wardstream.py (steps / alerts / verify .jsonl, timeline.csv, stats.json), so
eval_wardstream.py scores them unchanged.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import deque
from pathlib import Path

import numpy as np

from stream_vlm import PROMPT_HEAD, PROMPT_TAIL, load_clip, parse_answer
from wardstream import (ALERT_CHECKED_Q, DESC, FIELDS, PERC_TEXT_NOTE, VERIFY_Q, det_reading, load_signals,
                        perception_text, signal_at)


def gpu_used_gb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.split()
        return round(float(out[0]) / 1024, 1)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stream", required=True)
    ap.add_argument("--signals", required=True)
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--heartbeat", type=float, default=30)
    ap.add_argument("--trigger-detector", action="store_true")
    ap.add_argument("--trigger-diff", type=float, default=0)
    ap.add_argument("--replay-head", default="", help="wardstream.py run dir whose head wake-ups are replayed")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--alert-fields", default=",".join(FIELDS))
    ap.add_argument("--flipback", type=float, default=0)
    ap.add_argument("--max-seconds", type=float, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.35, help="vLLM gpu_memory_utilization")
    ap.add_argument("--max-model-len", type=int, default=8192)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "config.json", "w"), indent=1)
    man = {m["id"]: m for m in json.load(open(args.manifest))}

    import vllm
    from vllm import LLM, SamplingParams
    t_load = time.time()
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem, limit_mm_per_prompt={"image": args.window, "video": 0},
              enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    yes = tok.encode("Yes", add_special_tokens=False)[0]; no = tok.encode("No", add_special_tokens=False)[0]
    print(f"[model] vllm {vllm.__version__} loaded in {time.time() - t_load:.0f}s", flush=True)
    sp_json = SamplingParams(temperature=0, max_tokens=72, stop=["}"], include_stop_str_in_output=True)
    sp_alert = SamplingParams(temperature=0, max_tokens=40)
    sp_yn = SamplingParams(temperature=0, max_tokens=1, logprobs=20)

    prefix = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
              + PROMPT_HEAD.format(k=args.window, dt=1).replace(
                  "You receive the most recent", "You receive the live stream, the most recent") + PERC_TEXT_NOTE)
    win = deque(maxlen=args.window)      # (frame line, image): the last frames, across clip cuts too
    timers = {k: [] for k in ("state", "verify", "alert")}
    tokens = dict(prompt=[], cached=[])

    def call(suffix, sp, key):
        req = {"prompt": prefix + "".join(x for x, _ in win) + suffix,
               "multi_modal_data": {"image": [im for _, im in win]}}
        t0 = time.time()
        o = llm.generate([req], sp, use_tqdm=False)[0]
        timers[key].append(time.time() - t0)
        tokens["prompt"].append(len(o.prompt_token_ids)); tokens["cached"].append(o.num_cached_tokens or 0)
        return o

    def yes_prob(q):
        o = call("\nQuestion: " + q + " Answer Yes or No.<|im_end|>\n<|im_start|>assistant\n", sp_yn, "verify")
        lp = o.outputs[0].logprobs[0]
        floor = min(v.logprob for v in lp.values()) - 1.0       # outside the top 20: below the smallest shown
        a = lp[yes].logprob if yes in lp else floor
        b = lp[no].logprob if no in lp else floor
        return float(1.0 / (1.0 + np.exp(b - a)))

    head_t = set()
    if args.replay_head:
        head_t = {s["t"] for s in map(json.loads, open(Path(args.replay_head) / "steps.jsonl")) if "head" in s["src"]}
    alert_fields = tuple(f for f in FIELDS if f in args.alert_fields.split(","))
    f_steps = open(out / "steps.jsonl", "w"); f_alerts = open(out / "alerts.jsonl", "w")
    f_ver = open(out / "verify.jsonl", "w")
    state, last_full_t, timeline, confirmed = None, None, [], None
    last_change, n_flip = {}, 0
    segments, offset, n_frames, n_steps, stop = [], 0, 0, 0, False
    ref_gray = None
    t_run = time.time()
    for cid in args.stream.split(","):
        m = man[cid]
        frames, dur, _ = load_clip(Path(args.clips) / (cid + m["ext"]), 1.0, 1.0, "none", 0.6)
        sig_hdr, sig = load_signals(args.signals, cid)
        det_prev, det_stable, det_changes = {}, {}, {}
        segments.append(dict(clip=cid, offset=offset, dur=dur, frames=len(frames)))
        for t_clip, img, gray in frames:
            t = offset + t_clip
            if args.max_seconds and t >= args.max_seconds:
                stop = True; break
            if t_clip == 0:
                ref_gray = gray
            r = signal_at(sig_hdr, sig, t_clip) if sig else None
            note = perception_text(r)
            det_now = det_reading(r)
            for f, v in det_now.items():
                if det_prev.get(f) == v and det_stable.get(f) != v:
                    if f in det_stable:
                        det_changes[f] = v
                    det_stable[f] = v
            det_prev = det_now
            win.append((f"\n[t = {t:.0f} s]{(' ' + note) if note else ''} <|vision_start|><|image_pad|><|vision_end|>",
                        img))
            n_frames += 1
            if int(round(t)) % args.step == 0:
                n_steps += 1
                src = []
                if t in head_t:
                    src.append("head")
                if args.trigger_detector and det_changes:
                    src.append("detector")
                if args.trigger_diff and float(np.mean(np.abs(gray - ref_gray))) > args.trigger_diff:
                    src.append("diff"); ref_gray = gray
                fired = bool(src)
                det_step, det_changes = det_changes, {}
                do = state is None or fired or (t - last_full_t >= args.heartbeat)
                rec = dict(t=t, p_yes=0.0, fired=fired, src=src, called=do)
                if det_step:
                    rec["det"] = det_step
                if do:
                    o = call(PROMPT_TAIL + "<|im_end|>\n<|im_start|>assistant\n", sp_json, "state")
                    raw = o.outputs[0].text
                    a = parse_answer(raw)
                    new = {k: a[k] for k in ("patient_state", "posture", "other_person", "exercising", "event")}
                    rec.update(new, raw=raw)
                    if confirmed is not None:       # same rule as wardstream.py --alert-rule change
                        accepted = {}
                        confirmed = dict(confirmed, **{f: new[f] for f in FIELDS if f not in alert_fields})
                        for f in alert_fields:
                            cands = []
                            if f in det_step and det_step[f] != confirmed[f]:
                                cands.append((det_step[f], "detector"))
                            if new[f] != confirmed[f] and all(new[f] != v for v, _ in cands):
                                cands.append((new[f], "vlm"))
                            lc = last_change.get(f)
                            if lc and t - lc[0] < args.flipback:
                                n_flip += sum(v == lc[1] for v, _ in cands)
                                cands = [(v, o_) for v, o_ in cands if v != lc[1]]
                            for v, origin in cands:
                                ok, vrec = True, dict(t=t, field=f, value=v, origin=origin, src=src)
                                if args.verify:
                                    py = yes_prob(VERIFY_Q[(f, v)]); dv = det_now.get(f)
                                    ok = py >= 0.5 and (dv is None or dv == v)
                                    vrec.update(p_yes=round(py, 4), detector=dv, ok=ok)
                                f_ver.write(json.dumps(vrec) + "\n")
                                if ok:
                                    accepted[f] = (v, origin); break
                        if accepted:
                            after = dict(confirmed, **{f: v for f, (v, _) in accepted.items()})
                            desc = "; ".join(DESC[(f, v)] for f, (v, _) in accepted.items())
                            msg = call(ALERT_CHECKED_Q.format(desc=desc), sp_alert, "alert").outputs[0].text.strip()
                            f_alerts.write(json.dumps(dict(t=t, first_seen=t, p_yes=0.0, src=src,
                                                           origin={f: o_ for f, (_, o_) in accepted.items()},
                                                           before=confirmed, after=after, message=msg)) + "\n")
                            f_alerts.flush(); f_ver.flush()
                            last_change.update({f: (t, confirmed[f]) for f in accepted})
                            confirmed = after
                    else:
                        confirmed = new
                    state, last_full_t = new, t
                f_steps.write(json.dumps(rec) + "\n")
            timeline.append((t, dict(state) if state else None))
        if stop:
            break
        offset += int(dur) + 1

    run_s = time.time() - t_run
    stream_s = timeline[-1][0] + 1 if timeline else 0
    with open(out / "timeline.csv", "w") as f:
        f.write("sec,patient_state,posture,other_person,exercising\n")
        for t, s in timeline:
            if s:
                f.write(f"{int(t)},{s['patient_state']},{s['posture']},{int(s['other_person'])},{int(s['exercising'])}\n")
    stats = dict(engine=f"vllm {vllm.__version__}", stream=args.stream, segments=segments, stream_seconds=stream_s,
                 run_seconds=run_s, realtime_factor=stream_s / max(run_s, 1e-9), frames=n_frames, steps=n_steps,
                 full_answers=len(timers["state"]), alerts=len(timers["alert"]),
                 mean_s={k: (float(np.mean(v)) if v else None) for k, v in timers.items()},
                 sum_s={k: float(np.sum(v)) for k, v in timers.items()},
                 prompt_tokens_mean=float(np.mean(tokens["prompt"])) if tokens["prompt"] else None,
                 cached_token_share=float(np.sum(tokens["cached"]) / max(np.sum(tokens["prompt"]), 1)),
                 gpu_used_gb=gpu_used_gb(), gpu_mem_fraction=args.gpu_mem, perception="text",
                 trigger="+".join(s for s, on in (("head(replayed)", head_t), ("detector", args.trigger_detector),
                                                  ("diff", args.trigger_diff)) if on),
                 alert_rule="change" + ("+verify" if args.verify else ""), verify_calls=len(timers["verify"]),
                 alert_fields=list(alert_fields), flipback=args.flipback, flipback_skipped=n_flip)
    json.dump(stats, open(out / "stats.json", "w"), indent=1)
    print("[done]", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()

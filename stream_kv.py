#!/usr/bin/env python3
"""KV-cache streaming for Qwen2.5-VL on thermal ward clips (training-free).

Each new frame is encoded ONCE and appended to the LLM KV cache. Every `stride` seconds
four one-word questions are appended, the answer distribution is read from the logits,
and the question tokens are rolled back, so the cache only ever holds the video stream.

Cache policies (frame granularity, the text prefix always stays as attention sink):
  full        keep every frame
  window      keep the last W frames                      (StreamingLLM / StreamingVLM style)
  redundancy  keep at most B frames; evict the frame most similar to its predecessor
              (temporal-redundancy eviction, InfiniPot-V style, frame-level)
  event       keep the last W frames plus up to A "anchor" frames (event-anchored retention).
              What marks an anchor is set by --trigger:
                vlm        the model's own decision (all four fields) changed      [default]
                vlm_state  the model's patient_state changed
                pipe       the original pipeline's state changed (fast system guides the slow
                           system's memory; the pipeline output is causal)
                oracle     the ground-truth state changed (diagnostic upper bound, not deployable)
                diff       the newest frame differs from the last anchor by more than --diff-thr
                           (label-free pixel novelty)
                uniform    one frame every --every seconds (same budget, no event selection)
                sink       the first A frames of the stream (frame-level attention sink)
              Event triggers anchor the two newest frames at the decision step where they fire.
Baseline mode:
  reprefill   no cache reuse: re-encode the last K frames for every decision
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from stream_vlm import load_clip, PROMPT_HEAD

# Every answer option is a single token in the Qwen vocabulary (letters / Yes / No), so the
# first-token distribution is a clean multiple-choice score.
QUESTIONS = {
    "state": ("Question: where is the patient at the current moment (the last frame)?\n"
              "A. lying on the bed (body horizontal)\n"
              "B. sitting on the bed or on the bed edge (upper body upright)\n"
              "C. not on the bed (standing, walking, in a chair, or the bed is empty)\n"
              "Answer with the letter only.",
              {"lying": ["A"], "sitting": ["B"], "off_bed": ["C"]}),
    "posture": ("Question: if the patient is lying on the bed at the current moment, how?\n"
                "A. flat on the back (supine)\n"
                "B. on the left or right side\n"
                "Answer with the letter only.",
                {"supine": ["A"], "side": ["B"]}),
    "other": ("Question: at the current moment, is another person (nurse, therapist or visitor) standing next to "
              "the bed or touching the patient? Answer Yes or No.",
              {"1": ["Yes", "yes"], "0": ["No", "no"]}),
    "exercise": ("Question: during these recent seconds, has the patient been repeatedly raising or moving the arms "
                 "or legs as a rehabilitation exercise? Answer Yes or No.",
                 {"1": ["Yes", "yes"], "0": ["No", "no"]}),
}


# ----------------------------------------------------------------------------- cache helpers

def kv_get(cache):
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def kv_set(cache, kvs):
    if hasattr(cache, "layers"):
        for l, (k, v) in zip(cache.layers, kvs):
            l.keys, l.values = k, v
    else:
        cache.key_cache = [k for k, _ in kvs]
        cache.value_cache = [v for _, v in kvs]
    if hasattr(cache, "_seen_tokens"):
        cache._seen_tokens = kvs[0][0].shape[-2]


def kv_keep(cache, spans):
    """Keep only the given [start, end) token spans (physical indices), in order."""
    idx = torch.cat([torch.arange(s, e) for s, e in spans]).to(kv_get(cache)[0][0].device)
    kv_set(cache, [(k.index_select(-2, idx), v.index_select(-2, idx)) for k, v in kv_get(cache)])


def kv_len(cache):
    kvs = kv_get(cache)
    return 0 if not kvs or kvs[0][0] is None else int(kvs[0][0].shape[-2])


# ----------------------------------------------------------------------------- streamer

class KVStreamer:
    def __init__(self, model_path, scale):
        from transformers import AutoProcessor
        from transformers import AutoModelForImageTextToText as M  # Qwen2.5-VL and Qwen3-VL
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.tok = self.processor.tokenizer
        kw = dict(local_files_only=True, attn_implementation="sdpa")
        try:  # transformers 5 renamed torch_dtype -> dtype and needs `accelerate` for device_map
            m = M.from_pretrained(model_path, dtype=torch.bfloat16, **kw)
        except TypeError:
            m = M.from_pretrained(model_path, torch_dtype=torch.bfloat16, **kw)
        self.model = m.to("cuda").eval()
        print(f"[model] {type(self.model).__name__}", flush=True)
        self.dev = self.model.device
        inner = getattr(self.model, "model", self.model)
        self.rope_fn = getattr(self.model, "get_rope_index", None) or inner.get_rope_index
        self.choice_ids = {}
        for q, (_, choices) in QUESTIONS.items():
            self.choice_ids[q] = {lab: sorted({self.tok.encode(w, add_special_tokens=False)[0] for w in words})
                                  for lab, words in choices.items()}

    # -- low level -----------------------------------------------------------------------
    def _forward(self, cache, enc, next_pos):
        ids = enc["input_ids"].to(self.dev)
        self.last_ids = ids
        grid = enc.get("image_grid_thw")
        pos, _ = self.rope_fn(ids, image_grid_thw=grid.to(self.dev) if grid is not None else None,
                              video_grid_thw=None, attention_mask=torch.ones_like(ids))
        pos = pos + next_pos
        L0 = kv_len(cache)
        cp = torch.arange(L0, L0 + ids.shape[1], device=self.dev)
        kw = dict(input_ids=ids, position_ids=pos, past_key_values=cache, use_cache=True,
                  cache_position=cp, logits_to_keep=1, return_dict=True)
        if grid is not None:
            kw["pixel_values"] = enc["pixel_values"].to(self.dev, dtype=self.model.dtype)
            kw["image_grid_thw"] = grid.to(self.dev)
        with torch.inference_mode():
            out = self.model(**kw)
        return out.logits[0, -1].float(), int(pos.max().item()) + 1, ids.shape[1]

    def encode_text(self, cache, text, next_pos):
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False)
        return self._forward(cache, enc, next_pos)

    def encode_frame(self, cache, t, img, next_pos, note=""):
        text = f"\n[t = {t:.0f} s]{(' ' + note) if note else ''} <|vision_start|><|image_pad|><|vision_end|>"
        enc = self.processor(text=[text], images=[img], return_tensors="pt")
        return self._forward(cache, enc, next_pos)

    def ask_all(self, cache, next_pos):
        """Append each question, read the answer distribution, roll the cache back."""
        L0 = kv_len(cache)
        probs = {}
        for q, (text, _) in QUESTIONS.items():
            logits, _, _ = self.encode_text(cache, "\n" + text + "<|im_end|>\n<|im_start|>assistant\n", next_pos)
            lp = torch.log_softmax(logits, -1)
            scores = {lab: torch.logsumexp(lp[ids], 0).item() for lab, ids in self.choice_ids[q].items()}
            m = max(scores.values())
            z = sum(math.exp(s - m) for s in scores.values())
            probs[q] = {lab: math.exp(s - m) / z for lab, s in scores.items()}
            kv_keep(cache, [(0, L0)])
        return probs

    def ask_json(self, cache, next_pos, max_new=72):
        """Same question/answer format as the windowed runs (stream_vlm.PROMPT_TAIL): greedily
        generate the JSON answer on top of the cached stream, then roll the cache back."""
        from stream_vlm import PROMPT_TAIL, parse_answer
        L0 = kv_len(cache)
        logits, pos, _ = self.encode_text(cache, PROMPT_TAIL + "<|im_end|>\n<|im_start|>assistant\n", next_pos)
        stop = {self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id}
        out_ids = []
        for _ in range(max_new):
            nid = int(torch.argmax(logits))
            if nid in stop:
                break
            out_ids.append(nid)
            if "}" in self.tok.decode([nid]):
                break
            logits, pos, _ = self._forward(cache, {"input_ids": torch.tensor([[nid]])}, pos)
        kv_keep(cache, [(0, L0)])
        raw = self.tok.decode(out_ids)
        return raw, parse_answer(raw)

    def answer(self, cache, next_pos, mode):
        if mode == "json":
            raw, a = self.ask_json(cache, next_pos)
            return dict(raw=raw, parse_ok=a["parse_ok"]), dict(
                patient_state=a["patient_state"], posture=a["posture"],
                other_person=a["other_person"], exercising=a["exercising"])
        probs = self.ask_all(cache, next_pos)
        return dict(probs=probs), decide(probs)

    def new_stream(self, k_hint, extra=""):
        from transformers import DynamicCache
        cache = DynamicCache()
        prefix = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
                  + PROMPT_HEAD.format(k=k_hint, dt=1).replace(
                      "You receive the most recent", "You receive the live stream, the most recent") + extra)
        _, next_pos, n = self.encode_text(cache, prefix, 0)
        return cache, next_pos, n


def decide(probs):
    st = max(probs["state"], key=probs["state"].get)
    po = max(probs["posture"], key=probs["posture"].get) if st == "lying" else "unknown"
    return dict(patient_state=st, posture=po, other_person=probs["other"]["1"] > 0.5,
                exercising=probs["exercise"]["1"] > 0.5)


def held(seq, sec):
    """Value of a per-second label sequence at `sec`, holding the last known value over gaps
    (None / "unknown")."""
    for s in range(min(int(sec), len(seq) - 1), -1, -1):
        if seq[s] not in (None, "unknown"):
            return seq[s]
    return None


def run_clip(S, frames, dur, args, ctx):
    """Process one clip as a stream. Returns decision rows. ctx may hold per-second label
    sequences for the pipe / oracle triggers."""
    rows = []
    stride_steps = int(round(args.stride * args.sample_fps))
    if args.policy == "reprefill":
        for i in range(0, len(frames), stride_steps):
            t0 = time.time()
            cache, next_pos, _ = S.new_stream(args.k)
            for t, img, _ in frames[max(0, i - args.k + 1): i + 1]:
                _, next_pos, _ = S.encode_frame(cache, t, img, next_pos)
            extra, dec = S.answer(cache, next_pos, args.answer)
            torch.cuda.synchronize()
            rows.append(dict(t=frames[i][0], **extra, **dec, cache_tokens=kv_len(cache),
                             latency=time.time() - t0, frames_kept=min(args.k, i + 1)))
            del cache
        return rows

    cache, next_pos, n_prefix = S.new_stream(args.k)
    spans = []           # per kept frame: dict(t, start, end, gray, anchor)
    prev_dec = None
    prev_ext = None      # last label seen by the pipe / oracle trigger
    ref_gray = None      # reference frame of the diff trigger (last anchor)
    n_fired = 0
    ext = ctx.get("pipe") if args.trigger == "pipe" else ctx.get("gt") if args.trigger == "oracle" else None
    for i, (t, img, gray) in enumerate(frames):
        t0 = time.time()
        L0 = kv_len(cache)
        _, next_pos, n = S.encode_frame(cache, t, img, next_pos)
        mark = ((args.trigger == "uniform" and i > 0 and int(round(t)) % args.every == 0)
                or (args.trigger == "sink" and i < args.anchors))
        spans.append(dict(t=t, start=L0, end=L0 + n, gray=gray, anchor=mark))
        if ref_gray is None:
            ref_gray = gray
        # ---- eviction -----------------------------------------------------------------
        keep = list(range(len(spans)))
        if args.policy == "window":
            keep = keep[-args.window:]
        elif args.policy == "redundancy":
            while len(keep) > args.budget:
                cand = keep[1:-args.protect]  # never evict the first kept or the newest frames
                diffs = [float(np.mean(np.abs(spans[j]["gray"] - spans[keep[keep.index(j) - 1]]["gray"]))) for j in cand]
                keep.remove(cand[int(np.argmin(diffs))])
        elif args.policy == "event":
            recent = set(keep[-args.window:])
            anchors = [j for j in keep if spans[j]["anchor"] and j not in recent][-args.anchors:]
            keep = sorted(set(anchors) | recent)
        if len(keep) < len(spans):
            phys = [(0, n_prefix)] + [(spans[j]["start"], spans[j]["end"]) for j in keep]
            kv_keep(cache, phys)
            new_spans, pos = [], n_prefix
            for j in keep:
                s = spans[j]; ln = s["end"] - s["start"]
                new_spans.append(dict(s, start=pos, end=pos + ln)); pos += ln
            spans = new_spans
        enc_t = time.time() - t0
        # ---- decision -----------------------------------------------------------------
        if i % stride_steps == 0:
            t1 = time.time()
            extra, dec = S.answer(cache, next_pos, args.answer)
            torch.cuda.synchronize()
            key = (dec["patient_state"], dec["posture"], dec["other_person"], dec["exercising"])
            fire = False
            if args.trigger == "vlm":
                fire = prev_dec is not None and key != prev_dec
            elif args.trigger == "vlm_state":
                fire = prev_dec is not None and key[0] != prev_dec[0]
            elif ext is not None:
                v = held(ext, t)
                fire = v is not None and prev_ext is not None and v != prev_ext
                if v is not None:
                    prev_ext = v
            elif args.trigger == "diff":
                fire = float(np.mean(np.abs(gray - ref_gray))) > args.diff_thr
                if fire:
                    ref_gray = gray
            if fire:
                n_fired += 1
                spans[-1]["anchor"] = True
                if len(spans) > 1:
                    spans[-2]["anchor"] = True
            prev_dec = key
            rows.append(dict(t=t, **extra, **dec, cache_tokens=kv_len(cache), frames_kept=len(spans),
                             anchors=[s["t"] for s in spans if s["anchor"]], fired=fire,
                             latency=time.time() - t1 + enc_t, encode_s=enc_t, ask_s=time.time() - t1))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy", choices=["reprefill", "full", "window", "redundancy", "event"], default="full")
    ap.add_argument("--k", type=int, default=4, help="frames for reprefill")
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--budget", type=int, default=16)
    ap.add_argument("--protect", type=int, default=4)
    ap.add_argument("--anchors", type=int, default=8)
    ap.add_argument("--trigger", choices=["vlm", "vlm_state", "pipe", "oracle", "diff", "uniform", "sink"],
                    default="vlm", help="what marks an anchor frame (policy event only)")
    ap.add_argument("--diff-thr", type=float, default=8.0, help="diff trigger: mean abs gray diff (0-255)")
    ap.add_argument("--every", type=int, default=10, help="uniform trigger: seconds between anchors")
    ap.add_argument("--pipe-run", default="", help="pipe trigger: run dir of the original pipeline")
    ap.add_argument("--gt", default="", help="oracle trigger: ground-truth dir")
    ap.add_argument("--sample-fps", type=float, default=1.0)
    ap.add_argument("--stride", type=float, default=2.0)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--crop", choices=["none", "bed"], default="none")
    ap.add_argument("--only", default="")
    ap.add_argument("--answer", choices=["mcq", "json"], default="mcq",
                    help="mcq: one-token multiple-choice scoring; json: generate the same JSON as stream_vlm")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "config.json", "w"), indent=1)
    man = json.load(open(args.manifest))
    if args.only:
        man = [m for m in man if m["id"] in set(args.only.split(","))]
    t_start = time.time()
    S = KVStreamer(args.model, args.scale)
    print(f"[model] loaded in {time.time() - t_start:.0f}s", flush=True)
    torch.cuda.reset_peak_memory_stats()
    tot_lat = 0.0; n_dec = 0
    gt_all = None
    if args.trigger == "oracle":
        from evaluate import load_gt
        gt_all, _ = load_gt(args.gt)
    for m in man:
        frames, dur, _ = load_clip(Path(args.clips) / (m["id"] + m["ext"]), args.sample_fps, args.scale, args.crop, 0.6)
        ctx = {}
        if args.trigger == "pipe":
            from evaluate import load_baseline
            ctx["pipe"] = load_baseline(args.pipe_run, m["id"], m["fps"], m["dur"])["state"]
        if gt_all is not None:
            ctx["gt"] = gt_all.get(m["id"], {}).get("state", [])
        t0 = time.time()
        rows = run_clip(S, frames, dur, args, ctx)
        d = out / m["id"]; d.mkdir(exist_ok=True)
        with open(d / "windows.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        with open(d / "timeline.csv", "w") as f:
            f.write("sec,patient_state,posture,other_person,exercising,event\n")
            j = 0
            for sec in range(int(dur) + 1):
                while j + 1 < len(rows) and rows[j + 1]["t"] <= sec + 1e-6:
                    j += 1
                r = rows[j]
                f.write(f"{sec},{r['patient_state']},{r['posture']},{int(r['other_person'])},{int(r['exercising'])},none\n")
        tot_lat += sum(r["latency"] for r in rows); n_dec += len(rows)
        print(f"[clip] {m['id']} {dur:.0f}s video in {time.time() - t0:.1f}s, decisions={len(rows)}, "
              f"max_cache={max(r['cache_tokens'] for r in rows)} tok, peak_mem={torch.cuda.max_memory_allocated() / 1e9:.1f} GB, "
              f"fired={sum(bool(r.get('fired')) for r in rows)}",
              flush=True)
    stats = dict(policy=args.policy, trigger=args.trigger, answer=args.answer, wall_seconds=time.time() - t_start,
                 decisions=n_dec, concurrent=int(os.environ.get("WS_CONCURRENT", "1")),
                 mean_decision_latency=tot_lat / max(n_dec, 1),
                 peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
    json.dump(stats, open(out / "stats.json", "w"), indent=1)
    print("[done]", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""WardStream: a streaming VLM monitor for one thermal bed camera, assembled from existing
streaming-VideoLLM techniques (training-free, Qwen3-VL-8B).

  1. Frame-by-frame encoding with KV-cache reuse    (VideoLLM-online, StreamingVLM)
     every frame (1 fps, whole frame at native resolution) is encoded once and appended
     to the LLM KV cache; nothing is re-encoded.
  2. Attention sink + sliding window                (StreamingLLM, StreamingVLM)
     the system/task prompt stays at the head of the cache; only the last W frames stay
     in GPU attention, so GPU memory is constant however long the stream runs.
  3. Proactive response: deciding when to speak      (VideoLLM-online, MMDuet)
     every `step` seconds a one-token Yes/No question "did something happen that the
     nurse should know?" is scored on the cached stream. Only when it fires (or on a
     heartbeat) does the model generate the full structured state; when the state
     changed, it also writes a short alert sentence for the nurse.
     --trigger-head replaces the zero-shot Yes/No with MMDuet's informative head: a linear
     layer on the frozen final hidden state of each frame's last visual token (trained by
     train_head.py), whose per-frame scores are summed until they pass a threshold.
  4. KV offloading + retrieval for questions about the past   (ReKV)
     each frame's KV is copied to CPU memory when it is encoded. A question about the
     past ("when did the patient last get out of bed?") is matched against per-frame
     key summaries with the question's own query vectors (pre-RoPE q/k of every layer),
     the top-K frames are loaded back next to the sink and the recent window, and the
     answer is generated. Baselines with the same budget: recent window only, and K
     uniformly spaced frames.
  5. Perception from the existing monitoring pipeline (tool outputs as language, Socratic-Models
     style; detector marks drawn on the image, Set-of-Mark style)  --perception text|marks|both
     pipeline_signals.py runs the internship pipeline (YOLOv8-Pose, tracker, posture classifier,
     repetition counters) frame by frame. Its reading for the current frame is written next to the
     frame's timestamp ("detector: patient lying on the back; nobody else; repetitive arm movement")
     and/or its skeleton and boxes are drawn on the frame. The VLM stays frozen.
  6. Proactive alerts with several wake-up sources and a check before speaking  --alert-rule change
     wake-up sources (any of them makes the VLM generate the full state):
       --trigger-detector  the pipeline's reading (lying/sitting/off bed, someone else present)
                           changed and held for two frames (Dispider-style fast path)
       --trigger-head      the informative head (MMDuet), here trained on text-augmented features
       --trigger-diff THR  the frame differs from the last fired frame by more than THR (mean abs
                           gray difference, TimeChat-Online-style scene-change trigger, no training)
     candidate changes: a field where the VLM's new state or the detector's new reading differs from
     the last announced state. --verify asks one targeted Yes/No question per candidate ("is the
     patient out of the bed now?") and also requires the detector's current reading to agree when it
     has one; only checked changes are announced, each once, and the alert sentence is told which
     change was checked.

Several clips are concatenated into one long stream; stream time keeps running across clips.
Outputs in --out: steps.jsonl, alerts.jsonl, qa.jsonl, timeline.csv, stats.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch

from stream_vlm import load_clip, parse_answer
from stream_kv import KVStreamer, kv_get, kv_set, kv_keep, kv_len

TRIGGER_Q = ("\nQuestion: compare the last frame with the frames a few seconds earlier. Did something just happen "
             "that the ward nurse should be told about: the patient sat up, lay down, got out of or into the bed, "
             "turned over, started or stopped exercising, or a person arrived at or left the bedside? "
             "Answer Yes or No.<|im_end|>\n<|im_start|>assistant\n")
ALERT_Q = ("\nIn one short sentence for the ward nurse, say what just changed for the patient."
           "<|im_end|>\n<|im_start|>assistant\n")
QA_TAIL = (" Every frame you have seen is labelled with its stream time [t = ... s]. Answer with one JSON object "
           "only: {\"happened\": true or false, \"time_s\": the time in seconds, or null}")
QA = {
    "exit": "Question about the past: when did the patient most recently get out of the bed (leave the bed)?",
    "visit": "Question about the past: when did another person (nurse, therapist or visitor) most recently come to "
             "the bedside?",
    "exercise": "Question about the past: when did the patient most recently do rehabilitation exercises on the bed "
                "(repeatedly raising or moving the arms or legs)?",
}

# ---- 5. perception from the existing monitoring pipeline (pipeline_signals.py), as text and/or marks
PERC_TEXT_NOTE = ("\n\nEach frame is preceded by the readings of a separate pose detector running on the same camera "
                  "(YOLOv8-Pose keypoints, a person tracker and a posture classifier from the ward's existing "
                  "monitoring system). Use them together with the image; they can be wrong.")
PERC_MARK_NOTE = ("\n\nThe same detector's output is drawn on each frame: a GREEN skeleton marks the patient's detected "
                  "body keypoints and YELLOW boxes mark the other people it tracks.")
STATE_TXT = {"supine": "patient lying on the back", "left": "patient lying on the side",
             "right": "patient lying on the side", "sitting-edge": "patient sitting on the bed edge",
             "off-bed": "patient not on the bed"}
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14),
            (14, 16), (0, 5), (0, 6)]

# ---- 6. proactive alerts: detector wake-up and the check before speaking
DET_STATE = {"supine": "lying", "left": "lying", "right": "lying", "sitting-edge": "sitting", "off-bed": "off_bed"}
FIELDS = ("patient_state", "other_person", "exercising")
NOW = " at the current moment (the last frame)"
VERIFY_Q = {
    ("patient_state", "lying"): "Is the patient lying down on the bed" + NOW + "?",
    ("patient_state", "sitting"): "Is the patient sitting up on the bed or sitting on the bed edge" + NOW + "?",
    ("patient_state", "off_bed"): "Is the patient out of the bed" + NOW + " (standing, walking, in a chair, or the "
                                  "bed is empty)? Residual heat left on the mattress is not a person.",
    ("other_person", True): "Is another person (nurse, therapist or visitor) standing next to the bed or touching the "
                            "patient" + NOW + "?",
    ("other_person", False): "Is the patient alone" + NOW + ", with nobody else next to the bed?",
    ("exercising", True): "During the last few seconds, has the patient been repeatedly raising or moving the arms or "
                          "legs as a rehabilitation exercise?",
    ("exercising", False): "During the last few seconds, has the patient been resting, without repeated arm or leg "
                           "movements?",
}
DESC = {("patient_state", "lying"): "the patient is lying on the bed",
        ("patient_state", "sitting"): "the patient is sitting up",
        ("patient_state", "off_bed"): "the patient is out of the bed",
        ("other_person", True): "another person is at the bedside",
        ("other_person", False): "nobody else is at the bedside any more",
        ("exercising", True): "the patient is exercising",
        ("exercising", False): "the patient stopped exercising"}
ALERT_CHECKED_Q = ("\nThe monitor has just checked this change: {desc}. In one short sentence for the ward nurse, say "
                   "what just changed for the patient.<|im_end|>\n<|im_start|>assistant\n")


def det_reading(r):
    """The pipeline's reading in the VLM's answer vocabulary (fields it has no opinion on are left out)."""
    if r is None:
        return {}
    out = {"other_person": r["others"] > 0}
    if r["state"] in DET_STATE:
        out["patient_state"] = DET_STATE[r["state"]]
    return out


def load_signals(d, cid):
    p = Path(d) / f"{cid}.jsonl"
    if not p.exists():
        return None, []
    rows = [json.loads(l) for l in open(p)]
    return rows[0], rows[1:]


def signal_at(hdr, recs, t_clip):
    """The pipeline's reading for the video frame the VLM sees at t_clip (same index as load_clip)."""
    if not recs:
        return None
    return recs[min(len(recs) - 1, int(round(t_clip * hdr["fps"])))]


def perception_text(r):
    if r is None:
        return ""
    st = STATE_TXT.get(r["state"], "patient posture undecided") if r["patient"] else "no patient detected"
    o = r["others"]
    ot = "nobody else" if o == 0 else f"{o} other person" + ("s" if o > 1 else "")
    mv = [n for k, n in (("up", "arm"), ("low", "leg"), ("off", "whole-body")) if r["ex"][k][0]]
    reps = max(v[1] for v in r["ex"].values())
    mt = f"repetitive {'/'.join(mv)} movement ({reps} reps)" if mv else "no repetitive limb movement"
    return f"(detector: {st}; {ot}; {mt})"


def draw_marks(img, r, scale):
    from PIL import ImageDraw
    if r is None:
        return img
    img = img.copy()
    d = ImageDraw.Draw(img)
    w = max(1, int(round(scale)))
    k = r.get("pkp")
    if k:
        for a, b in SKELETON:
            if k[a][2] > 0.3 and k[b][2] > 0.3:
                d.line([(k[a][0] * scale, k[a][1] * scale), (k[b][0] * scale, k[b][1] * scale)], fill=(0, 255, 0), width=w)
    for b in r.get("obox") or []:
        d.rectangle([b[0] * scale, b[1] * scale, b[2] * scale, b[3] * scale], outline=(255, 255, 0), width=w)
    return img


class QKProbe:
    """Forward hooks that grab the pre-RoPE query / key vectors of every LLM layer and keep
    their mean over the tokens of the current chunk (q_norm / k_norm outputs in Qwen3)."""

    def __init__(self, model):
        cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
        self.hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.hq, self.hkv = cfg.num_attention_heads, cfg.num_key_value_heads
        mods = dict((n, m) for n, m in model.named_modules() if "visual" not in n)
        kn = sorted([n for n in mods if n.endswith("self_attn.k_norm")], key=self._layer)
        qn = sorted([n for n in mods if n.endswith("self_attn.q_norm")], key=self._layer)
        if not kn:  # models without QK-norm: use the projections
            kn = sorted([n for n in mods if n.endswith("self_attn.k_proj")], key=self._layer)
            qn = sorted([n for n in mods if n.endswith("self_attn.q_proj")], key=self._layer)
        self.mode = None
        self.k = [None] * len(kn)
        self.q = [None] * len(qn)
        for i, n in enumerate(kn):
            mods[n].register_forward_hook(self._hook(i, "k"))
        for i, n in enumerate(qn):
            mods[n].register_forward_hook(self._hook(i, "q"))
        print(f"[probe] {len(kn)} key hooks, {len(qn)} query hooks ({kn[0] if kn else '-'})", flush=True)

    @staticmethod
    def _layer(name):
        m = re.search(r"layers\.(\d+)\.", name)
        return int(m.group(1)) if m else -1

    def _hook(self, i, kind):
        def h(mod, inp, out):
            if self.mode != kind:
                return
            x = out[0]                                  # (L, H, D) or (L, H*D)
            if x.dim() == 2:
                x = x.view(x.shape[0], -1, self.hd)
            (self.k if kind == "k" else self.q)[i] = x.float().mean(0)   # (H, D)
        return h

    def key_rep(self):
        return torch.stack(self.k).half()                                    # (layers, Hkv, D)

    def query_rep(self):
        q = torch.stack(self.q)                                              # (layers, Hq, D)
        return q.view(q.shape[0], self.hkv, self.hq // self.hkv, -1).mean(2).half()


class HiddenGrab:
    """Output of the LLM's final norm (what the LM head reads), captured while a frame is encoded."""

    def __init__(self, model):
        name, mod = [(n, m) for n, m in model.named_modules() if n.endswith("language_model.norm")][0]
        self.on, self.h = False, None
        mod.register_forward_hook(self._hook)
        print(f"[hidden] hook on {name}", flush=True)

    def _hook(self, mod, inp, out):
        if self.on:
            self.h = (out[0] if isinstance(out, tuple) else out)[0].detach()     # (L, H)


class InfoHead:
    """MMDuet-style informative head trained by train_head.py. Cross-fitted: one head per fold,
    and each clip is scored by the head that did not see it in training; clips outside the
    training set use the head trained on everything (last row)."""

    def __init__(self, path, dev):
        z = np.load(path, allow_pickle=True)
        t = lambda k: torch.tensor(z[k], dtype=torch.float32, device=dev)
        self.mu, self.sd, self.W, self.b, self.thr = t("mu"), t("sd"), t("W"), t("b"), z["thr"]
        self.fold = dict(zip([str(c) for c in z["clips"]], [int(f) for f in z["fold"]]))
        self.full = len(self.thr) - 1

    def _f(self, clip):
        return self.fold.get(clip, self.full)

    def score(self, h, clip):
        f = self._f(clip)
        return float(torch.sigmoid(((h.float() - self.mu[f]) / self.sd[f]) @ self.W[f] + self.b[f]))

    def threshold(self, clip):
        return float(self.thr[self._f(clip)])


def generate(S, cache, next_pos, prompt, max_new, stop_brace):
    """Greedy generation on top of the cached stream, then roll the cache back."""
    L0 = kv_len(cache)
    logits, pos, _ = S.encode_text(cache, prompt, next_pos)
    stop = {S.tok.convert_tokens_to_ids("<|im_end|>"), S.tok.eos_token_id}
    out = []
    for _ in range(max_new):
        nid = int(torch.argmax(logits))
        if nid in stop:
            break
        out.append(nid)
        if stop_brace and "}" in S.tok.decode([nid]):
            break
        logits, pos, _ = S._forward(cache, {"input_ids": torch.tensor([[nid]])}, pos)
    kv_keep(cache, [(0, L0)])
    return S.tok.decode(out).strip()


def parse_qa(raw):
    m = re.search(r"\{.*\}", raw, re.S)
    d = {}
    if m:
        try:
            d = json.loads(m.group(0))
        except Exception:
            d = {}
    h = d.get("happened")
    if isinstance(h, str):
        h = h.strip().lower() in ("true", "yes")
    ts = d.get("time_s")
    try:
        ts = float(ts) if ts is not None else None
    except Exception:
        ts = None
    return dict(happened=bool(h) if h is not None else None, time_s=ts, parse_ok=bool(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stream", required=True, help="comma-separated clip ids, played back to back")
    ap.add_argument("--window", type=int, default=4, help="recent frames kept in GPU attention")
    ap.add_argument("--scale", type=float, default=1.0, help="1.0 = native 384x288 thermal frame")
    ap.add_argument("--crop", choices=["none", "bed"], default="none")
    ap.add_argument("--step", type=int, default=2, help="seconds between trigger checks")
    ap.add_argument("--trigger-thr", type=float, default=0.5)
    ap.add_argument("--trigger-head", default="", help="npz from train_head.py: use the trained informative "
                    "head instead of the zero-shot Yes/No question")
    ap.add_argument("--speak-on-fire", action="store_true", help="with --trigger-head: write an alert every time "
                    "the head fires (MMDuet), instead of the two-answer state-change debounce")
    ap.add_argument("--trigger-detector", action="store_true", help="wake up when the pipeline's reading changes "
                    "(needs --signals)")
    ap.add_argument("--trigger-diff", type=float, default=0, help="wake up when the 96x72 gray frame differs from "
                    "the last fired frame by more than this (0 = off)")
    ap.add_argument("--alert-rule", choices=["debounce", "change"], default="debounce",
                    help="debounce: two consecutive answers agree on a change; change: candidate changes from the "
                         "VLM and the detector, announced once (checked first with --verify)")
    ap.add_argument("--alert-fields", default="patient_state,other_person,exercising",
                    help="fields whose changes are announced; the others only update the held state")
    ap.add_argument("--flipback", type=float, default=0, help="with --alert-rule change: do not announce a return to "
                    "the value a field just left within this many seconds (no A->B->A flicker alerts)")
    ap.add_argument("--verify", action="store_true", help="with --alert-rule change: targeted Yes/No check plus "
                    "detector agreement before an alert")
    ap.add_argument("--perception", choices=["none", "text", "marks", "both"], default="none",
                    help="give the VLM the existing pipeline's per-frame readings (pipeline_signals.py)")
    ap.add_argument("--signals", default="", help="directory of <clip>.jsonl from pipeline_signals.py")
    ap.add_argument("--dump-features", action="store_true", help="save each frame's last-visual-token hidden state")
    ap.add_argument("--features-only", action="store_true", help="only encode frames (and dump features)")
    ap.add_argument("--heartbeat", type=int, default=30, help="refresh the full state at least this often (s)")
    ap.add_argument("--qa-every", type=int, default=240, help="ask the past-event questions every N s (0 = never)")
    ap.add_argument("--qa-methods", default="window,rekv,uniform")
    ap.add_argument("--retrieve", type=int, default=16, help="frames loaded back for a question")
    ap.add_argument("--no-archive", action="store_true", help="do not offload KV to CPU (no questions)")
    ap.add_argument("--max-seconds", type=float, default=0, help="stop after this much stream time")
    ap.add_argument("--barrier-dir", default="", help="wait here until --barrier-n processes have loaded")
    ap.add_argument("--barrier-n", type=int, default=1)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "config.json", "w"), indent=1)
    man = {m["id"]: m for m in json.load(open(args.manifest))}
    archive_on = not args.no_archive and not args.features_only

    t_load = time.time()
    S = KVStreamer(args.model, args.scale)
    probe = QKProbe(S.model)
    grab = HiddenGrab(S.model) if (args.trigger_head or args.dump_features) else None
    head = InfoHead(args.trigger_head, S.dev) if args.trigger_head else None
    pad_id = S.tok.convert_tokens_to_ids("<|image_pad|>")
    feats, feat_meta = [], dict(t=[], clip=[])
    acc = 0.0   # informative scores summed since the last full answer (MMDuet)
    yes = S.tok.encode("Yes", add_special_tokens=False)[0]; no = S.tok.encode("No", add_special_tokens=False)[0]
    print(f"[model] loaded in {time.time() - t_load:.0f}s", flush=True)
    if args.barrier_dir:
        Path(args.barrier_dir).mkdir(parents=True, exist_ok=True)
        (Path(args.barrier_dir) / f"{os.getpid()}").touch()
        while len(list(Path(args.barrier_dir).iterdir())) < args.barrier_n:
            time.sleep(1)
    torch.cuda.reset_peak_memory_stats()

    use_text = args.perception in ("text", "both"); use_marks = args.perception in ("marks", "both")
    assert not use_marks or args.crop == "none", "marks are drawn in full-frame coordinates"
    extra = (PERC_TEXT_NOTE if use_text else "") + (PERC_MARK_NOTE if use_marks else "")
    cache, next_pos, n_prefix = S.new_stream(args.window, extra)
    win = []                         # frames in GPU attention: dict(idx, start, end)
    arch_t, arch_kv, arch_rep = [], [], []
    segments, offset = [], 0
    f_steps = open(out / "steps.jsonl", "w"); f_alerts = open(out / "alerts.jsonl", "w"); f_qa = open(out / "qa.jsonl", "w")
    f_ver = open(out / "verify.jsonl", "w")
    timers = {k: [] for k in ("encode", "head", "trigger", "state", "verify", "alert", "qa_window", "qa_rekv",
                              "qa_uniform")}
    assert not args.trigger_detector or args.signals, "--trigger-detector needs --signals"
    det_now, det_prev, det_stable, det_changes = {}, {}, {}, {}   # detector wake-up (6.)
    ref_gray = None                                               # diff wake-up (6.)
    woken = bool(head or args.trigger_detector or args.trigger_diff)
    last_change, n_flip = {}, 0      # field -> (time of the last announced change, value it left)

    def yes_prob(q):
        Lq = kv_len(cache)
        lg, _, _ = S.encode_text(cache, "\nQuestion: " + q + " Answer Yes or No.<|im_end|>\n<|im_start|>assistant\n",
                                 next_pos)
        kv_keep(cache, [(0, Lq)])
        lp = torch.log_softmax(lg, -1)
        return float(torch.softmax(lp[[yes, no]], 0)[0])
    state, last_full_t, timeline = None, None, []
    confirmed, pending, pending_t = None, None, None
    alert_fields = tuple(f for f in FIELDS if f in args.alert_fields.split(","))
    key = lambda s: tuple(s[f] for f in alert_fields)
    next_q = args.qa_every if args.qa_every else float("inf")
    n_frames = n_steps = 0; t_run = time.time(); stop = False

    for cid in args.stream.split(","):
        m = man[cid]
        frames, dur, _ = load_clip(Path(args.clips) / (cid + m["ext"]), 1.0, args.scale, args.crop, 0.6)
        need_sig = args.perception != "none" or args.trigger_detector
        sig_hdr, sig = load_signals(args.signals, cid) if need_sig else (None, [])
        if need_sig and not sig:
            print(f"[warn] no pipeline signals for {cid}", flush=True)
        det_now, det_prev, det_stable, det_changes = {}, {}, {}, {}   # new clip = new scene: no change across the cut
        segments.append(dict(clip=cid, offset=offset, dur=dur, frames=len(frames)))
        for t_clip, img, gray in frames:
            t = offset + t_clip
            if args.max_seconds and t >= args.max_seconds:
                stop = True; break
            if t_clip == 0:
                ref_gray = gray
            # ---- 1. encode the frame once, append to the cache ----------------------------
            t0 = time.time(); L0 = kv_len(cache)
            probe.mode = "k" if archive_on else None
            if grab:
                grab.on = True
            note = ""
            if sig:   # ---- 5. the existing pipeline's reading for this very frame (causal)
                r = signal_at(sig_hdr, sig, t_clip)
                note = perception_text(r) if use_text else ""
                img = draw_marks(img, r, args.scale) if use_marks else img
                if t_clip == 0:
                    print(f"[perception] {cid} t={t:.0f} note={note!r} marks={use_marks}", flush=True)
                # 6. detector wake-up: a field changed and the new value held for two frames
                det_now = det_reading(r)
                for f, v in det_now.items():
                    if det_prev.get(f) == v and det_stable.get(f) != v:
                        if f in det_stable:
                            det_changes[f] = v
                        det_stable[f] = v
                det_prev = det_now
            _, next_pos, n = S.encode_frame(cache, t, img, next_pos, note)
            probe.mode = None
            if grab:
                grab.on = False
                h = grab.h[int((S.last_ids[0] == pad_id).nonzero()[-1])]      # last visual token
                if args.dump_features:
                    feats.append(h.half().cpu()); feat_meta["t"].append(t); feat_meta["clip"].append(cid)
                if head:
                    th = time.time(); acc += head.score(h, cid); timers["head"].append(time.time() - th)
            if archive_on:   # ---- 4a. offload this frame's KV to CPU, keep a key summary on GPU
                arch_kv.append([(k[..., L0:L0 + n, :].to("cpu"), v[..., L0:L0 + n, :].to("cpu")) for k, v in kv_get(cache)])
                arch_rep.append(probe.key_rep()); arch_t.append(t)
            win.append(dict(idx=n_frames, start=L0, end=L0 + n)); n_frames += 1
            # ---- 2. sink + sliding window: evict the oldest frame from GPU attention ------
            if len(win) > args.window:
                win = win[-args.window:]
                kv_keep(cache, [(0, n_prefix)] + [(w["start"], w["end"]) for w in win])
                pos = n_prefix
                for w in win:
                    ln = w["end"] - w["start"]; w["start"], w["end"] = pos, pos + ln; pos += ln
            torch.cuda.synchronize(); timers["encode"].append(time.time() - t0)
            if args.features_only:
                timeline.append((t, None))
                continue

            # ---- 3. proactive response: decide whether to speak ---------------------------
            if int(round(t)) % args.step == 0:
                n_steps += 1
                src, p_yes = [], 0.0
                if head:   # trained informative head: summed per-frame scores pass the threshold
                    p_yes = acc
                    if acc >= head.threshold(cid):
                        src.append("head")
                if args.trigger_detector and det_changes:     # 6. the pipeline's reading changed
                    src.append("detector")
                if args.trigger_diff:                          # 6. scene change against the last fired frame
                    if float(np.mean(np.abs(gray - ref_gray))) > args.trigger_diff:
                        src.append("diff"); ref_gray = gray
                if not woken:   # zero-shot: one-token Yes/No question on the cached stream
                    t1 = time.time(); Lc = kv_len(cache)
                    logits, _, _ = S.encode_text(cache, TRIGGER_Q, next_pos)
                    kv_keep(cache, [(0, Lc)])
                    lp = torch.log_softmax(logits, -1); p_yes = float(torch.softmax(lp[[yes, no]], 0)[0])
                    timers["trigger"].append(time.time() - t1)
                    if p_yes >= args.trigger_thr:
                        src.append("yesno")
                fired = bool(src)
                det_step, det_changes = det_changes, {}
                # speak (generate the full state) when the trigger fires, when a change is waiting
                # for confirmation, or on the heartbeat
                call = state is None or fired or pending is not None or (t - last_full_t >= args.heartbeat)
                rec = dict(t=t, p_yes=round(p_yes, 4), fired=fired, src=src, called=call)
                if det_step:
                    rec["det"] = det_step
                if call:
                    acc = 0.0
                    t2 = time.time()
                    raw, a = S.ask_json(cache, next_pos)
                    timers["state"].append(time.time() - t2)
                    new = {k: a[k] for k in ("patient_state", "posture", "other_person", "exercising", "event")}
                    rec.update(new, raw=raw)
                    # alert only on a change of (state, other person, exercising) that two consecutive
                    # answers agree on (debounce, like the 6-frame vote of the original pipeline).
                    # --speak-on-fire: MMDuet's rule instead, respond whenever the trained head fires.
                    # --alert-rule change (6.): candidates from the VLM and the detector, checked, said once.
                    if args.alert_rule == "change" and confirmed is not None:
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
                                cands = [(v, o) for v, o in cands if v != lc[1]]
                            for v, origin in cands:
                                ok, vrec = True, dict(t=t, field=f, value=v, origin=origin, src=src)
                                if args.verify:
                                    t5 = time.time(); py = yes_prob(VERIFY_Q[(f, v)]); timers["verify"].append(time.time() - t5)
                                    dv = det_now.get(f)
                                    ok = py >= 0.5 and (dv is None or dv == v)
                                    vrec.update(p_yes=round(py, 4), detector=dv, ok=ok)
                                f_ver.write(json.dumps(vrec) + "\n")
                                if ok:
                                    accepted[f] = (v, origin); break
                        if accepted:
                            after = dict(confirmed, **{f: v for f, (v, _) in accepted.items()})
                            desc = "; ".join(DESC[(f, v)] for f, (v, _) in accepted.items())
                            t3 = time.time()
                            msg = generate(S, cache, next_pos, ALERT_CHECKED_Q.format(desc=desc), 40, False)
                            timers["alert"].append(time.time() - t3)
                            f_alerts.write(json.dumps(dict(t=t, first_seen=t, p_yes=round(p_yes, 4), src=src,
                                                           origin={f: o for f, (_, o) in accepted.items()},
                                                           before=confirmed, after=after, message=msg)) + "\n")
                            f_alerts.flush(); f_ver.flush()
                            last_change.update({f: (t, confirmed[f]) for f in accepted})
                            confirmed = after
                    elif args.alert_rule == "change":
                        confirmed = new
                    elif args.speak_on_fire and head and "head" in src:
                        t3 = time.time()
                        msg = generate(S, cache, next_pos, ALERT_Q, 40, False)
                        timers["alert"].append(time.time() - t3)
                        f_alerts.write(json.dumps(dict(t=t, first_seen=t, p_yes=round(p_yes, 4),
                                                       before=confirmed or new, after=new, message=msg)) + "\n")
                        f_alerts.flush()
                        confirmed, pending = new, None
                    elif confirmed is None:
                        confirmed = new
                    elif key(new) == key(confirmed):
                        pending = None
                    elif pending is not None and key(new) == key(pending):
                        t3 = time.time()
                        msg = generate(S, cache, next_pos, ALERT_Q, 40, False)
                        timers["alert"].append(time.time() - t3)
                        f_alerts.write(json.dumps(dict(t=t, first_seen=pending_t, p_yes=round(p_yes, 4),
                                                       before=confirmed, after=new, message=msg)) + "\n"); f_alerts.flush()
                        confirmed, pending = new, None
                    else:
                        pending, pending_t = new, t
                    state, last_full_t = new, t
                f_steps.write(json.dumps(rec) + "\n")
            timeline.append((t, dict(state) if state else None))

            # ---- 4b. questions about the past ---------------------------------------------
            if archive_on and t >= next_q:
                next_q += args.qa_every
                in_win = {w["idx"] for w in win}
                older = [i for i in range(len(arch_t)) if i not in in_win]
                for qname, qcore in QA.items():
                    # query vectors of the question (computed on the live cache, then rolled back)
                    Lc = kv_len(cache); probe.mode = "q"
                    S.encode_text(cache, "\n" + qcore, next_pos)
                    probe.mode = None; kv_keep(cache, [(0, Lc)])
                    qrep = probe.query_rep()
                    prompt = "\n" + qcore + QA_TAIL + "<|im_end|>\n<|im_start|>assistant\n"
                    for meth in args.qa_methods.split(","):
                        t4 = time.time()
                        if meth == "window" or not older:
                            sel = []
                            raw = generate(S, cache, next_pos, prompt, 40, True)
                        else:
                            if meth == "rekv":
                                reps = torch.stack([arch_rep[i] for i in older]).float()        # (N, layers, H, D)
                                sim = torch.nn.functional.cosine_similarity(reps, qrep.float()[None], dim=-1)
                                score = sim.mean((1, 2))
                                top = torch.topk(score, min(args.retrieve, len(older))).indices.tolist()
                                sel = sorted(older[i] for i in top)
                            else:
                                k = min(args.retrieve, len(older))
                                sel = sorted({older[int(round(x))] for x in np.linspace(0, len(older) - 1, k)})
                            ids = sel + sorted(in_win)
                            pre = [(k[..., :n_prefix, :], v[..., :n_prefix, :]) for k, v in kv_get(cache)]
                            tmp, _, _ = S.new_stream(args.window)
                            kv_set(tmp, [(torch.cat([pre[li][0]] + [arch_kv[i][li][0].to(S.dev) for i in ids], -2),
                                          torch.cat([pre[li][1]] + [arch_kv[i][li][1].to(S.dev) for i in ids], -2))
                                         for li in range(len(pre))])
                            raw = generate(S, tmp, next_pos, prompt, 40, True)
                            del tmp
                        timers[f"qa_{meth}"].append(time.time() - t4)
                        f_qa.write(json.dumps(dict(t=t, question=qname, method=meth, raw=raw, **parse_qa(raw),
                                                   retrieved=[arch_t[i] for i in sel])) + "\n"); f_qa.flush()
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
    if args.dump_features and feats:
        np.save(out / "features.npy", torch.stack(feats).numpy())
        json.dump(feat_meta, open(out / "features.json", "w"))
    arch_gb = sum(k.numel() * k.element_size() * 2 for fr in arch_kv for k, _ in fr) / 1e9
    stats = dict(stream=args.stream, segments=segments, stream_seconds=stream_s, run_seconds=run_s,
                 realtime_factor=stream_s / max(run_s, 1e-9), frames=n_frames,
                 steps=n_steps, full_answers=len(timers["state"]), alerts=len(timers["alert"]),
                 mean_s={k: (float(np.mean(v)) if v else None) for k, v in timers.items()},
                 gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9, gpu_cache_tokens=kv_len(cache),
                 cpu_archive_gb=arch_gb, concurrent=args.barrier_n, perception=args.perception,
                 trigger="+".join(s for s, on in (("head", head), ("detector", args.trigger_detector),
                                                  ("diff", args.trigger_diff)) if on) or "yesno",
                 alert_rule=args.alert_rule + ("+verify" if args.verify else ""), verify_calls=len(timers["verify"]),
                 alert_fields=list(alert_fields), flipback=args.flipback, flipback_skipped=n_flip)
    json.dump(stats, open(out / "stats.json", "w"), indent=1)
    print("[done]", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()

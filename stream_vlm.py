#!/usr/bin/env python3
"""Causal streaming VideoLLM monitor for thermal ward clips.

Every `stride` seconds the model sees only the most recent `k` frames (sampled at
`sample_fps`) and reports the patient's current state as JSON. Clips are processed
in lock-step so one GPU batch holds one window from every active clip.

Optional streaming tricks (all inference-time, no training):
  --memory ledger   feed back a run-length summary of the model's own past outputs
                    (constant-size text memory)
  --gate TAU        skip the model when the newest frame barely differs from the
                    frame at the last call (reuse the previous answer)
  --crop bed        crop around the blue bed outline (with margin) before encoding
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

STATES = ("lying", "sitting", "off_bed")
POSTURES = ("supine", "side", "unknown")
EVENTS = ("none", "turning", "getting_out_of_bed", "getting_into_bed", "sitting_up", "lying_down")

PROMPT_HEAD = """You are monitoring a patient in a hospital rehabilitation ward through a ceiling-mounted THERMAL (infrared) camera looking straight down through a fisheye lens. Warm bodies appear bright white/grey; the room is dark. The patient's bed is outlined by a BLUE quadrilateral and its RED edge is the foot of the bed. A clock is burned into the bottom-left corner.

You receive the most recent {k} frames of the live stream in chronological order, one every {dt:g} s. The LAST frame is the current moment; use the earlier frames only for motion context."""

PROMPT_HINTS = """
Thermal-camera hints:
- When someone leaves the bed, the mattress keeps a faint, blurry, body-shaped warm imprint for minutes. This residual heat is NOT a person: a real person is bright and sharp, with a clear head and limbs, and moves between frames.
- The patient is the person whose body is inside the blue bed outline. People standing beside the bed (nurses, visitors) are outside the outline or only reach in with their arms.
- Seen from above, a person sitting up on the bed looks short and compact (head and knees close together); a person lying down looks long and stretched along the bed."""

PROMPT_MEMORY = """
Your own earlier assessments of this stream (oldest first, times are seconds since the stream started):
{ledger}"""

PROMPT_TAIL = """
Assess the CURRENT moment and answer with one JSON object only, no other text:
{{"patient_state": "lying" | "sitting" | "off_bed",
 "posture": "supine" | "side" | "unknown",
 "other_person": true | false,
 "exercising": true | false,
 "event": "none" | "turning" | "getting_out_of_bed" | "getting_into_bed" | "sitting_up" | "lying_down"}}

Definitions:
- patient_state: lying = the patient's body is horizontal on the bed; sitting = upper body upright on the bed or sitting on the bed edge; off_bed = the patient is not on the bed (standing, walking, in a chair, or the bed is empty).
- posture (only when lying, otherwise "unknown"): supine = lying flat on the back; side = lying on the left or right side.
- other_person: true if another person (nurse, therapist, visitor) is standing next to the bed or touching the patient.
- exercising: true if the patient is repeatedly raising/moving the arms or legs as a rehabilitation exercise.
- event: a change that is happening across these frames, otherwise "none"."""


# ----------------------------------------------------------------------------- video

def find_bed_box(frame_bgr: np.ndarray):
    """Bounding box of the blue/red bed outline drawn by the camera system."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (95, 80, 80), (130, 255, 255))
    red = cv2.inRange(hsv, (0, 80, 80), (10, 255, 255)) | cv2.inRange(hsv, (170, 80, 80), (180, 255, 255))
    ys, xs = np.nonzero(blue | red)
    if len(xs) < 30:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def load_clip(path: Path, sample_fps: float, scale: float, crop: str, margin: float):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 3.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n / fps
    frames = []
    for i in range(int(dur * sample_fps) + 1):
        t = i / sample_fps
        idx = min(n - 1, int(round(t * fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, f = cap.read()
        if not ok:
            break
        frames.append((t, f))
    cap.release()
    box = None
    if crop == "bed" and frames:
        box = find_bed_box(frames[0][1])
    out = []
    for t, f in frames:
        g = cv2.cvtColor(cv2.resize(f, (96, 72)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if box is not None:
            x0, y0, x1, y1 = box
            w, h = x1 - x0, y1 - y0
            H, W = f.shape[:2]
            x0 = max(0, int(x0 - margin * w)); x1 = min(W, int(x1 + margin * w))
            y0 = max(0, int(y0 - margin * h)); y1 = min(H, int(y1 + margin * h))
            f = f[y0:y1, x0:x1]
        if scale != 1.0:
            f = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        out.append((t, Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), g))
    return out, dur, box


# ----------------------------------------------------------------------------- parsing

def parse_answer(raw: str):
    m = re.search(r"\{.*\}", raw, re.S)
    d = {}
    if m:
        txt = m.group(0)
        try:
            d = json.loads(txt)
        except Exception:
            try:
                d = json.loads(txt.replace("'", '"').replace("True", "true").replace("False", "false"))
            except Exception:
                d = {}
    def pick(key, allowed, default):
        v = str(d.get(key, default)).strip().lower().replace("-", "_").replace(" ", "_")
        if v == "offbed" or v == "off_the_bed" or v == "out_of_bed":
            v = "off_bed"
        return v if v in allowed else default
    def boolean(key):
        v = d.get(key, False)
        if isinstance(v, str):
            return v.strip().lower() in ("true", "yes", "1")
        return bool(v)
    out = {
        "patient_state": pick("patient_state", STATES, "lying"),
        "posture": pick("posture", POSTURES, "unknown"),
        "other_person": boolean("other_person"),
        "exercising": boolean("exercising"),
        "event": pick("event", EVENTS, "none"),
        "parse_ok": bool(d),
    }
    if out["patient_state"] != "lying":
        out["posture"] = "unknown"
    return out


def ledger_text(history, max_segments: int):
    """Run-length summary of past answers: constant-size streaming memory."""
    if not history:
        return "(nothing yet)"
    segs = []
    for t, a in history:
        key = (a["patient_state"], a["posture"], a["other_person"], a["exercising"])
        if segs and segs[-1][2] == key:
            segs[-1][1] = t
        else:
            segs.append([t, t, key])
    lines = []
    for s, e, (st, po, ot, ex) in segs[-max_segments:]:
        desc = st + (f", {po}" if st == "lying" and po != "unknown" else "")
        desc += ", other person present" if ot else ", alone"
        if ex:
            desc += ", exercising"
        lines.append(f"- {s:.0f}s to {e:.0f}s: {desc}")
    if len(segs) > max_segments:
        lines.insert(0, f"- ({len(segs) - max_segments} older segments omitted)")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- model

class Backend:
    def __init__(self, model_path: str, max_pixels: int):
        import torch
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForImageTextToText as AutoM
        except ImportError:  # pragma: no cover
            from transformers import AutoModelForVision2Seq as AutoM
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        ip = getattr(self.processor, "image_processor", None)
        if ip is not None and hasattr(ip, "max_pixels"):
            ip.max_pixels = max_pixels
        # no device_map: the transformers-5 env has no `accelerate`; load then move to the GPU
        kw = dict(local_files_only=True, attn_implementation="sdpa")
        try:
            self.model = AutoM.from_pretrained(model_path, dtype=torch.bfloat16, **kw)
        except TypeError:
            self.model = AutoM.from_pretrained(model_path, torch_dtype=torch.bfloat16, **kw)
        self.model = self.model.to("cuda").eval()
        print(f"[model] class={type(self.model).__name__} dtype={self.model.dtype}", flush=True)

    def generate(self, batch_msgs, max_new_tokens: int):
        inputs = self.processor.apply_chat_template(
            batch_msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", padding=True).to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        trimmed = out[:, inputs["input_ids"].shape[1]:]
        n_in = int(inputs["input_ids"].shape[1])
        return self.processor.batch_decode(trimmed, skip_special_tokens=True), n_in


def build_messages(frames, k, dt, ledger, hints=False):
    content = [{"type": "text", "text": PROMPT_HEAD.format(k=len(frames), dt=dt) + (PROMPT_HINTS if hints else "")}]
    for t, img, _ in frames:
        content.append({"type": "text", "text": f"\n[t = {t:.0f} s]"})
        content.append({"type": "image", "image": img})
    tail = ""
    if ledger is not None:
        tail += PROMPT_MEMORY.format(ledger=ledger)
    tail += PROMPT_TAIL
    content.append({"type": "text", "text": tail})
    return [{"role": "user", "content": content}]


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample-fps", type=float, default=1.0)
    ap.add_argument("--k", type=int, default=4, help="frames per window")
    ap.add_argument("--stride", type=float, default=2.0, help="seconds between decisions")
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--crop", choices=["none", "bed"], default="none")
    ap.add_argument("--margin", type=float, default=0.6)
    ap.add_argument("--memory", choices=["none", "ledger"], default="none")
    ap.add_argument("--hints", action="store_true", help="add thermal-specific hints to the prompt")
    ap.add_argument("--ledger-segments", type=int, default=8)
    ap.add_argument("--gate", type=float, default=0.0, help="mean abs diff (0-255) below which the call is skipped")
    ap.add_argument("--max-pixels", type=int, default=1024 * 28 * 28)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--only", default="", help="comma-separated clip ids")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out_dir / "config.json", "w"), indent=1)
    manifest = json.load(open(args.manifest))
    if args.only:
        keep = set(args.only.split(","))
        manifest = [m for m in manifest if m["id"] in keep]

    t0 = time.time()
    clips = {}
    for m in manifest:
        frames, dur, box = load_clip(Path(args.clips) / (m["id"] + m["ext"]), args.sample_fps, args.scale, args.crop, args.margin)
        ends = list(np.arange(0.0, dur + 1e-6, args.stride))
        clips[m["id"]] = dict(frames=frames, dur=dur, ends=ends, step=0, history=[], last_call_gray=None,
                              last_ans=None, rows=[], box=box)
    print(f"[load] {len(clips)} clips in {time.time() - t0:.1f}s", flush=True)

    backend = Backend(args.model, args.max_pixels)
    print(f"[model] loaded {args.model} in {time.time() - t0:.1f}s", flush=True)
    dt = 1.0 / args.sample_fps
    n_calls = n_skipped = 0
    gpu_time = 0.0
    while True:
        pending = []
        for cid, c in clips.items():
            while c["step"] < len(c["ends"]):
                t_end = c["ends"][c["step"]]
                win = [f for f in c["frames"] if t_end - (args.k - 1) * dt - 1e-6 <= f[0] <= t_end + 1e-6]
                if not win:
                    c["step"] += 1
                    continue
                newest = win[-1][2]
                if (args.gate > 0 and c["last_ans"] is not None and c["last_call_gray"] is not None
                        and float(np.mean(np.abs(newest - c["last_call_gray"]))) < args.gate):
                    ans = dict(c["last_ans"]); ans["event"] = "none"
                    c["rows"].append(dict(t=t_end, called=False, latency=0.0, raw="", **ans))
                    c["history"].append((t_end, ans))
                    c["step"] += 1
                    n_skipped += 1
                    continue
                pending.append((cid, t_end, win))
                break
        if not pending:
            break
        for i in range(0, len(pending), args.batch):
            chunk = pending[i:i + args.batch]
            msgs = []
            for cid, t_end, win in chunk:
                led = ledger_text(clips[cid]["history"], args.ledger_segments) if args.memory == "ledger" else None
                msgs.append(build_messages(win, args.k, dt, led, args.hints))
            s = time.time()
            raws, n_in = backend.generate(msgs, args.max_new_tokens)
            el = time.time() - s
            gpu_time += el
            n_calls += len(chunk)
            for (cid, t_end, win), raw in zip(chunk, raws):
                c = clips[cid]
                ans = parse_answer(raw)
                c["rows"].append(dict(t=t_end, called=True, latency=el / len(chunk), raw=raw, **ans))
                c["history"].append((t_end, ans))
                c["last_ans"] = ans
                c["last_call_gray"] = win[-1][2]
                c["step"] += 1
        done = sum(c["step"] for c in clips.values()); total = sum(len(c["ends"]) for c in clips.values())
        print(f"[progress] {done}/{total} windows, calls={n_calls} skipped={n_skipped} gpu={gpu_time:.0f}s in_tokens~{n_in}", flush=True)

    for cid, c in clips.items():
        d = out_dir / cid
        d.mkdir(exist_ok=True)
        with open(d / "windows.jsonl", "w") as f:
            for r in c["rows"]:
                f.write(json.dumps(r) + "\n")
        # causal per-second timeline: latest decision at or before each second
        rows = sorted(c["rows"], key=lambda r: r["t"])
        with open(d / "timeline.csv", "w") as f:
            f.write("sec,patient_state,posture,other_person,exercising,event\n")
            j = -1
            for sec in range(int(c["dur"]) + 1):
                while j + 1 < len(rows) and rows[j + 1]["t"] <= sec + 1e-6:
                    j += 1
                r = rows[max(j, 0)]
                ev = r["event"] if j >= 0 and int(r["t"]) == sec else "none"
                f.write(f"{sec},{r['patient_state']},{r['posture']},{int(r['other_person'])},{int(r['exercising'])},{ev}\n")
    total_video = sum(c["dur"] for c in clips.values())
    stats = dict(n_clips=len(clips), video_seconds=total_video, calls=n_calls, skipped=n_skipped,
                 gpu_seconds=gpu_time, wall_seconds=time.time() - t0,
                 parse_fail=sum(1 for c in clips.values() for r in c["rows"] if r["called"] and not r["parse_ok"]))
    json.dump(stats, open(out_dir / "stats.json", "w"), indent=1)
    print("[done]", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()

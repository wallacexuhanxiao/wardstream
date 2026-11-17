#!/usr/bin/env python3
"""Label-free statistics used to pick anchor-trigger settings (no ground truth is read).

1. How often does the VLM's own decision change (kvj_event_w4_a8 run)?  all four fields vs
   patient_state only.
2. How often would a pixel-novelty trigger fire for a range of thresholds?  The trigger
   compares the newest 96x72 gray frame with the gray frame of the last anchor (the first
   frame before any anchor) at every decision step, and fires when the mean absolute
   difference exceeds the threshold.
3. How often does the original pipeline's state (lying / sitting / off_bed) change?
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import load_baseline  # noqa: E402


def grays(path, sample_fps=1.0):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 3.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in range(int(n / fps * sample_fps) + 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(n - 1, int(round(i / sample_fps * fps))))
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(cv2.resize(f, (96, 72)), cv2.COLOR_BGR2GRAY).astype(np.float32))
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--vlm-run", required=True)
    ap.add_argument("--pipe-run", required=True)
    ap.add_argument("--stride", type=int, default=2)
    args = ap.parse_args()
    man = json.load(open(args.manifest))
    thrs = [4, 6, 8, 10, 12, 16]
    minutes = 0.0
    n_all = n_state = n_pipe = 0
    n_diff = {t: 0 for t in thrs}
    for m in man:
        minutes += m["dur"] / 60
        rows = [json.loads(l) for l in open(Path(args.vlm_run) / m["id"] / "windows.jsonl")]
        prev = None
        for r in rows:
            k = (r["patient_state"], r["posture"], r["other_person"], r["exercising"])
            if prev is not None:
                n_all += k != prev
                n_state += k[0] != prev[0]
            prev = k
        p = load_baseline(args.pipe_run, m["id"], m["fps"], m["dur"])
        last = None
        for s in range(0, len(p["state"]), args.stride):
            v = p["state"][s]
            if v == "unknown":
                continue
            if last is not None and v != last:
                n_pipe += 1
            last = v
        g = grays(Path(args.clips) / (m["id"] + m["ext"]))
        for thr in thrs:
            ref = g[0]
            for i in range(0, len(g), args.stride):
                if float(np.mean(np.abs(g[i] - ref))) > thr:
                    n_diff[thr] += 1
                    ref = g[i]
    print(f"video minutes {minutes:.1f}")
    print(f"VLM decision changes (all fields): {n_all} ({n_all / minutes:.2f}/min)")
    print(f"VLM decision changes (state only): {n_state} ({n_state / minutes:.2f}/min)")
    print(f"pipeline state changes:            {n_pipe} ({n_pipe / minutes:.2f}/min)")
    for thr in thrs:
        print(f"pixel novelty > {thr:>2}:              {n_diff[thr]} ({n_diff[thr] / minutes:.2f}/min)")


if __name__ == "__main__":
    main()

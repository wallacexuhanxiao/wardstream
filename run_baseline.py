#!/usr/bin/env python3
"""Run the original internship pipeline (YOLOv8-Pose + tracker + RF + rules) on every clip.

OCR is disabled so all times are derived from frame indices (same clock as the VLM runs).
Outputs land in <out>/<clip_id>/ exactly as main_up_low_off.py writes them.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--clips", required=True)
ap.add_argument("--code", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

code = Path(args.code).resolve()
sys.path.insert(0, str(code))
os.chdir(code)  # model paths inside the pipeline are relative

import cv2
import onnxruntime as ort

# The pipeline creates its session without options; on a 100+ core node onnxruntime then
# spawns one thread per core and thrashes inside a 12-CPU job. Pin the thread count.
cv2.setNumThreads(4)
# headless OpenCV on the cluster has no GUI; the pipeline calls these at the end of each video
for _name in ("destroyAllWindows", "imshow", "namedWindow", "destroyWindow"):
    setattr(cv2, _name, lambda *a, **k: None)
cv2.waitKey = lambda *a, **k: -1
_OrigSession = ort.InferenceSession


def _session(path, sess_options=None, providers=None, **kw):
    so = sess_options or ort.SessionOptions()
    so.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "8"))
    so.inter_op_num_threads = 1
    return _OrigSession(path, sess_options=so, providers=providers or ["CPUExecutionProvider"], **kw)


ort.InferenceSession = _session

import oldexer
import exeuplowoff
for mod in (oldexer, exeuplowoff):
    mod.find_time = lambda gray: ""
    mod._ensure_tesseract = lambda: None
import main_up_low_off as M
M.U.find_time = lambda gray: ""
M.U._ensure_tesseract = lambda: None
M.ocr_ts_from_gray = lambda gray: ""

out = Path(args.out).resolve()
inp = out / "input"
inp.mkdir(parents=True, exist_ok=True)
stats = {}
for m in json.load(open(args.manifest)):
    src = Path(args.clips).resolve() / (m["id"] + m["ext"])
    link = inp / src.name
    if not link.exists():
        link.symlink_to(src)
    t0 = time.time()
    try:
        M.process_one_video(str(link))
        ok = True
    except Exception as e:  # keep going on failures
        print(f"[ERROR] {m['id']}: {e}", flush=True)
        ok = False
    stats[m["id"]] = dict(ok=ok, seconds=time.time() - t0, video_seconds=m["dur"])
    print(f"[baseline] {m['id']} ok={ok} {time.time() - t0:.1f}s for {m['dur']}s video", flush=True)
json.dump(stats, open(out / "stats.json", "w"), indent=1)
print("[done]")

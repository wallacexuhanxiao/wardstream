#!/usr/bin/env python3
"""Per-frame perception signals from the original internship pipeline, for wardstream.py.

Runs the same modules and the same per-frame logic as main_up_low_off.process_one_video
(bed polygon from the first frame, YOLOv8-Pose -> tracker -> patient on bed / bed edge ->
posture state machine (keypoint random forest + votes), attendance, three exercise analyzers),
but without drawing or writing videos, and records what it knows at every frame. Everything is
causal: the value at frame f only uses frames 0..f.

Output: <out>/<clip>.jsonl, first line a header {clip, fps, w, h, bed}, then one line per frame
  f        frame index (the VLM reads frame round(t * fps))
  state    posture state machine: supine | left | right | sitting-edge | off-bed | null (undecided)
  on_bed, on_edge
  n_tracks number of tracked people; patient: is a patient track assigned
  others   people tracked besides the patient (what the pipeline counts as attending staff)
  ex       repetition counters {up, low, off}: [in_progress, reps]
  roll     cumulative turn count
  pbox, pkp  patient box [x1,y1,x2,y2] and 17 COCO keypoints [x,y,conf]; obox: other boxes

  python pipeline_signals.py --manifest clips_manifest.json --clips clips --code baseline_code --out signals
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
ap.add_argument("--only", default="")
args = ap.parse_args()

code = Path(args.code).resolve()
out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
args.manifest = str(Path(args.manifest).resolve()); args.clips = str(Path(args.clips).resolve())
sys.path.insert(0, str(code))
os.chdir(code)  # model paths inside the pipeline are relative

import cv2
import numpy as np
import onnxruntime as ort

cv2.setNumThreads(4)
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
from model import YOLOPoseModel
from preprocessor import Preprocessor
from tracker import Tracker
from pose_ana_4pose import PostureAnalyzer
from nurseattend import AttendanceAnalyzer, AttendanceConfig
from exeuplowoff import ExerciseAnalyzer, UPPER_IDS_DEFAULT, LOWER_IDS_DEFAULT


def r1(x):
    return [round(float(v), 1) for v in x]


def extract(video, dst, tmp):
    cap = cv2.VideoCapture(str(video))
    ok, first = cap.read()
    if not ok:
        return 0
    H, W = first.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS) or 3.0
    # identical construction to main_up_low_off.process_one_video
    bed = Preprocessor.find_bed_polygon(first_bgr=first, prefer_colors=("blue", "red"), sat_min=60, val_min=60,
                                        dilate_iter=2, area_ratio=(0.02, 0.80), fallback_area_ratio_auto=(0.005, 0.25))
    model = YOLOPoseModel(model_path="best1.onnx")
    tracker = Tracker(bed)
    attendance = AttendanceAnalyzer(AttendanceConfig(ratio_thresh=0.00, iou_thresh=0.00, center_dist_thresh=80.0,
                                                     conf_thresh=0.05))
    posture = PostureAnalyzer(bed_polygon=bed)
    exu = ExerciseAnalyzer(fps=fps, first_frame_bgr=first, enable_ocr=True, csv_path=str(tmp / "ex.csv"),
                           label="Upper Body", kp_ids=UPPER_IDS_DEFAULT, use_full_body_box=False)
    exl = ExerciseAnalyzer(fps=fps, first_frame_bgr=first, enable_ocr=True, csv_path=str(tmp / "ex.csv"),
                           label="Lower Body", kp_ids=LOWER_IDS_DEFAULT, use_full_body_box=False)
    exo = ExerciseAnalyzer(fps=fps, first_frame_bgr=first, enable_ocr=True, csv_path=str(tmp / "ex.csv"),
                           label="Off Bed", use_full_body_box=True)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    prev_gray, f, roll = None, 0, 0
    with open(dst, "w") as fo:
        fo.write(json.dumps(dict(clip=video.stem, fps=fps, w=W, h=H,
                                 bed=[r1(p) for p in np.asarray(bed).reshape(-1, 2)])) + "\n")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            raw = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            motion = Preprocessor.compute_motion_mask(prev_gray, gray, thresh=40)
            masked, _, _, _ = Preprocessor.extract_focus_crop(frame)
            kps, boxes = model.detect(masked, conf_threshold=0.0)
            tracker.update_tracks(kps, boxes, gray, motion, f)
            pid = tracker.patient_id
            pinfo = tracker.track_map.get(pid) if pid is not None else None
            pkp = pinfo.get("kp") if pinfo is not None else None
            on_bed, on_edge = posture.is_patient_on_bed(track_map=tracker.track_map, patient_id=pid)
            if on_bed:
                state, _, roll, _, _ = posture.analyze_trinary(tracker.track_map, pid, on_edge)
            else:
                state = "off-bed"
            _, att = attendance.detect(tracker)
            em = {k: {"reps": 0, "in_progress": False} for k in ("up", "low", "off")}
            if pinfo is None:
                exu.step(raw, kp=None, motion_mask=motion); exl.step(raw, kp=None, motion_mask=motion)
                exo.step(raw, kp=None, motion_mask=motion)
            elif state in ("sitting-edge", "off-bed"):
                em["off"] = exo.step(raw, kp=pkp, motion_mask=motion)
                exu.step(raw, kp=None, motion_mask=motion); exl.step(raw, kp=None, motion_mask=motion)
            else:
                em["up"] = exu.step(raw, kp=pkp, motion_mask=motion)
                em["low"] = exl.step(raw, kp=pkp, motion_mask=motion)
                exo.step(raw, kp=None, motion_mask=motion)
            rec = dict(f=f, state=state, on_bed=bool(on_bed), on_edge=bool(on_edge), n_tracks=len(tracker.track_map),
                       patient=pinfo is not None, others=len(att or []), roll=int(roll),
                       ex={k: [bool(v["in_progress"]), int(v["reps"])] for k, v in em.items()},
                       pbox=r1(pinfo["bbox"][:4]) if pinfo is not None and pinfo.get("bbox") is not None else None,
                       pkp=[r1(p) for p in np.asarray(pkp).reshape(-1, 3)] if pkp is not None else None,
                       obox=[r1(tracker.track_map[t]["bbox"][:4]) for t in (att or [])
                             if tracker.track_map.get(t, {}).get("bbox") is not None])
            fo.write(json.dumps(rec) + "\n")
            prev_gray = gray.copy(); f += 1
    cap.release()
    return f


only = set(args.only.split(",")) if args.only else None
for m in json.load(open(args.manifest)):
    if only and m["id"] not in only:
        continue
    t0 = time.time()
    tmp = out / "_tmp" / m["id"]; tmp.mkdir(parents=True, exist_ok=True)
    n = extract(Path(args.clips).resolve() / (m["id"] + m["ext"]), out / f"{m['id']}.jsonl", tmp)
    print(f"[signals] {m['id']} {n} frames in {time.time() - t0:.1f}s", flush=True)
print("[done]")

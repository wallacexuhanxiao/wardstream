#!/usr/bin/env python3
"""Build the replay demo (demo/index.html) for wardstream.py runs.

For every stream second it saves the exact frame the VLM saw (same sampling as stream_vlm.load_clip)
and collects what the system did: the detector text line, the detector's boxes, the wake-up sources,
the VLM's answer, the checks before speaking, the alerts, and the silver labels for comparison.
Each alert is labelled the way eval_wardstream.py --alert-fields state scores it.

  python make_demo.py --runs runs --names wspf_s1,wspf_s2 --clips clips --manifest clips_manifest.json \
      --signals signals --gt gt --out demo
"""
import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
from eval_wardstream import TOL, near_cut, stitch  # noqa: E402
from evaluate import load_gt  # noqa: E402

STATE_TXT = {"supine": "patient lying on the back", "left": "patient lying on the side",
             "right": "patient lying on the side", "sitting-edge": "patient sitting on the bed edge",
             "off-bed": "patient not on the bed"}
DET_STATE = {"supine": "lying", "left": "lying", "right": "lying", "sitting-edge": "sitting", "off-bed": "off_bed"}


def perception_text(r):   # same as wardstream.perception_text
    if r is None:
        return ""
    st = STATE_TXT.get(r["state"], "patient posture undecided") if r["patient"] else "no patient detected"
    o = r["others"]
    ot = "nobody else" if o == 0 else f"{o} other person" + ("s" if o > 1 else "")
    mv = [n for k, n in (("up", "arm"), ("low", "leg"), ("off", "whole-body")) if r["ex"][k][0]]
    reps = max(v[1] for v in r["ex"].values())
    mt = f"repetitive {'/'.join(mv)} movement ({reps} reps)" if mv else "no repetitive limb movement"
    return f"(detector: {st}; {ot}; {mt})"


def frames_1fps(path):   # same sampling as stream_vlm.load_clip at 1 fps
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 3.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for i in range(int(n / fps) + 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(n - 1, int(round(i * fps))))
        ok, f = cap.read()
        if not ok:
            break
        yield i, f
    cap.release()


def rnd(v):
    return [round(float(x)) for x in v]


def jsonl(p):
    return [json.loads(l) for l in open(p)] if p.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--names", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--signals", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quality", type=int, default=82)
    args = ap.parse_args()
    man = {m["id"]: m for m in json.load(open(args.manifest))}
    gt, ev = load_gt(args.gt)
    out = Path(args.out)
    index = []
    for name in args.names.split(","):
        run = Path(args.runs) / name
        stats = json.load(open(run / "stats.json"))
        cfg = json.load(open(run / "config.json"))
        N = int(stats["stream_seconds"])
        g, events, cuts = stitch(stats, gt, ev)
        fdir = out / "frames" / name
        fdir.mkdir(parents=True, exist_ok=True)
        sec = [None] * N
        clips = []
        for seg in stats["segments"]:
            cid, off = seg["clip"], seg["offset"]
            sp = Path(args.signals) / f"{cid}.jsonl"
            rows = jsonl(sp)
            hdr, recs = (rows[0], rows[1:]) if rows else ({}, [])
            clips.append(dict(id=cid, offset=off, n=seg["frames"], category=man[cid]["category"],
                              w=hdr.get("w"), h=hdr.get("h"), bed=[rnd(p) for p in hdr.get("bed", [])]))
            for i, f in frames_1fps(Path(args.clips) / (cid + man[cid]["ext"])):
                t = off + i
                if t >= N or i >= seg["frames"]:
                    break
                cv2.imwrite(str(fdir / f"{t:05d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
                r = recs[min(len(recs) - 1, int(round(i * hdr["fps"])))] if recs else None
                d = dict(c=len(clips) - 1, i=i)
                if r is not None:
                    d.update(txt=perception_text(r), ds=DET_STATE.get(r["state"]) if r["patient"] else None,
                             no=r["others"], pb=rnd(r["pbox"]) if r.get("pbox") else None,
                             ob=[rnd(b) for b in r.get("obox") or []],
                             kp=[[round(x), round(y)] if c >= 0.3 else None for x, y, c in r["pkp"]]
                             if r.get("pkp") else None)
                sec[t] = d
        missing = sum(s is None for s in sec)
        steps = jsonl(run / "steps.jsonl")
        ver = jsonl(run / "verify.jsonl")
        alerts = jsonl(run / "alerts.jsonl")
        # the held state the monitor reports every second
        held = [None] * N
        for row in list(open(run / "timeline.csv"))[1:]:
            s, st, po, ot, ex = row.strip().split(",")
            if int(s) < N:
                held[int(s)] = [st, int(ot), int(ex)]
        # ground-truth state changes and bed exits, as eval_wardstream --alert-fields state counts them
        st_changes = []
        prev = prev_t = None
        for t, v in enumerate(g["state"]):
            if v is None:
                continue
            if prev is not None and v != prev and not near_cut(t, cuts) and t - prev_t <= 2:
                st_changes.append(dict(t=t, a=prev, b=v))
            prev, prev_t = v, t
        exits = [t for t, e in events if e == "getting_out_of_bed" and not near_cut(t, cuts)]
        fields = cfg["alert_fields"].split(",")
        for a in alerts:
            v = a["after"]["patient_state"]
            truth = [x for x in g["state"][max(0, int(a["t"]) - 2):int(a["t"]) + 3] if x is not None]
            if near_cut(a["t"], cuts):
                lab = "cut"
            elif any(abs(a["t"] - c["t"]) <= TOL for c in st_changes):
                lab = "hit"
            elif not truth:
                lab = "nolabel"
            elif v in truth:
                lab = "late"
            else:
                lab = "wrong"
            a["label"] = lab
        data = dict(name=name, N=N, clips=clips, cuts=cuts, fields=fields,
                    config=dict(trigger=stats.get("trigger"), alert_rule=stats.get("alert_rule"),
                                flipback=cfg.get("flipback"), window=cfg.get("window"), step=cfg.get("step")),
                    stats=dict(realtime=round(stats["realtime_factor"], 2), steps=stats["steps"],
                               called=sum(s.get("called", False) for s in steps), alerts=len(alerts),
                               gpu=round(stats["gpu_peak_gb"], 1), mean_s=stats["mean_s"],
                               verify_calls=stats.get("verify_calls"), flip=stats.get("flipback_skipped")),
                    sec=sec, gt=dict(state=g["state"], other=g["other"], exercise=g["exercise"]),
                    gt_changes=st_changes, exits=exits, held=held,
                    steps=[{k: s[k] for k in ("t", "p_yes", "src", "called", "det", "patient_state", "other_person",
                                              "exercising") if k in s} for s in steps],
                    verify=ver, alerts=alerts)
        (out / f"data_{name}.js").write_text(
            f"window.WS_DATA = window.WS_DATA || {{}};\nwindow.WS_DATA[{json.dumps(name)}] = "
            + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n")
        labs = {}
        for a in alerts:
            labs[a["label"]] = labs.get(a["label"], 0) + 1
        hit_ch = sum(any(abs(a["t"] - c["t"]) <= TOL for a in alerts if a["label"] != "cut") for c in st_changes)
        hit_ex = sum(any(abs(a["t"] - t) <= TOL for a in alerts if a["label"] != "cut") for t in exits)
        print(f"{name}: {N} s, {len(clips)} clips, missing frames {missing}, steps {len(steps)}, "
              f"alerts {len(alerts)} {labs}, state changes hit {hit_ch}/{len(st_changes)}, exits {hit_ex}/{len(exits)}")
        index.append(name)
    (out / "data_index.js").write_text(f"window.WS_RUNS = {json.dumps(index)};\n")


if __name__ == "__main__":
    main()

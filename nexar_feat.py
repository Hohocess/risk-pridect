# -*- coding: utf-8 -*-
"""nexar_feat.py - Nexar FULL feature extractor.
Samples frames per video (raw jpgs), runs YOLOv8n + lightweight IoU tracking,
writes a 14-dim feature vector per object-frame sample:
  [r_cur, c_cur, r_past, c_past, r_fut, c_fut, ln_area, v_ln, a_ln, xc, yb, v_x, v_y, cls]
plus manifest.json. Consumed by train_risk_net.py (backprop parameter learning).
"""
import os, sys, json, glob, math, time, csv, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "py_deps"))
sys.path.insert(0, r"F:\Python_UserBase\site-packages")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import warnings
import numpy as np
from ultralytics import YOLO

DATA = r"F:\nexar-full"
SPLITS = {"train": os.path.join(DATA, "train_raw_frames"),
          "test": os.path.join(DATA, "test_raw_frames")}
OUT = os.path.join(HERE, "nexar_feat")
MANIFEST = os.path.join(OUT, "manifest.json")
SAMPLE_STRIDE = 10
GRID_ROWS, GRID_COLS = 6, 8
PAST_DT = 0.5
FUT_DT = 1.0
CONF = 0.3
ALLOW = {0, 1, 2, 3, 5, 7}
COCO_NAMES = ("person","bicycle","car","motorcycle","bus","truck","traffic light",
 "stop sign","bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe")

def cls_of(coco_id):
    name = COCO_NAMES[coco_id] if coco_id < len(COCO_NAMES) else "unknown"
    if name == "person": return 0
    if name in ("bicycle","motorcycle"): return 1
    if name in ("car","bus","truck"): return 2
    return 3

def cell_of(xc, yb):
    r = min(GRID_ROWS-1, max(0, int(yb*GRID_ROWS)))
    c = min(GRID_COLS-1, max(0, int(xc*GRID_COLS)))
    return r, c

def linfit(ts, ys):
    n = len(ts)
    if n < 2: return 0.0
    tm = sum(ts)/n; ym = sum(ys)/n
    d = sum((t-tm)**2 for t in ts)
    if d < 1e-12: return 0.0
    return sum((t-tm)*(y-ym) for t, y in zip(ts, ys))/d

def poly2a(ts, ys):
    n = len(ts)
    if n < 4: return 0.0
    x = np.asarray(ts, dtype=np.float64) - ts[-1]
    y = np.asarray(ys, dtype=np.float64)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", np.RankWarning)
            c = np.polyfit(x, y, 2)
        return float(2.0*c[0])
    except Exception:
        return 0.0

def load_annotations():
    ann = {}
    with open(os.path.join(DATA, "annotations.csv"), "r", newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        for row in rd:
            vid = row["id"].strip()
            try:
                ann[vid] = dict(
                    is_test=int(row.get("is_test") or 0),
                    total_frames=int(row.get("total_frames") or 0),
                    fps=float(row.get("fps") or 30.0),
                    abnormal_start_frame=int(row.get("abnormal_start_frame") or -1),
                    accident_frame=int(row.get("accident_frame") or -1),
                    target=int(row.get("target") or 0))
            except Exception:
                continue
    return ann

class MiniTracker:
    def __init__(self):
        self.tracks = {}
        self.next_id = 0
    def step(self, dets, t):
        for d in dets:
            best, best_s = None, 0.30
            for tid, tr in self.tracks.items():
                his = tr["his"]
                if not his: continue
                if t - his[-1][0] > 0.7: continue
                s = 0.65*max(0.0, 1.0 - math.hypot(d[0]-his[-1][1], d[1]-his[-1][2])/0.14) \
                    + 0.35*max(0.0, 1.0 - abs(d[3]-his[-1][3])/0.9)
                if s > best_s:
                    best, best_s = tid, s
            if best is not None:
                self.tracks[best]["his"].append((t, d[0], d[1], d[3]))
                self.tracks[best]["cls"] = d[4]
                self.tracks[best]["miss"] = 0
            else:
                self.tracks[self.next_id] = {"his": [(t, d[0], d[1], d[3])], "miss": 0, "cls": d[4]}
                self.next_id += 1
        dead = [tid for tid, tr in self.tracks.items() if t - tr["his"][-1][0] > 0.7]
        for tid in dead:
            del self.tracks[tid]

def features_for(tr, t_now):
    his = tr["his"]
    if len(his) < 4:
        return None
    ts = [p[0] for p in his]; xcs=[p[1] for p in his]; ybs=[p[2] for p in his]; lns=[p[3] for p in his]
    vx = linfit(ts[-3:], xcs[-3:])
    vy = linfit(ts[-3:], ybs[-3:])
    vln = linfit(ts[-3:], lns[-3:])
    aln = poly2a(ts[-6:], lns[-6:])
    ax = poly2a(ts[-6:], xcs[-6:])
    ay = poly2a(ts[-6:], ybs[-6:])
    xc, yb, ln = xcs[-1], ybs[-1], lns[-1]
    tp = t_now - PAST_DT
    bi = min(range(len(ts)), key=lambda i: abs(ts[i]-tp))
    px, py = xcs[bi], ybs[bi]
    fx = min(1.0, max(0.0, xc + vx*FUT_DT + 0.5*ax*FUT_DT*FUT_DT))
    fy = min(1.0, max(0.0, yb + vy*FUT_DT + 0.5*ay*FUT_DT*FUT_DT))
    r0, c0 = cell_of(xc, yb)
    r1, c1 = cell_of(px, py)
    r2, c2 = cell_of(fx, fy)
    return np.asarray([r0, c0, r1, c1, r2, c2, ln, vln, aln, xc, yb, vx, vy, float(tr["cls"])], dtype=np.float32)

def extract_video(vid, split, model):
    fdir = os.path.join(SPLITS[split], vid)
    frames = sorted(glob.glob(os.path.join(fdir, "*.jpg")))
    if not frames:
        return None, "no-frames"
    idx = list(range(0, len(frames), SAMPLE_STRIDE))
    trk = MiniTracker()
    samples = []
    fps = 30.0
    for i in range(0, len(idx), 12):
        batch = [frames[j] for j in idx[i:i+12]]
        res = model.predict(batch, imgsz=640, conf=CONF, iou=0.45,
                            classes=sorted(ALLOW), verbose=False)
        for bi, r in enumerate(res):
            idxf = idx[i+bi]
            t = idxf/fps
            dets = []
            boxes = r.boxes
            if boxes is not None and len(boxes) > 0:
                xyxyn = boxes.xyxyn.cpu().numpy()
                clsn = boxes.cls.cpu().numpy().astype(int)
                for bb, cc in zip(xyxyn, clsn):
                    if cc not in ALLOW: continue
                    x1, y1, x2, y2 = bb
                    if x2 <= x1 or y2 <= y1: continue
                    xc = float((x1+x2)/2); yb = float(y2)
                    ln = math.log(max(1e-6, (x2-x1)*(y2-y1)))
                    dets.append((xc, yb, float(y1), ln, cls_of(int(cc))))
            trk.step(dets, t)
            for tr in trk.tracks.values():
                if not tr["his"] or tr["his"][-1][0] != t: continue
                if len(tr["his"]) < 4: continue
                feat = features_for(tr, t)
                if feat is not None:
                    samples.append(feat)
    arr = np.asarray(samples, dtype=np.float32) if samples else np.empty((0, 14), dtype=np.float32)
    return arr, None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train","test","both"])
    ap.add_argument("--ids", default="")
    ap.add_argument("--max", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    ann = load_annotations()
    model = YOLO(os.path.join(HERE, "yolov8n.pt"))
    meta = {}
    if os.path.exists(MANIFEST):
        try:
            meta = json.load(open(MANIFEST, encoding="utf-8"))
        except Exception:
            meta = {}
    splits = ["train","test"] if args.split == "both" else [args.split]
    todo = []
    for sp in splits:
        d = os.path.join(OUT, sp)
        os.makedirs(d, exist_ok=True)
        vids = sorted(os.listdir(SPLITS[sp]))
        if args.ids:
            allowed = set(args.ids.split(","))
            vids = [v for v in vids if v in allowed]
        if args.max:
            vids = vids[:args.max]
        todo.extend((sp, v) for v in vids)
    t0 = time.time()
    done = 0
    for sp, vid in todo:
        key = sp + "/" + vid
        if meta.get(key, {}).get("ok"):
            done += 1
            continue
        arr, err = extract_video(vid, sp, model)
        a = ann.get(vid)
        if err:
            meta[key] = {"split": sp, "ok": False, "err": err}
        else:
            np.savez_compressed(os.path.join(OUT, sp, vid+".npz"), arr=arr)
            meta[key] = {"split": sp, "ok": True, "n": int(arr.shape[0]),
                         "target": a["target"] if a else -1,
                         "abnormal_start_frame": a["abnormal_start_frame"] if a else -1,
                         "accident_frame": a["accident_frame"] if a else -1}
        json.dump(meta, open(MANIFEST, "w", encoding="utf-8"), ensure_ascii=False)
        done += 1
        if done % 10 == 0:
            el = time.time()-t0
            print(f"[{done}/{len(todo)}] {el:.0f}s elapsed, last={vid} n={(meta.get(key) or {}).get('n', 0)}", flush=True)
    print(f"EXTRACT_DONE {len(todo)} videos, {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()

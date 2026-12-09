"""分析流水线: 检测 -> 跟踪 -> 风险评估 -> 叠加绘制 -> 视频导出/报告。"""
import csv
import json
import os
import time as _time

import cv2
import numpy as np

from config import COLORS, LEVEL_ORDER, LEARNED_RISK
from risk_learned import LearnedRiskParams, LearnedRiskScorer
from detector import make_detector
from tracker import Tracker
from risk import RiskAssessor
import overlay


def _beep(level):
    try:
        import winsound
    except ImportError:
        return
    try:
        if level == "DANGER":
            winsound.Beep(880, 180)
        elif level == "CAUTION":
            winsound.Beep(660, 120)
    except Exception:
        pass


class FrameResult:
    __slots__ = ("idx", "t", "scene", "annotated", "backend")

    def __init__(self, idx, t, scene, annotated, backend):
        self.idx = idx
        self.t = t
        self.scene = scene
        self.annotated = annotated
        self.backend = backend


class AnalysisEngine:
    """单帧处理与整视频处理。GUI 与 CLI 共用。"""

    def __init__(self, detector=None, backend=None, logger=print, beep=False):
        self.logger = logger
        self.beep = beep and os.name == "nt"
        self.detector = detector or make_detector(backend=backend, logger=logger)
        self.tracker = Tracker()
        self.assessor = RiskAssessor()
        self._prev_scene_level = "LOW"
        self.event_cooldown = 0.0          # 同类事件去重(秒)
        self.learned_scorer = None
        if LEARNED_RISK.get("enabled"):
            _lp = LearnedRiskParams.load(LEARNED_RISK.get("params_path", ""))
            if _lp is not None:
                self.learned_scorer = LearnedRiskScorer(_lp)
                self.logger(f"[learned] 学习型风险模型已加载: W_reg {_lp.rows}x{_lp.cols}")
            else:
                self.logger("[learned] risk_params.json 缺失, 使用启发式模型")
        self.learned = self.learned_scorer is not None

    def reset(self):
        self.tracker.reset()
        self.assessor = RiskAssessor()
        self._prev_scene_level = "LOW"
        self.event_cooldown = 0.0

    # ------------------------------------------------------------------ 单帧
    def process_frame(self, frame, t_s, fps):
        dets = self.detector.detect(frame)
        tracks = self.tracker.update(dets, t_s)
        H, W = frame.shape[:2]
        if self.learned_scorer is not None:
            for tr in tracks:
                self.learned_scorer.assess_track(tr, W, H)
        scene = self.assessor.assess(tracks, W, H)
        meta = {"fps": fps, "frame": -1, "t": t_s, "n": len(scene.objects),
                "risk": scene.risk, "level": scene.level, "backend": self.detector.name,
                "learned": self.learned}
        annotated = overlay.compose(frame.copy(), scene, meta)
        return FrameResult(-1, t_s, scene, annotated, self.detector.name)

    # ------------------------------------------------------------- 整视频处理
    def process_video(self, src, dst=None, max_frames=None, save=True,
                      progress=None, beep=False, events_csv=None):
        self.reset()
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频: {src}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total = min(total, max_frames)
        writer = None
        if save and dst:
            os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
            codecs = [("mp4v", ".mp4"), ("MJPG", ".avi")]
            for codec, ext in codecs:
                try:
                    fourcc = cv2.VideoWriter_fourcc(*codec)
                    w = cv2.VideoWriter(dst, fourcc, fps, (W, H))
                    if w.isOpened():
                        writer = w
                        break
                    w.release()
                except Exception:
                    continue
            if writer is None:
                raise RuntimeError("无法创建视频写入器")
        events = []
        timeline = []
        level_counts = {lv: 0 for lv in LEVEL_ORDER}
        top_danger = None
        t0 = _time.time()
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames and idx >= max_frames):
                break
            t_s = idx / fps
            res = self.process_frame(frame, t_s, fps)
            level_counts[res.scene.level] += 1
            if save and writer is not None:
                writer.write(res.annotated)
            # 事件记录(升级到 CAUTION/DANGER)
            now = _time.time()
            if (res.scene.level in ("CAUTION", "DANGER")
                    and LEVEL_ORDER.index(res.scene.level) > LEVEL_ORDER.index(self._prev_scene_level)
                    and (now - self.event_cooldown) > 2.0):
                self.event_cooldown = now
                o = res.scene.top
                events.append({
                    "frame": idx, "t": round(t_s, 2), "level": res.scene.level,
                    "label": o.label if o else "?",
                    "ttc": round(o.ttc, 2) if (o and o.ttc != float("inf")) else None,
                    "risk": round(res.scene.risk, 3),
                    "box": [round(v, 1) for v in (o.box if o else [0, 0, 0, 0])],
                    "zone": o.zone if o else "",
                    "motion": (o.track.motion if (o and getattr(o.track, "motion", None)) else None),
                })
                if self.beep and beep:
                    _beep(res.scene.level)
            self._prev_scene_level = res.scene.level if res.scene.level != "LOW" else self._prev_scene_level
            if res.scene.top is not None and (
                    top_danger is None or res.scene.top.risk > top_danger["risk"]):
                top_danger = {
                    "label": res.scene.top.label, "risk": round(res.scene.top.risk, 3),
                    "ttc": round(res.scene.top.ttc, 2) if res.scene.top.ttc != float("inf") else None,
                    "t": round(t_s, 2), "frame": idx, "level": res.scene.top.level,
                    "motion": (res.scene.top.track.motion if getattr(res.scene.top.track, "motion", None) else None),
                }
            if idx % max(1, int(fps)) == 0:
                timeline.append({"f": idx, "t": round(t_s, 2),
                                 "risk": round(res.scene.risk, 3),
                                 "level": res.scene.level,
                                 "n": len(res.scene.objects)})
                if progress:
                    progress(idx, total, res)
            idx += 1
            if idx % 30 == 0 and progress is None:
                pass
        if progress:
            progress(total, total, None)
        cap.release()
        if writer is not None:
            writer.release()
        if save and dst and events_csv:
            with open(events_csv, "w", newline="", encoding="utf-8-sig") as f:
                wr = csv.DictWriter(f, fieldnames=["frame", "t", "level", "label", "ttc", "risk", "zone", "box", "motion"])
                wr.writeheader()
                for e in events:
                    row = dict(e)
                    row["motion"] = json.dumps(e.get("motion"), ensure_ascii=False) if e.get("motion") else ""
                    wr.writerow(row)
        report = {
            "meta": {"src": src, "dst": dst, "backend": self.detector.name,
                     "fps": fps, "width": W, "height": H,
                     "frames": idx, "duration": round(idx / fps, 2),
                     "learned": bool(self.learned)},
            "levels": level_counts,
            "events": events,
            "top_danger": top_danger,
            "timeline": timeline,
            "elapsed_s": round(_time.time() - t0, 2),
        }
        if save and dst:
            js = os.path.splitext(dst)[0] + "_report.json"
            with open(js, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=1)
            report["report_json"] = js
        return report

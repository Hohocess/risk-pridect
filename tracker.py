"""基于 IoU 的多目标跟踪：为风险引擎提供目标尺寸/位置的连续变化历史。"""
import math
from collections import deque

import numpy as np

from detector import _iou
from config import TRACKING


class Track:
    __slots__ = ("id", "cls", "box", "conf", "history", "missed", "alive",
                 "last_t", "risk", "ttc", "slope", "risk_source", "level", "motion",
                 "mstate", "slope_s", "slope_t")

    def __init__(self, tid, det, t):
        self.id = tid
        self.cls = det.cls
        self.box = det.box
        self.conf = det.conf
        cw = det.box[2] - det.box[0]
        ch = det.box[3] - det.box[1]
        self.history = deque()          # (t, ln_scale, xc, yb)
        self.history.append((t, math.log(math.sqrt(max(cw, 1) * max(ch, 1))), self._xc(), self._yb()))
        self.missed = 0
        self.alive = True
        self.last_t = t
        self.risk = 0.0
        self.ttc = float("inf")
        self.slope = 0.0
        self.risk_source = "NONE"
        self.level = "LOW"
        self.motion = None
        # 运动估计的跨帧平滑状态(由 risk_learned 维护): 速度/加速度保留并平滑
        self.mstate = {}
        # ln(尺寸)变化率的时域平滑值: 启发式与学习型共用的稳定接近速度
        self.slope_s = 0.0
        self.slope_t = -1.0

    def _xc(self):
        return (self.box[0] + self.box[2]) / 2.0

    def _yb(self):
        return self.box[3]

    def update(self, det, t):
        s = TRACKING["box_smooth"]
        nb = tuple(s * det.box[i] + (1 - s) * self.box[i] for i in range(4))
        self.box = nb
        self.conf = det.conf
        self.missed = 0
        self.last_t = t
        cw = nb[2] - nb[0]
        ch = nb[3] - nb[1]
        self.history.append((t, math.log(math.sqrt(max(cw, 1) * max(ch, 1))), self._xc(), self._yb()))
        self._prune(t)

    def miss(self, t):
        self.missed += 1
        self.last_t = t

    def _prune(self, t):
        window = TRACKING["window_s"]
        while len(self.history) > 1 and (t - self.history[0][0]) > window * 3:
            self.history.popleft()

    @property
    def stale(self):
        return self.missed > 0

    def compute_growth(self):
        """计算 ln(尺寸) 随时间的变化率(每秒)。正=接近, 负=远离。"""
        self.slope = 0.0
        hist = list(self.history)
        if len(hist) < TRACKING["min_history"]:
            return self.slope
        ts = np.array([h[0] for h in hist], dtype=float)
        ys = np.array([h[1] for h in hist], dtype=float)
        dt = ts[-1] - ts[0]
        if dt < 0.02:
            return self.slope
        n = len(ts)
        if n < 2:
            return self.slope
        A = np.vstack([np.ones(n), ts - ts[-1]]).T
        coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
        raw = float(coef[1])              # d(ln s)/dt, 单位 1/s
        # 时域平滑: 逐帧回归噪声大, 用时间常数 EMA 稳定输出;
        # 若中间断测超过 0.5s, 直接采用新的原始值, 避免拖尾。
        gap = ts[-1] - self.slope_t
        if self.slope_t < 0 or gap > 0.5 or gap < 0:
            self.slope_s = raw
        elif gap > 1e-6:
            k = 1.0 - math.exp(-min(0.5, gap) / 0.30)
            self.slope_s += k * (raw - self.slope_s)
        self.slope_t = ts[-1]
        self.slope = float(self.slope_s)
        return self.slope

    def estimate_ttc(self):
        """TTC = 1 / (d ln s / dt)，仅在接近时有效；远离/静止时返回 inf。"""
        self.compute_growth()
        if self.slope > 0.02:
            self.ttc = 1.0 / self.slope
        else:
            self.ttc = float("inf")
        return self.ttc

    def __repr__(self):
        return f"Track#{self.id}({self.cls}, risk={self.risk:.2f}, ttc={self.ttc:.1f})"


class Tracker:
    def __init__(self):
        self._next_id = 1
        self.tracks: list[Track] = []
        self.max_missed = TRACKING["max_missed"]

    def reset(self):
        self._next_id = 1
        self.tracks = []

    def update(self, dets, t):
        """输入检测列表, 输出存活(本帧匹配到)的轨迹列表。"""
        matched_tracks, used_dets = [], set()
        # 贪心 IoU 匹配
        pairs = []
        for ti, tr in enumerate(self.tracks):
            if tr.missed > self.max_missed:
                continue
            for di, det in enumerate(dets):
                iou = _iou(tr.box, det.box)
                if iou >= TRACKING["iou_thresh"]:
                    pairs.append((iou, ti, di))
        pairs.sort(key=lambda p: -p[0])
        tr_used, det_used = set(), set()
        for iou, ti, di in pairs:
            if ti in tr_used or di in det_used:
                continue
            tr_used.add(ti); det_used.add(di)
            self.tracks[ti].update(dets[di], t)
            matched_tracks.append(self.tracks[ti])
        # 轨迹失配 -> miss
        for ti, tr in enumerate(self.tracks):
            if ti not in tr_used:
                tr.miss(t)
        # 新检测 -> 新轨迹
        for di, det in enumerate(dets):
            if di not in det_used:
                tr = Track(self._next_id, det, t)
                self._next_id += 1
                self.tracks.append(tr)
                matched_tracks.append(tr)
        # 清理长时间失配的轨迹
        self.tracks = [tr for tr in self.tracks if tr.missed <= self.max_missed]
        # 返回全部存活轨迹(含暂时漏检的): 漏检帧继续沿用上一帧的平滑速度与风险,
        # 让速度/风险连续保持, 而不是一帧有一帧没有。
        return list(self.tracks)

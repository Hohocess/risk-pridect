# -*- coding: utf-8 -*-
"""risk_learned.py — 学习型风险评分器(运行时)
由 train_risk_net.py 在 Nexar FULL 上反向传播训练出 risk_params.json:
  区域网格权重 W_reg[6x8](自身参考系), 类别权重 w_cls[4], 时间加权 w_time[3](过去/当前/未来),
  运动参数 w_vln(接近速度)/w_accel(加速度)/w_prox(近距离)/w_center(车道居中)/b0。
assess_track(track, W, H) 用 Track.history[(t, ln_scale, xc像素, yb像素)] 估算速度/加速度/
推算未来位置, 按过去-当前-未来三时点区域权重加权, 输出 risk/level/ttc/方向/加速度/预测框
写入 track 属性(risk_source='LEARNED', motion dict)。
"""
import json, math, os
import numpy as np

from config import RISK
from risk import risk_to_level

CLS_INDEX = {"pedestrian": 0, "cyclist": 1, "vehicle": 2, "unknown": 3}
APPROACH_SLOPE = RISK["approach_slope"]


def _linfit(ts, ys):
    n = len(ts)
    if n < 2:
        return 0.0
    tm = sum(ts) / n
    ym = sum(ys) / n
    d = sum((t - tm) ** 2 for t in ts)
    if d < 1e-12:
        return 0.0
    return sum((t - tm) * (y - ym) for t, y in zip(ts, ys)) / d


def _poly2a(ts, ys):
    n = len(ts)
    if n < 4:
        return 0.0
    x = np.asarray(ts, dtype=np.float64) - ts[-1]
    y = np.asarray(ys, dtype=np.float64)
    try:
        c = np.polyfit(x, y, 2)
        return float(2.0 * c[0])
    except Exception:
        return 0.0


def _sig(x):
    return 1.0 / (1.0 + math.exp(-x))


class LearnedRiskParams:
    def __init__(self, d):
        g = d.get("grid", [6, 8])
        self.rows, self.cols = int(g[0]), int(g[1])
        self.W_reg = np.asarray(d["W_reg"], dtype=np.float64)
        self.w_cls = np.asarray(d.get("w_cls", [1.25, 1.2, 1.0, 0.85]), dtype=np.float64)
        self.w_time = np.asarray(d.get("w_time", [0.3, 0.5, 0.2]), dtype=np.float64)
        self.w_vln = float(d.get("w_vln", 0.5))
        self.w_accel = float(d.get("w_accel", 0.2))
        self.w_prox = float(d.get("w_prox", 0.3))
        self.w_center = float(d.get("w_center", -0.2))
        self.b0 = float(d.get("b0", 0.0))
        self.calib_shift = float(d.get("calib_shift", 0.0))
        self.past_dt = float(d.get("past_dt", 0.5))
        self.fut_dt = float(d.get("fut_dt", 1.0))

    @staticmethod
    def load(path):
        if not path or not os.path.exists(path):
            return None
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            if "W_reg" not in d:
                return None
            return LearnedRiskParams(d)
        except Exception:
            return None


class LearnedRiskScorer:
    def __init__(self, params):
        self.p = params

    def _cell(self, xc, yb):
        R, C = self.p.rows, self.p.cols
        r = min(R - 1, max(0, int(yb * R)))
        c = min(C - 1, max(0, int(xc * C)))
        return r, c

    def assess_track(self, track, W, H):
        p = self.p
        hist = list(track.history)
        if len(hist) < 2:
            track.risk_source = "NONE"
            return None
        ts = [h[0] for h in hist]
        xcs = [h[2] / W for h in hist]   # 归一化(与训练特征同轴)
        ybs = [h[3] / H for h in hist]
        lns = [h[1] for h in hist]       # ln_scale(像素半尺寸)
        vx = _linfit(ts[-3:], xcs[-3:])
        vy = _linfit(ts[-3:], ybs[-3:])
        vln = _linfit(ts[-3:], lns[-3:])      # d ln_scale / dt
        aln = _poly2a(ts[-6:], lns[-6:])
        ax = _poly2a(ts[-6:], xcs[-6:])
        ay = _poly2a(ts[-6:], ybs[-6:])
        xc, yb, ln = xcs[-1], ybs[-1], lns[-1]
        tp = ts[-1] - p.past_dt
        bi = min(range(len(ts)), key=lambda i: abs(ts[i] - tp))
        px, py = xcs[bi], ybs[bi]
        dt = p.fut_dt
        fx = min(1.0, max(0.0, xc + vx * dt + 0.5 * ax * dt * dt))
        fy = min(1.0, max(0.0, yb + vy * dt + 0.5 * ay * dt * dt))
        r0, c0 = self._cell(xc, yb)
        r1, c1 = self._cell(px, py)
        r2, c2 = self._cell(fx, fy)
        Wr = p.W_reg
        zone = p.w_time[0] * Wr[r1, c1] + p.w_time[1] * Wr[r0, c0] + p.w_time[2] * Wr[r2, c2]
        ci = CLS_INDEX.get(track.cls, 3)
        cls_w = float(p.w_cls[ci])
        v_ln_area = 2.0 * vln              # ln(面积) 速度
        aln_area = 2.0 * aln               # ln(面积) 加速度
        area_frac = max(0.0, math.exp(2.0 * ln) / (W * H))
        prox = max(0.0, min(1.0, (yb - 0.25) / 0.65))  # 对齐训练: 训练 ln 为像素面积, area 项饱和=1
        vln_n = max(-4.0, min(4.0, v_ln_area * 2.0))
        aln_n = max(-6.0, min(6.0, aln_area * 1.5))
        center = abs(xc - 0.5) * 2.0
        logit = p.b0 + p.calib_shift + zone + cls_w + p.w_vln * vln_n + p.w_accel * aln_n + p.w_prox * prox + p.w_center * center
        risk = _sig(logit)
        ttc = 1.0 / v_ln_area if v_ln_area > APPROACH_SLOPE else float("inf")
        direction = "APPROACH" if v_ln_area > APPROACH_SLOPE else ("AWAY" if v_ln_area < -APPROACH_SLOPE else "STATIC")
        scale = math.exp(max(-2.0, min(2.0, vln * dt + 0.5 * aln * dt * dt)))  # e^±2 线性尺寸上限
        cw = max(2.0, min(float(W), (track.box[2] - track.box[0]) * scale))
        ch = max(2.0, min(float(H), (track.box[3] - track.box[1]) * scale))
        track.risk = risk
        track.ttc = ttc
        track.slope = vln
        track.risk_source = "LEARNED"
        track.level = risk_to_level(risk)
        track.motion = {
            "dir": direction,
            "accel": round(aln_area, 3),
            "zone": round(float(zone), 3),
            "area_frac": round(area_frac, 5),
            "fut": [float(fx * W), float(fy * H), cw, ch],
            "past_cell": [r1, c1],
            "cur_cell": [r0, c0],
            "fut_cell": [r2, c2],
        }
        return risk

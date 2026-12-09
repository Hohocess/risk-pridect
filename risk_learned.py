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

from config import RISK, MOTION_SMOOTH
from risk import risk_to_level

CLS_INDEX = {"pedestrian": 0, "cyclist": 1, "vehicle": 2, "unknown": 3}
APPROACH_SLOPE = RISK["approach_slope"]

# 时域平滑参数: 速度用约 0.6s 窗口回归 + 0.35s 时间常数 EMA;
# 漏检帧保持(hold)上一帧速度, 避免速度/风险一帧有、一帧没有。
SPEED_WIN_S = float(MOTION_SMOOTH.get("speed_win_s", 0.6))
SPEED_TAU_S = float(MOTION_SMOOTH.get("speed_tau_s", 0.35))
ACCEL_TAU_S = float(MOTION_SMOOTH.get("accel_tau_s", 0.8))
HOLD_S = float(MOTION_SMOOTH.get("hold_s", 0.5))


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


def _wlinfit(ts, ys, t_ref, win):
    """在最近 win 秒的样本上做加权最小二乘(越新权重越大), 返回斜率(单位 1/s)。

    相比只取最后 3 个点, 整个窗口回归能显著抑制逐帧检测框抖动带来的速度跳变。
    """
    pts = [(t, y) for t, y in zip(ts, ys) if t >= t_ref - win]
    n = len(pts)
    if n < 2:
        return 0.0
    ts_a = np.asarray([p[0] for p in pts], dtype=np.float64)
    ys_a = np.asarray([p[1] for p in pts], dtype=np.float64)
    age = t_ref - ts_a
    w = np.exp(-age / max(win * 0.45, 1e-3))
    A = np.vstack([np.ones(n), ts_a - t_ref]).T * w[:, None]
    b = ys_a * w
    try:
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    except Exception:
        return 0.0
    return float(coef[1])


def _poly2a(ts, ys):
    """对最近约 0.9s 内最多 12 个点做二次拟合, 返回二阶导数(单位 1/s^2)。"""
    n = len(ts)
    if n < 4:
        return 0.0
    k = min(12, n)
    x = np.asarray(ts[-k:], dtype=np.float64) - ts[-1]
    if x[-1] - x[0] < 0.12:
        return 0.0
    y = np.asarray(ys[-k:], dtype=np.float64)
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
        t_now = ts[-1]
        # 整窗口加权回归 -> 抗单帧框抖动
        vx_raw = _wlinfit(ts, xcs, t_now, SPEED_WIN_S)
        vy_raw = _wlinfit(ts, ybs, t_now, SPEED_WIN_S)
        vln_raw = _wlinfit(ts, lns, t_now, SPEED_WIN_S)   # d ln_scale / dt
        aln_raw = _poly2a(ts, lns)
        ax_raw = _poly2a(ts, xcs)
        ay_raw = _poly2a(ts, ybs)
        # EMA 时域平滑; 漏检帧没有新观测 -> 保持上一帧速度(hold), 不归零也不跳变
        st = track.mstate
        prev_t = st.get("t_meas")
        if prev_t is None or (t_now - prev_t) > HOLD_S or (t_now - prev_t) < 0:
            st["vx"], st["vy"], st["vln"] = vx_raw, vy_raw, vln_raw
            st["ax"], st["ay"], st["aln"] = ax_raw, ay_raw, aln_raw
            st["t_meas"] = t_now
        elif t_now > prev_t + 1e-6:
            dt_step = min(0.5, t_now - prev_t)
            kv = 1.0 - math.exp(-dt_step / SPEED_TAU_S)
            ka = 1.0 - math.exp(-dt_step / ACCEL_TAU_S)
            st["vx"] += kv * (vx_raw - st["vx"])
            st["vy"] += kv * (vy_raw - st["vy"])
            st["vln"] += kv * (vln_raw - st["vln"])
            st["ax"] += ka * (ax_raw - st["ax"])
            st["ay"] += ka * (ay_raw - st["ay"])
            st["aln"] += ka * (aln_raw - st["aln"])
            st["t_meas"] = t_now
        vx, vy, vln, aln = st["vx"], st["vy"], st["vln"], st["aln"]
        ax, ay = st.get("ax", 0.0), st.get("ay", 0.0)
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

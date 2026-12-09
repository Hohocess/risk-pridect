"""接近风险评估引擎
输入: 跟踪后的目标框(含尺寸连续历史)
输出: 每个目标的 0~1 风险分、TTC、车道区域、分级, 以及场景总体风险。

核心依据:
  1. 目标框大小连续变化 -> ln(尺寸) 斜率 = 接近/远离速率 -> TTC 估计
  2. 画面位置        -> 车道区域(正前方/左右前/远处侧面)
  3. 目标类型        -> 弱势交通参与者权重更高
"""
from config import RISK, LEARNED_RISK, LEVEL_ORDER


def clip01(x):
    return max(0.0, min(1.0, float(x)))


def risk_to_level(risk):
    for lv in reversed(LEVEL_ORDER):
        if lv in RISK["level_th"] and risk >= RISK["level_th"][lv]:
            return lv
    return "LOW"


def lane_zone(box, W, H):
    """按归一化位置划分车道区域。"""
    xc = (box[0] + box[2]) / 2.0 / W
    yb = box[3] / H
    fx0, fx1 = RISK["forward_x"]
    t0, t1 = RISK["front_x"]
    if fx0 <= xc <= fx1 and yb >= RISK["forward_yb"]:
        return "forward"
    if t0 <= xc <= t1 and yb >= RISK["front_yb"]:
        return "front_left" if xc < 0.5 else "front_right"
    return "other"


def _prox_risk(box, W, H):
    """基于框底部贴近画面底部(距离近)与相对面积的近距离风险 0~1。"""
    yb = box[3] / H
    area = (box[2] - box[0]) * (box[3] - box[1]) / (W * H)
    yb_norm = clip01((yb - 0.30) / 0.60)
    area_norm = clip01((area - 0.004) / 0.05)
    return 0.55 * yb_norm + 0.45 * area_norm


def _ttc_risk(ttc):
    lo, hi = RISK["ttc_lo"], RISK["ttc_hi"]
    if ttc <= lo:
        return 1.0
    if ttc >= hi:
        return 0.0
    return clip01(1.0 - (ttc - lo) / (hi - lo))


class ObjectRisk:
    __slots__ = ("track", "risk", "level", "ttc", "slope", "zone", "lane",
                 "source", "speed_risk", "prox", "label", "box")

    def __init__(self, track, W, H):
        self.track = track
        self.label = track.cls
        self.box = track.box
        self.zone = lane_zone(track.box, W, H)
        self.lane = RISK["lane_score"].get(self.zone, RISK["lane_score"]["other"])
        learned = track.risk_source == "LEARNED" and track.motion is not None
        if not learned:
            self.slope = track.compute_growth()
        else:
            self.slope = track.slope
        self.prox = _prox_risk(track.box, W, H)
        tw = RISK["type_weight"].get(track.cls, RISK["type_weight"]["unknown"])
        if learned:
            self.ttc = track.ttc
            self.speed_risk = track.motion.get("speed_risk", 0.0)
            self.source = "LEARNED"
            learned_risk = track.risk
            gh = track.compute_growth()
            if gh > RISK["approach_slope"]:
                h_speed = _ttc_risk(1.0 / gh)
            elif gh < -RISK["approach_slope"]:
                h_speed = 0.25 * self.prox
            else:
                h_speed = 0.75 * self.prox
            h_raw = 0.66 * h_speed + 0.34 * self.lane
            h_risk = clip01(h_raw * tw)
            if LEARNED_RISK.get("fusion", "blend") == "max":
                self.risk = clip01(max(learned_risk, h_risk))
            else:
                bw = float(LEARNED_RISK.get("blend", 0.55))
                self.risk = clip01(bw * learned_risk + (1.0 - bw) * h_risk)
            track.risk = self.risk
            self.level = risk_to_level(self.risk)
            track.level = self.level
            return
        if self.slope > RISK["approach_slope"]:
            self.ttc = 1.0 / self.slope
            self.speed_risk = _ttc_risk(self.ttc)
            self.source = "TTC"
        elif self.slope < -RISK["approach_slope"]:
            self.ttc = float("inf")
            self.speed_risk = 0.25 * self.prox
            self.source = "AWAY"
        else:
            self.ttc = float("inf")
            self.speed_risk = 0.75 * self.prox
            self.source = "STATIC"
        raw = 0.66 * self.speed_risk + 0.34 * self.lane
        risk = clip01(raw * tw)
        risk = 0.65 * risk + 0.35 * track.risk   # 与历史风险时序平滑
        self.risk = risk
        track.risk = risk
        track.ttc = self.ttc
        track.slope = self.slope
        track.risk_source = self.source
        self.level = risk_to_level(risk)
        track.level = self.level


class SceneRisk:
    __slots__ = ("risk", "level", "top", "objects", "danger_objects")

    def __init__(self, risk, level, top, objects):
        self.risk = risk
        self.level = level
        self.top = top
        self.objects = objects
        self.danger_objects = [o for o in objects if o.level in ("CAUTION", "DANGER")]


class RiskAssessor:
    def __init__(self):
        self.scene_risk = 0.0
        self.scene_level = "LOW"

    def assess(self, tracks, W, H):
        objs = [ObjectRisk(t, W, H) for t in tracks]
        objs.sort(key=lambda o: -o.risk)
        scene = max((o.risk for o in objs), default=0.0)
        ema = RISK["scene_ema"]
        self.scene_risk = ema * scene + (1 - ema) * self.scene_risk
        level = risk_to_level(self.scene_risk)
        self.scene_level = level
        top = objs[0] if objs else None
        return SceneRisk(self.scene_risk, level, top, objs)

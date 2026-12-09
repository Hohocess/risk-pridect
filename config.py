"""行驶风险预警系统 - 配置"""
import os

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")

DETECTION = {
    "input_size": 640,        # YOLO 输入边长
    "conf": 0.30,             # 检测置信度阈值
    "iou": 0.45,              # NMS IoU
    "backend_order": ["onnx", "ultralytics", "hog"],  # 按优先级选择可用后端
    "onnx_path": os.path.join(MODEL_DIR, "yolov8n.onnx"),
    "car_cascade": os.path.join(MODEL_DIR, "haarcascade_car.xml"),
    "hog_win_stride": 8,
    "max_detections": 24,
}

# COCO 80 类名索引 -> 业务类别映射
COCO_TO_CLASS = {
    "person": "pedestrian",
    "bicycle": "cyclist",
    "motorcycle": "cyclist",
    "car": "vehicle",
    "bus": "vehicle",
    "truck": "vehicle",
}

TRACKING = {
    "iou_thresh": 0.25,       # 帧间 IoU 匹配阈值
    "max_missed": 6,          # 丢帧容忍
    "window_s": 0.45,         # 尺寸变化率估计时间窗(秒)
    "box_smooth": 0.55,       # 目标框 EMA 平滑系数
    "min_history": 3,         # 斜率估计最少样本数
}

# 运动估计的时域平滑与保持: 速度在整段窗口上加权回归 + EMA,
# 漏检帧继续沿用上一帧速度(hold), 让逐帧速度/风险连续而不是一跳一跳。
MOTION_SMOOTH = {
    "speed_win_s": 0.6,       # 速度回归窗口(秒)
    "speed_tau_s": 0.35,      # 速度 EMA 时间常数(秒)
    "accel_tau_s": 0.8,       # 加速度 EMA 时间常数(秒)
    "hold_s": 0.5,            # 无新观测时保持上一速度的最长时间(秒)
}

RISK = {
    # TTC 风险映射区间(秒)：低于 ttc_lo 视为 1.0，高于 ttc_hi 视为 0
    "ttc_lo": 0.8,
    "ttc_hi": 3.5,
    "approach_slope": 0.02,  # ln(尺寸) 变化率阈值, 超过视为接近
    # 车道区域(归一化坐标)
    "forward_x": (0.30, 0.70),
    "forward_yb": 0.45,
    "front_x": (0.12, 0.88),
    "front_yb": 0.38,
    "lane_score": {"forward": 1.0, "front": 0.75, "other": 0.35},
    "type_weight": {"pedestrian": 1.25, "cyclist": 1.2, "vehicle": 1.0, "unknown": 0.85},
    "scene_ema": 0.30,        # 场景总体风险平滑
    # 分级阈值
    "level_th": {"DANGER": 0.85, "CAUTION": 0.65, "ATTENTION": 0.45},
}

# 学习型风险参数(由 train_risk_net.py 在 Nexar FULL 上反向传播训练)
LEARNED_RISK = {
    "enabled": True,
    "params_path": os.path.join(os.path.dirname(os.path.abspath(__file__)), "risk_params.json"),
    "grid_rows": 6,
    "grid_cols": 8,
    "blend": 0.5,
    "fusion": "max",
}

COLORS = {
    "LOW":       (60, 200, 60),
    "ATTENTION": (0, 220, 235),
    "CAUTION":   (0, 140, 255),
    "DANGER":    (0, 0, 255),
    "box_holder": (180, 180, 180),
}

LEVEL_ORDER = ["LOW", "ATTENTION", "CAUTION", "DANGER"]

AUDIO = {"beep_on": True}

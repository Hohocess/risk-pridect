"""目标检测器抽象与多后端实现
支持三种后端(按优先级尝试)：
  1. onnx       - YOLOv8n ONNX + onnxruntime (推荐, CPU 快速)
  2. ultralytics- ultralytics YOLOv8 (若已安装)
  3. hog        - OpenCV HOG 行人 + 运动目标车辆启发式(无需任何模型文件)
"""
import os
import cv2
import numpy as np

from config import DETECTION, COCO_TO_CLASS

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]
CLASS_OF_INTEREST = set(COCO_TO_CLASS.keys())
# 常见前端行车视频用的模型类别词(旧版 COCO 或训练集差异兜底)
SYNONYMS = {
    "person": "person", "pedestrian": "person", "people": "person",
    "car": "car", "auto": "car", "automobile": "car",
    "truck": "truck", "bus": "bus", "van": "car",
    "bicycle": "bicycle", "bike": "bicycle", "motorcycle": "motorcycle", "motorbike": "motorcycle",
}


class Detection:
    __slots__ = ("box", "cls", "conf", "label", "raw_name")

    def __init__(self, box, cls, conf, label=None, raw_name=None):
        # box: (x1, y1, x2, y2) 浮点, 原始帧坐标
        self.box = tuple(float(v) for v in box)
        self.cls = cls
        self.conf = float(conf)
        self.label = label or cls
        self.raw_name = raw_name or ""

    def __repr__(self):
        return f"Detection({self.label} {self.conf:.2f} {tuple(round(v) for v in self.box)})"


def _map_coco_name(name):
    k = name.lower()
    if k in COCO_TO_CLASS:
        return COCO_TO_CLASS[k]
    if k in SYNONYMS:
        return COCO_TO_CLASS.get(SYNONYMS[k], "unknown")
    return None


# ---------------------------------------------------------------- ONNX YOLOv8
class OnnxYoloDetector:
    name = "onnx"

    def __init__(self, path=None, conf=None, iou=None, input_size=None, max_det=None):
        import onnxruntime as ort
        path = path or DETECTION["onnx_path"]
        if not os.path.exists(path):
            raise FileNotFoundError(f"ONNX 模型不存在: {path}")
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.conf = DETECTION["conf"] if conf is None else conf
        self.iou = DETECTION["iou"] if iou is None else iou
        self.input_size = DETECTION["input_size"] if input_size is None else input_size
        self.max_det = DETECTION["max_detections"] if max_det is None else max_det
        self.name = "onnx-yolov8n"

    def detect(self, frame):
        h, w = frame.shape[:2]
        img, (ratio, pad) = self._letterbox(frame, self.input_size)
        blob = img[:, :, ::-1].transpose(2, 0, 1).astype(np.float32)[None] / 255.0
        out = self.session.run(None, {self.session.get_inputs()[0].name: blob})[0]
        out = out[0].transpose(1, 0)          # (8400, 84)
        xs, ys = out[:, 0], out[:, 1]
        ws, hs = out[:, 2], out[:, 3]
        scores, cls_ids = out[:, 4:].max(axis=1), out[:, 4:].argmax(axis=1)
        keep = scores >= self.conf
        if not keep.any():
            return []
        xs, ys, ws, hs, scores, cls_ids = xs[keep], ys[keep], ws[keep], hs[keep], scores[keep], cls_ids[keep]
        x1 = (xs - ws / 2 - pad[0]) / ratio[0]
        y1 = (ys - hs / 2 - pad[1]) / ratio[1]
        x2 = (xs + ws / 2 - pad[0]) / ratio[0]
        y2 = (ys + hs / 2 - pad[1]) / ratio[1]
        x1 = x1.clip(0, w - 1); x2 = x2.clip(0, w - 1)
        y1 = y1.clip(0, h - 1); y2 = y2.clip(0, h - 1)
        keep = (x2 - x1 > 4) & (y2 - y1 > 4)
        boxes = np.stack([x1, y1, x2, y2], axis=1)[keep]
        scores = scores[keep]; cls_ids = cls_ids[keep]
        idx = self._nms(boxes, scores, self.iou)
        dets = []
        for i in idx[:self.max_det]:
            cls_id = int(cls_ids[i])
            name = COCO_NAMES[cls_id] if cls_id < len(COCO_NAMES) else "?"
            biz = _map_coco_name(name)
            if biz is None:
                continue
            dets.append(Detection(boxes[i], biz, scores[i], label=name, raw_name=name))
        return dets

    @staticmethod
    def _letterbox(img, size=640, color=114):
        h, w = img.shape[:2]
        r = min(size / w, size / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), color, dtype=np.uint8)
        dx, dy = (size - nw) // 2, (size - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = resized
        return canvas, (r, r), (dx, dy)

    @staticmethod
    def _nms(boxes, scores, iou_thr):
        x1, y1, x2, y2 = boxes.T
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size:
            i = order[0]
            keep.append(int(i))
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
            union = areas[i] + areas[order[1:]] - inter
            ovr = inter / np.maximum(union, 1e-6)
            order = order[1:][ovr <= iou_thr]
        return keep


# ------------------------------------------------------------ ultralytics 后端
class UltralyticsDetector:
    name = "ultralytics"

    def __init__(self, weights="yolov8n.pt", conf=None):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf = DETECTION["conf"] if conf is None else conf
        self.name = "ultralytics-yolov8n"

    def detect(self, frame):
        res = self.model.predict(frame, imgsz=DETECTION["input_size"], conf=self.conf,
                                 iou=DETECTION["iou"], verbose=False, device="cpu")
        dets = []
        if not res:
            return dets
        for r in res:
            names = r.names
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                name = names.get(cls_id, "?")
                biz = _map_coco_name(name)
                if biz is None:
                    continue
                dets.append(Detection((x1, y1, x2, y2), biz, conf, label=name, raw_name=name))
        return dets


# ------------------------------------------------ HOG + 运动启发式(无模型兜底)
class HogDetector:
    """无需下载任何模型：HOG 行人检测 + 背景差分运动目标(作为车辆类启发式)。
    适合在没有网络/模型文件的机器上离线运行。"""
    name = "hog"

    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.car_cascade = None
        if os.path.exists(DETECTION["car_cascade"]):
            self.car_cascade = cv2.CascadeClassifier(DETECTION["car_cascade"])
        self.mog = None
        self.bg_scale = 0.5
        self.name = "hog+mog"

    def detect(self, frame):
        h, w = frame.shape[:2]
        dets = []
        # 1) 行人: HOG 检测(缩放到宽度 960 内提速)
        scale_w = 960.0 / w if w > 960 else 1.0
        if scale_w < 1.0:
            work = cv2.resize(frame, (int(w * scale_w), int(h * scale_w)))
            ox, oy = 1.0 / scale_w, 1.0 / scale_w
        else:
            work, ox, oy = frame, 1.0, 1.0
        (rects, _) = self.hog.detectMultiScale(work, winStride=(8, 8), padding=(8, 8), scale=1.06)
        for (x, y, bw, bh) in rects:
            dx, dy = int(x * ox), int(y * oy)
            dw, dh = int(bw * ox), int(bh * oy)
            dets.append(Detection((dx, dy, dx + dw, dy + dh), "pedestrian", 0.55,
                                  label="person", raw_name="person"))
        # 2) 车辆: 背景差分运动团块 + 可选的 haar 车级联
        small = cv2.resize(frame, (int(w * self.bg_scale), int(h * self.bg_scale)))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        if self.mog is None:
            self.mog = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=90, detectShadows=False)
        fg = self.mog.apply(gray, learningRate=0.03)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fg = cv2.dilate(fg, np.ones((9, 9), np.uint8), iterations=1)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        inv = 1.0 / self.bg_scale
        horizon = int(h * 0.45)
        for c in cnts:
            x, y, bw, bh = cv2.boundingRect(c)
            if bh < 16 * inv or bw < 16 * inv or bw * bh < 1200 * (inv ** 2):
                continue
            x1, y1, x2, y2 = x * inv, y * inv, (x + bw) * inv, (y + bh) * inv
            if y2 < horizon:  # 只关心地平线以下(地面附近)的移动目标
                continue
            aspect = (x2 - x1) / max(y2 - y1, 1e-3)
            if y2 - y1 < h * 0.12 and aspect > 2.6:  # 太扁平且太小的噪声带
                continue
            biz = "vehicle" if aspect > 0.7 else "pedestrian"
            dets.append(Detection((x1, y1, x2, y2), biz, 0.45, label="motion", raw_name="motion"))
        if self.car_cascade is not None:
            cars = self.car_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3,
                                                     minSize=(int(48 * self.bg_scale), int(30 * self.bg_scale)))
            for (x, y, bw, bh) in cars:
                dets.append(Detection((x * inv, y * inv, (x + bw) * inv, (y + bh) * inv),
                                      "vehicle", 0.6, label="car", raw_name="car"))
        # 去重: 同类别高重叠合并
        dets = self._dedup(dets)
        return dets

    @staticmethod
    def _dedup(dets):
        out = []
        for d in sorted(dets, key=lambda d: -d.conf):
            dup = False
            for o in out:
                if o.cls != d.cls:
                    continue
                iou = _iou(d.box, o.box)
                if iou > 0.35:
                    dup = True
                    break
            if not dup:
                out.append(d)
        return out


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(union, 1e-6)


def make_detector(backend=None, logger=None):
    """按配置优先级选择可用检测后端。"""
    def log(msg):
        if logger:
            logger(msg)
    order = [backend] if backend else list(DETECTION["backend_order"])
    for name in order:
        try:
            if name == "onnx":
                d = OnnxYoloDetector()
            elif name == "ultralytics":
                d = UltralyticsDetector()
            elif name == "hog":
                d = HogDetector()
            else:
                continue
            log(f"检测后端: {d.name}")
            return d
        except Exception as e:
            log(f"后端 {name} 不可用: {e}")
    raise RuntimeError("没有可用的检测后端(onnx/ultralytics/hog 均失败)")

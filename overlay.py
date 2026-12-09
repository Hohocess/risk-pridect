"""画面叠加: 目标框 + 风险标签 + 信息面板 + 预警横幅 + 车道引导。
中文文本经 PIL + 系统中文字体渲染(OpenCV putText 不支持 CJK)。
"""
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import COLORS

_FONT_PATHS = [
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "msyh.ttc"),
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "msyhbd.ttc"),
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "simhei.ttf"),
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "simsun.ttc"),
]
_font_cache = {}


def _font(px):
    if px not in _font_cache:
        for p in _FONT_PATHS:
            if os.path.exists(p):
                try:
                    _font_cache[px] = ImageFont.truetype(p, int(px))
                    break
                except Exception:
                    continue
        if px not in _font_cache:
            _font_cache[px] = ImageFont.load_default()
    return _font_cache[px]


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _text_w(text, font):
    bbox = font.getbbox(text)
    return bbox[2] - bbox[0]


def draw_track_box(frame, obj, t_s, flashing=False):
    """只画框(颜色按风险等级), 文字统一走 PIL 层。"""
    x1, y1, x2, y2 = [int(v) for v in obj.box]
    color = COLORS.get(obj.level, COLORS["LOW"])
    thick = 2
    if obj.level == "DANGER":
        thick = 3
        if flashing and (int(t_s * 4) % 2) == 0:
            color = (255, 255, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
    if obj.level == "DANGER":
        cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), color, 1)
    # 学习型模型: 预测的未来位置(虚线白框)
    mot = getattr(obj.track, "motion", None)
    if mot is not None and mot.get("fut"):
        fh_ = frame.shape[0]
        fw_ = frame.shape[1]
        try:
            fx, fy, fw, fh = [int(round(v)) for v in mot["fut"]]
            fx = max(0, min(fx, fw_ - 1)); fy = max(0, min(fy, fh_ - 1))
            fw = max(4, min(fw, fw_ - fx)); fh = max(4, min(fh, fh_ - fy))
            step = 8
            for sx in range(fx, fx + fw - 1, step * 2):
                cv2.line(frame, (int(sx), int(fy)), (int(min(sx + step, fx + fw)), int(fy)), (255, 255, 255), 1)
                cv2.line(frame, (int(sx), int(fy + fh)), (int(min(sx + step, fx + fw)), int(fy + fh)), (255, 255, 255), 1)
            for sy in range(fy, fy + fh - 1, step * 2):
                cv2.line(frame, (int(fx), int(sy)), (int(fx), int(min(sy + step, fy + fh))), (255, 255, 255), 1)
                cv2.line(frame, (int(fx + fw), int(sy)), (int(fx + fw), int(min(sy + step, fy + fh))), (255, 255, 255), 1)
        except Exception as exc:
            try:
                import sys as _sys
                _sys.stderr.write("FUTBOX_ERR fut=" + repr(mot.get("fut")) + "\n")
                import traceback
                traceback.print_exc()
            except Exception:
                pass


def draw_zone_guide(frame, W, H):
    pts = np.array([
        [int(W * 0.30), H],
        [int(W * 0.39), int(H * 0.62)],
        [int(W * 0.61), int(H * 0.62)],
        [int(W * 0.70), H],
    ], np.int32).reshape((-1, 1, 2))
    overlay = frame.copy()
    cv2.polylines(overlay, [pts], True, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)


def collect_texts(frame, scene, meta):
    """返回 (text, x, y, px, fg, bg) 列表, 供 PIL 统一渲染。"""
    h, w = frame.shape[:2]
    items = []
    cv_bg = (0, 0, 0, 200)
    # 目标标签
    for o in scene.objects:
        x1, y1, x2, y2 = [int(v) for v in o.box]
        color = COLORS.get(o.level, COLORS["LOW"])
        if getattr(o.track, "risk_source", "") == "LEARNED" and getattr(o.track, "motion", None):
            dword = {"APPROACH": "接近", "AWAY": "远离", "STATIC": "静止"}.get(o.track.motion.get("dir", "STATIC"), "静止")
            acc = max(-9.9, min(9.9, float(o.track.motion.get("accel", 0.0))))
            if o.ttc != float("inf"):
                tag = f"{o.label} {dword} a{acc:+.2f} TTC {o.ttc:.1f}s"
            else:
                tag = f"{o.label} {dword} a{acc:+.2f}"
            if getattr(o.track, "stale", False):
                tag += " 保持"   # 本帧漏检, 速度/风险沿用上一帧
        elif o.ttc != float("inf") and o.source == "TTC":
            tag = f"{o.label} TTC {o.ttc:.1f}s"
        elif o.source == "AWAY":
            tag = f"{o.label} 远离"
        else:
            tag = f"{o.label} 静止"
        items.append((tag + f"  R{o.risk:.2f}", x1, max(y1 - 26, 8), 16, (255, 255, 255, 255), cv_bg))
        items.append((o.zone, x1, y2 + 4, 13, (210, 210, 210, 255), None))
        items.append((f"{o.level}", x2 - 90, max(y1 - 26, 8), 16, color, cv_bg))
    # 面板
    items.append((f"FPS {meta.get('fps', 0):.0f}   帧 {meta.get('frame', 0)}", 16, 16, 15,
                  (255, 255, 255, 255), None))
    items.append((f"时间 {meta.get('t', 0):.1f}s   目标 {meta.get('n', 0)}", 16, 36,
                  15, (255, 255, 255, 255), None))
    items.append(("场景风险", 16, 60, 15, (255, 255, 255, 255), None))
    items.append((f"{meta.get('level', 'LOW')}   {meta.get('risk', 0):.2f}", 88, 88,
                  15, (255, 255, 255, 255), None))
    items.append((f"DRIVESAFE v1.0   {meta.get('t', 0):.1f}s", 12, h - 30, 14,
                  (255, 255, 255, 255), cv_bg))
    model_txt = "学习" if meta.get("learned") else "启发式"
    items.append((f"目标 {meta.get('n', 0)} | 后端 {meta.get('backend', '-')} | 模型 {model_txt}",
                  w - 380, h - 30, 13, (220, 220, 220, 255), cv_bg))
    # 预警横幅
    lv = scene.level
    if lv in ("CAUTION", "DANGER") and (int(meta.get('t', 0) * 4) % 2) == 1:
        color = COLORS[lv]
        top = int(h * 0.012)
        cv2.rectangle(frame, (0, top), (w, top + int(h * 0.07)), color, -1)
        if scene.top is not None:
            o = scene.top
            ttc = f" TTC {o.ttc:.1f}s" if o.ttc != float("inf") else ""
            if lv == "DANGER":
                text = f"\u26a0 碰撞风险：前方{o.label}接近!{ttc}"
            else:
                text = f"\u26a0 注意：前方{o.label}接近{ttc}"
        else:
            text = "\u26a0 碰撞风险"
        tw = _text_w(text, _font(30))
        items.append((text, max(8, int(w / 2 - tw / 2)), top + int(h * 0.07) - 36,
                      30, (10, 10, 10, 255), None))
    return items


def _draw_panel_bg(frame):
    cv2.rectangle(frame, (6, 6), (262, 100), (18, 18, 18, 210), -1)
    risk = 0.0
    # 风险条由调用方通过 scene 信息绘制
    return frame


def draw_risk_bar(frame, meta):
    x0, y0, x1, y1 = 84, 46, 248, 64
    cv2.rectangle(frame, (x0, y0), (x1, y1), (45, 45, 45), -1)
    risk = clamp(meta.get("risk", 0.0), 0, 1)
    fill = int(risk * (x1 - x0))
    if fill > 0:
        color = COLORS.get(meta.get("level", "LOW"), (0, 255, 0))
        cv2.rectangle(frame, (x0, y0), (x0 + fill, y1), color, -1)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (160, 160, 160), 1)


def compose(frame, scene, meta, flashing=True):
    W, H = frame.shape[1], frame.shape[0]
    draw_zone_guide(frame, W, H)
    t_s = meta.get("t", 0.0)
    for o in scene.objects:
        draw_track_box(frame, o, t_s, flashing)
    texts = collect_texts(frame, scene, meta)   # 画布上先画背景矩形/横幅
    draw_risk_bar(frame, meta)
    cv2.rectangle(frame, (6, 6), (262, 100), (18, 18, 18), -1)
    # PIL 文字层
    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for text, x, y, px, fg, bg in texts:
        font = _font(px)
        if bg is not None:
            bbox = font.getbbox(text)
            d.rectangle([x - 3, y, x + bbox[2] + 3, y + bbox[3] + 3], fill=bg)
        d.text((x, y), text, font=font, fill=fg)
    merged = Image.alpha_composite(pil, layer)
    out = np.array(merged.convert("RGB"))
    frame[:, :, :] = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    return frame

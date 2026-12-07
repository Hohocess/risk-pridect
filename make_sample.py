"""生成合成前视行车视频(用于无真实视频时的演示与自测)。
场景: 城市道路俯视近似透视, 包含：
  - 前方车辆逐渐接近(框变大, 位置下移 -> TTC 风险升高)
  - 行人从右侧横向穿越接近本车道
  - 远处静止目标(风险低)
  - 左侧车辆驶离(框变小 -> 远离)
"""
import argparse
import math
import os

import cv2
import numpy as np

W, H, FPS, DUR = 1280, 720, 30, 24

SKY = (140, 178, 214)
ROAD = (66, 66, 66)
LINE = (220, 220, 220)
GRASS = (70, 120, 60)


def perspective_scale(y_frac):
    """画面 y(0..1 从上到下) -> 远处物体缩放因子。底部最大。"""
    return 0.18 + 1.7 * (y_frac ** 2)


def draw_scene(img, t):
    horizon = int(H * 0.42)
    cv2.rectangle(img, (0, 0), (W, horizon), SKY, -1)
    cv2.rectangle(img, (0, horizon + int(H * 0.03)), (W, H), ROAD, -1)
    # 草地带
    cv2.rectangle(img, (0, horizon), (W, horizon + int(H * 0.03)), GRASS, -1)
    # 车道线(会聚到消失点)
    vpx, vpy = W // 2, horizon
    for fx in (0.28, 0.38, 0.62, 0.72):
        x0 = int(fx * W)
        cv2.line(img, (x0, H), (vpx, vpy), LINE, 2 if fx not in (0.38, 0.62) else 1)
    # 两侧护栏/建筑简影
    for fx in (0.06, 0.94):
        cv2.rectangle(img, (int(fx * W) - 30, horizon + 10), (int(fx * W) + 30, H), (90, 95, 100), -1)


def draw_vehicle(img, cx_screen, bottom_y, w_px, h_px, color, label=""):
    x1 = int(cx_screen - w_px / 2)
    y1 = int(bottom_y - h_px)
    x2 = int(cx_screen + w_px / 2)
    y2 = int(bottom_y)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (10, 10, 10), 2)
    # 车窗
    cv2.rectangle(img, (x1 + int(w_px * 0.15), y1 + int(h_px * 0.12)),
                  (x2 - int(w_px * 0.15), y1 + int(h_px * 0.4)), (150, 180, 200), -1)
    cv2.putText(img, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)


def draw_person(img, cx, bottom_y, h_px, color):
    h_px = int(h_px)
    x = int(cx)
    y = int(bottom_y - h_px)
    cv2.rectangle(img, (int(x - h_px // 4), y), (int(x + h_px // 4), int(bottom_y)), color, -1)
    cv2.circle(img, (x, y - h_px // 8), max(2, h_px // 7), color, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="samples/demo_road.mp4")
    ap.add_argument("--seconds", type=int, default=DUR)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(args.out, fourcc, FPS, (W, H))
    total = args.seconds * FPS
    for i in range(total):
        t = i / FPS
        img = np.zeros((H, W, 3), dtype=np.uint8)
        draw_scene(img, t)
        # 1) 前方目标车: 从远处接近(8s 处开始靠近到最近, 然后保持)
        if 3 <= t < 14:
            prog = (t - 3) / (11 - 3)          # 0→1 接近
            yb = H * (0.52 + 0.40 * (1 - prog))            # 底部从 52% 下到 92%
            scale = perspective_scale((yb / H - 0.42) / 0.58)
            wpx = int(150 * scale); hpx = int(120 * scale)
            cx = W * 0.5 + 60 * math.sin(t * 0.6) * (1 - prog * 0.6)
            draw_vehicle(img, cx, yb, wpx, hpx, (30, 90, 200), "car")
        # 2) 行人: 从右向左横穿(12s~18s), 逐渐进入本车道
        if 11 <= t <= 18:
            ph = (t - 11) / 7
            cx = W * (0.88 - 0.5 * ph)
            yb = H * (0.45 + 0.30 * ph)
            scale = perspective_scale((yb / H - 0.42) / 0.58)
            draw_person(img, cx, yb, int(140 * scale), (40, 40, 190))
        # 3) 左侧车辆驶离: 框变小
        if 0 <= t < 10:
            ym = 1 - t / 10
            yb = H * (0.62 + 0.30 * (1 - ym))
            scale = perspective_scale((yb / H - 0.42) / 0.58)
            wpx = int(180 * scale); hpx = int(140 * scale)
            draw_vehicle(img, W * 0.16, yb, wpx, hpx, (30, 160, 60), "car")
        # 4) 远端静止车辆(低风险)
        if 0 <= t < 20:
            yb = H * 0.47
            scale = perspective_scale((yb / H - 0.42) / 0.58)
            draw_vehicle(img, W * 0.68, yb, int(110 * scale), int(90 * scale), (120, 120, 130), "car")
        if t % 1 < 0.02:
            print(f"frame {i}/{total} t={t:.0f}s", flush=True)
        vw.write(img)
    vw.release()
    print("SAMPLE_DONE", args.out)


if __name__ == "__main__":
    main()

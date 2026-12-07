"""命令行入口: 对前视行车视频做目标检测 + 接近风险分析, 导出标注视频与报告。

用法:
  python main.py -i 输入视频.mp4 [-o 输出.mp4] [--backend auto|onnx|ultralytics|hog]
                [--max-frames N] [--no-save] [--beep] [--csv 事件.csv]
"""
import argparse
import json
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "py_deps"))
import time

import cv2

from engine import AnalysisEngine
from config import COLORS, LEVEL_ORDER


def main():
    ap = argparse.ArgumentParser(description="面向前视行车视频的接近风险预警系统")
    ap.add_argument("-i", "--input", required=True, help="输入视频路径")
    ap.add_argument("-o", "--output", default=None, help="输出标注视频路径(默认: 输入名_annotated.mp4)")
    ap.add_argument("--backend", default="auto", choices=["auto", "onnx", "ultralytics", "hog"],
                    help="检测后端")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-save", action="store_true", help="只分析不导出视频")
    ap.add_argument("--beep", action="store_true", help="风险升级时发出提示音")
    ap.add_argument("--csv", default=None, help="事件 CSV 输出路径")
    ap.add_argument("--preview", action="store_true", help="实时弹出 OpenCV 预览窗口")
    args = ap.parse_args()

    if args.output is None:
        base = args.input.rsplit(".", 1)
        args.output = base[0] + "_annotated.mp4"

    engine = AnalysisEngine(backend=args.backend if args.backend != "auto" else None)

    def progress(i, total, res):
        pct = int(i * 100 / total) if total else 0
        if res is not None:
            lv = res.scene.level
            print(f"\r[{pct:3d}%] 帧 {i}/{total} t={res.t:.1f}s 场景风险 {res.scene.risk:.2f} ({lv}) 目标 {len(res.scene.objects)}", end="", flush=True)
        else:
            print(f"\r[{100}%] 完成                      ", flush=True)
        if args.preview and res is not None:
            cv2.imshow("风险预警预览", res.annotated)
            if cv2.waitKey(1) & 0xFF == 27:
                raise KeyboardInterrupt

    t0 = time.time()
    report = engine.process_video(args.input, args.output, max_frames=args.max_frames,
                                  save=not args.no_save, progress=progress,
                                  beep=args.beep, events_csv=args.csv)
    if not args.no_save:
        print(f"\n标注视频: {args.output}")
    print(json.dumps(report, ensure_ascii=False, indent=1)[:2400])
    print(f"耗时 {time.time() - t0:.1f}s, 共 {report['meta']['frames']} 帧")
    n_danger = report["levels"].get("DANGER", 0)
    n_cau = report["levels"].get("CAUTION", 0)
    print(f"风险分布: DANGER={n_danger}帧, CAUTION={n_cau}帧, 预警事件 {len(report['events'])} 次")
    if report.get("top_danger"):
        td = report["top_danger"]
        print(f"最高风险目标: {td['label']} risk={td['risk']} ttc={td['ttc']}s @t={td['t']}s")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已中断")
        sys.exit(1)

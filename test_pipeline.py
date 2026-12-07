import json, sys
import cv2

sys.argv = ["make_sample.py", "--out", "samples/demo_road.mp4", "--seconds", "24"]
from make_sample import main as gen
try:
    gen()
except SystemExit:
    pass

from engine import AnalysisEngine

eng = AnalysisEngine(backend=None, logger=lambda m: print("[ENG]", m))
rep = eng.process_video("samples/demo_road.mp4", "samples/demo_road_annotated.mp4",
                        max_frames=720, save=True)
print("REPORT", json.dumps(rep, ensure_ascii=False)[:1400])
tl = rep["timeline"]
step = max(len(tl) // 12, 1)
print("TL", json.dumps(tl[::step], ensure_ascii=False))

cap = cv2.VideoCapture("samples/demo_road_annotated.mp4")
for fidx in (120, 240, 360, 420, 480, 570, 660):
    cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
    ok, f = cap.read()
    if ok:
        cv2.imwrite(f"samples/frame_{fidx}.png", f)
cap.release()
print("TEST_DONE")

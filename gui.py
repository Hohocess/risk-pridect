"""可视化回放窗口: 导入视频 -> 检测叠加目标框 + 实景风险提示 -> 播放/进度/导出。
用法: python gui.py   (也可 python gui.py --video path.mp4 直接打开)
"""
import argparse
import os
import sys
import queue
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "py_deps"))
import threading
import time

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from engine import AnalysisEngine
from config import COLORS, LEVEL_ORDER

try:
    import winsound
    _HAS_WINSOUND = True
except Exception:
    _HAS_WINSOUND = False

MAX_CANVAS = (1100, 640)


class RiskPlayer(tk.Tk):
    def __init__(self, video=None):
        super().__init__()
        self.title("行驶接近风险预警系统 - 离线回放 (DRIVESAFE v1.0)")
        self.geometry("1560x840")
        self.configure(bg="#1e1f24")

        self.src = None
        self.fps = 25.0
        self.total_frames = 0
        self.speed = 1.0
        self.video_w = self.video_h = 0
        self._worker = None
        self._stop = threading.Event()
        self._queue = queue.Queue(maxsize=8)
        self._playing = False
        self._exporting = False
        self._photo = None
        self._last_level = "LOW"
        self._backend_name = "?"
        self._disp_scale = 1.0
        self._scale_sync = False   # 程序内更新进度条时屏蔽 seek 回调

        # ---- 引擎(后端懒加载, 启动时探测) ----
        self._engine_lock = threading.Lock()
        self.engine = None
        try:
            self.engine = AnalysisEngine(logger=self._log)
            self._backend_name = self.engine.detector.name
        except Exception as e:
            self._log(f"检测后端初始化失败: {e}")

        self._build_ui()
        self._log(f"检测后端: {self.engine.detector.name if self.engine else '无'}")
        if video:
            self.after(300, lambda: self.load_video(video))
        elif os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples", "kitti.mp4")):
            self.after(300, lambda: self.load_video(os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples", "kitti.mp4")))

    # ------------------------------------------------------------- UI
    def _build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        top = tk.Frame(self, bg="#26282f", height=44)
        top.grid(row=0, column=0, sticky="ew")
        for c in range(12):
            top.columnconfigure(c, weight=1)

        def btn(text, cmd, col):
            b = tk.Button(top, text=text, command=cmd, bg="#3a3d46", fg="white",
                          activebackground="#4a4e58", relief="flat", padx=10, pady=4,
                          font=("Microsoft YaHei UI", 10))
            b.grid(row=0, column=col, padx=4, pady=6, sticky="ew")
            return b

        btn("导入视频", self.pick_video, 0)
        btn("生成演示视频", self.make_sample, 1)
        self.btn_play = btn("播放", self.toggle_play, 2)
        btn("停止", self.stop_play, 3)
        self.btn_export = btn("导出标注视频", self.export_video, 4)
        btn("退出", self.destroy, 11)

        self.lbl_title = tk.Label(top, text="未加载视频", bg="#26282f", fg="#cfd3dc",
                                  font=("Microsoft YaHei UI", 10))
        self.lbl_title.grid(row=0, column=5, columnspan=6, sticky="ew", padx=10)

        main = tk.Frame(self, bg="#1e1f24")
        main.grid(row=1, column=0, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)

        # 播放画布
        left = tk.Frame(main, bg="#141519")
        left.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        left.columnconfigure(0, weight=1); left.rowconfigure(0, weight=1)
        self.canvas = tk.Label(left, bg="#0d0e10", text="请在左上角导入或生成演示视频",
                               fg="#8a8f9a", font=("Microsoft YaHei UI", 14))
        self.canvas.grid(row=0, column=0, sticky="nsew")

        # 控制条
        ctl = tk.Frame(self, bg="#26282f")
        ctl.grid(row=2, column=0, sticky="ew")
        # 注意: 不绑定 command。tk.Scale 会在 set() 时也回调 command,
        # 导致播放中每帧都触发一次 seek -> 重启播放线程、清空跟踪(速度断续)。
        # 只监听鼠标释放, 程序内 set() 永远不触发 seek。
        self.scale = tk.Scale(ctl, from_=0, to=1, orient="horizontal", bg="#26282f",
                              fg="white", highlightthickness=0)
        self.scale.pack(side="left", fill="x", expand=True, padx=8, pady=4)
        self.scale.bind("<ButtonRelease-1>", self._on_scale_release)
        self.lbl_time = tk.Label(ctl, text="0.0s / 0.0s", bg="#26282f", fg="#cfd3dc",
                                 font=("Microsoft YaHei UI", 9))
        self.lbl_time.pack(side="left", padx=6)
        self.speed_var = tk.StringVar(value="1.0x")
        cb = ttk.Combobox(ctl, textvariable=self.speed_var, values=["0.5x", "1.0x", "2.0x", "4.0x"],
                          width=5, state="readonly")
        cb.bind("<<ComboboxSelected>>", lambda e: setattr(self, "speed", float(self.speed_var.get()[:-1])))
        cb.pack(side="left", padx=6)

        # 右侧风险面板
        right = tk.Frame(main, bg="#1e1f24", width=330)
        right.grid(row=0, column=1, sticky="ns", padx=(0, 8), pady=8)
        right.columnconfigure(0, weight=1)

        tk.Label(right, text="场景风险", bg="#1e1f24", fg="#cfd3dc",
                 font=("Microsoft YaHei UI", 11, "bold")).grid(row=0, column=0, sticky="w", pady=(4, 2))
        self.risk_lbl = tk.Label(right, text="LOW  0.00", bg="#20241f", fg="#3cc43c",
                                 font=("Consolas", 20, "bold"), anchor="center")
        self.risk_lbl.grid(row=1, column=0, sticky="ew", pady=2)
        self.risk_bar = tk.Canvas(right, bg="#181a1f", height=18, highlightthickness=0)
        self.risk_bar.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        self.risk_bar.bind("<Configure>", lambda e: self._draw_risk(0.0, "LOW"))

        tk.Label(right, text="当前目标", bg="#1e1f24", fg="#cfd3dc",
                 font=("Microsoft YaHei UI", 11, "bold")).grid(row=3, column=0, sticky="w")
        cols = ("label", "ttc", "risk", "zone", "level")
        self.tree = ttk.Treeview(right, columns=cols, show="headings", height=8)
        heads = {"label": ("目标", 90), "ttc": ("TTC/s", 60), "risk": ("风险", 55),
                 "zone": ("区域", 70), "level": ("级别", 70)}
        for c in cols:
            self.tree.heading(c, text=heads[c][0])
            self.tree.column(c, width=heads[c][1], anchor="center")
        self.tree.grid(row=4, column=0, sticky="ew", pady=2)

        tk.Label(right, text="预警事件", bg="#1e1f24", fg="#cfd3dc",
                 font=("Microsoft YaHei UI", 11, "bold")).grid(row=5, column=0, sticky="w", pady=(8, 2))
        self.events = tk.Text(right, height=9, bg="#141519", fg="#e8e8e8",
                              font=("Microsoft YaHei UI", 9), state="disabled")
        self.events.grid(row=6, column=0, sticky="ew")

        self.lbl_status = tk.Label(right, text="就绪", bg="#1e1f24", fg="#8a8f9a",
                                   font=("Microsoft YaHei UI", 9), anchor="w")
        self.lbl_status.grid(row=7, column=0, sticky="ew", pady=(6, 0))

        self.after(15, self._tick)

    # ------------------------------------------------------------- 工具
    def _log(self, msg):
        if getattr(self, "lbl_status", None) is not None:
            self.lbl_status.config(text=str(msg)[:70])
        try:
            print(str(msg)[:200])
        except Exception:
            pass

    def _draw_risk(self, risk, level):
        c = self.risk_bar
        c.delete("all")
        w = c.winfo_width() or 300
        c.create_rectangle(2, 2, w - 2, 16, fill="#24262c", outline="")
        fill = int(risk * (w - 6))
        b, g, r = COLORS.get(level, (60, 200, 60))
        col = "#%02x%02x%02x" % (r, g, b)
        if fill > 0:
            c.create_rectangle(3, 3, 3 + fill, 15, fill=col, outline="")
        self.risk_lbl.config(text=f"{level}  {risk:.2f}",
                             fg=col, bg="#20241f" if level == "LOW" else "#2a211f")

    def _push_event(self, level, t_s, top=None):
        color = "red" if level == "DANGER" else "#ff8c00"
        info = ""
        if top is not None:
            ttc = f"{top.ttc:.1f}s" if top.ttc != float("inf") else "-"
            info = f" [{top.label} TTC {ttc}]"
        line = f"[{t_s:6.1f}s] {level} 场景风险{info}\n"
        self.events.config(state="normal")
        self.events.insert("end", line)
        self.events.see("end")
        self.events.config(state="disabled")
        if _HAS_WINSOUND and level == "DANGER":
            winsound.Beep(880, 160)

    # ------------------------------------------------------------- 视频加载/播放
    def pick_video(self):
        path = filedialog.askopenfilename(
            title="选择前视行车视频", filetypes=[("视频文件", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                                         ("所有文件", "*.*")])
        if path:
            self.load_video(path)

    def load_video(self, path):
        self.stop_play()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            messagebox.showerror("错误", f"无法打开视频:\n{path}")
            return
        self.src = path
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        self.scale.config(to=max(1, self.total_frames - 1))
        self.lbl_title.config(text=f"{os.path.basename(path)}  ({self.video_w}x{self.video_h}, {self.fps:.0f}fps, {self.total_frames} 帧)")
        self._log(f"已载入 {os.path.basename(path)}")
        self.events.config(state="normal"); self.events.delete("1.0", "end"); self.events.config(state="disabled")
        self.start_play(0)

    def make_sample(self):
        kitti = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples", "kitti.mp4")
        if os.path.exists(kitti):
            self.load_video(kitti)
            return
        self._log("正在生成演示视频...")
        def job():
            from make_sample import main as gen
            import sys
            sys.argv = ["make_sample.py", "--out", "samples/demo_road.mp4"]
            try:
                gen()
            except SystemExit:
                pass
            self.after(0, lambda: self.load_video("samples/demo_road.mp4") if os.path.exists("samples/demo_road.mp4") else None)
        threading.Thread(target=job, daemon=True).start()

    def toggle_play(self):
        if self._worker and self._worker.is_alive():
            self.stop_play()
        else:
            pos = int(self.scale.get())
            self.start_play(pos)

    def start_play(self, start_frame=0):
        if not self.src:
            return
        if self.engine is None:
            messagebox.showerror("错误", "检测后端初始化失败")
            return
        # 先彻底停掉旧线程再重置引擎: 否则旧线程会继续往新队列写帧,
        # 同一帧被重复处理、跟踪状态被反复清空(表现为速度断断续续/画面重复)。
        self.stop_play()
        stop_ev = threading.Event()
        self._stop = stop_ev
        with self._engine_lock:
            self.engine.reset()
        self._queue = queue.Queue(maxsize=8)
        self._playing = True
        self.btn_play.config(text="暂停")
        self._worker = threading.Thread(target=self._produce,
                                        args=(int(start_frame), stop_ev), daemon=True)
        self._worker.start()

    def _produce(self, start_frame, stop_ev):
        cap = cv2.VideoCapture(self.src)
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        idx = start_frame
        t0 = time.time()
        while not stop_ev.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            t_s = idx / self.fps
            try:
                with self._engine_lock:
                    res = self.engine.process_frame(frame, t_s, self.fps)
            except Exception as e:
                self._queue.put(("error", str(e)))
                break
            # 队列满时阻塞等待, 不丢帧：宁可慢放也要逐帧连续显示
            while not stop_ev.is_set():
                try:
                    self._queue.put((idx, t_s, res), timeout=0.5)
                    break
                except queue.Full:
                    continue
            idx += 1
            # 处理能跟上实时时才按实时节奏限流；落后则自然慢放, 不抽帧
            target = t0 + (idx - start_frame) / self.fps
            delay = target - time.time()
            if delay > 0:
                time.sleep(min(delay, 0.1))
        cap.release()
        if not stop_ev.is_set():
            # 只有自然播放到结尾才发结束信号, 避免被停掉的旧线程误停新一轮播放
            try:
                self._queue.put(("end", None, None), timeout=1.0)
            except queue.Full:
                pass

    def stop_play(self):
        self._stop.set()
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=2.0)
        self._playing = False
        self.btn_play.config(text="播放")

    def _on_scale_release(self, event=None):
        # 仅在用户拖动/点击进度条松手时定位, 播放中的进度更新不会走到这里
        if not (self._playing and self.src):
            return
        idx = int(float(self.scale.get()))
        self.start_play(max(0, min(max(0, self.total_frames - 1), idx)))

    def _tick(self):
        """每个 tick 只取一帧显示：不跳帧, 保证画面和速度连续。"""
        try:
            item = self._queue.get_nowait()
        except queue.Empty:
            item = None
        if item is not None:
            if item[0] == "end":
                self._playing = False
                self.btn_play.config(text="播放")
                self._log("播放结束")
                item = None
            elif item[0] == "error":
                self._playing = False
                self.btn_play.config(text="播放")
                self._log(f"错误: {item[1]}")
                item = None
            elif self._playing:
                self._show(item)
        # 按视频帧率节奏刷新; 队列有积压时适度追赶(仍逐帧显示)
        interval = 15
        if self._playing and self.fps:
            interval = max(10, min(60, int(1000.0 / self.fps)))
        if self._playing and self._queue.qsize() > 5:
            interval = max(8, interval // 2)
        self.after(interval, self._tick)

    def _show(self, item):
        idx, t_s, res = item
        scale = max(1.0, min(MAX_CANVAS[0] / max(self.video_w, 1), MAX_CANVAS[1] / max(self.video_h, 1)))
        img = res.annotated
        if scale < 1.0:
            img = cv2.resize(img, (int(self.video_w * scale), int(self.video_h * scale)),
                             interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        from PIL import ImageTk, Image
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.config(image=self._photo)
        self._scale_sync = True
        try:
            self.scale.set(idx)
        finally:
            self._scale_sync = False
        self.lbl_time.config(text=f"{t_s:.1f}s / {self.total_frames / self.fps:.1f}s")
        scene = res.scene
        self._draw_risk(scene.risk, scene.level)
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        for o in scene.objects[:12]:
            ttc = f"{o.ttc:.1f}" if o.ttc != float("inf") else "-"
            self.tree.insert("", "end", values=(o.label, ttc, f"{o.risk:.2f}", o.zone, o.level))
        if LEVEL_ORDER.index(scene.level) > LEVEL_ORDER.index(self._last_level):
            self._push_event(scene.level, t_s, scene.top)
        self._last_level = scene.level

    # ------------------------------------------------------------- 导出
    def export_video(self):
        if not self.src or self._exporting:
            return
        if self.engine is None:
            messagebox.showerror("错误", "检测后端不可用")
            return
        dst = filedialog.asksaveasfilename(defaultextension=".mp4", initialfile="annotated.mp4",
                                           filetypes=[("MP4", "*.mp4"), ("AVI", "*.avi")])
        if not dst:
            return
        self._exporting = True
        self.btn_export.config(state="disabled", text="导出中...")
        def job():
            try:
                e2 = AnalysisEngine(backend=None, logger=self._log)
                def prog(i, total, res):
                    self._log(f"导出 {i}/{total} ({int(i * 100 / total if total else 0)}%)")
                rep = e2.process_video(self.src, dst, progress=prog, beep=False)
                self.after(0, lambda: self._export_done(dst, rep))
            except Exception as ex:
                self.after(0, lambda: self._export_done(None, ex))
        threading.Thread(target=job, daemon=True).start()

    def _export_done(self, dst, rep):
        self._exporting = False
        self.btn_export.config(state="normal", text="导出标注视频")
        if isinstance(rep, Exception):
            messagebox.showerror("导出失败", str(rep))
        else:
            msg = (f"导出完成: {dst}\n"
                   f"帧数 {rep['meta']['frames']}, 耗时 {rep['elapsed_s']}s\n"
                   f"DANGER {rep['levels'].get('DANGER', 0)} 帧, "
                   f"CAUTION {rep['levels'].get('CAUTION', 0)} 帧, "
                   f"预警事件 {len(rep['events'])} 次")
            messagebox.showinfo("导出完成", msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None, help="启动时直接打开的视频")
    args = ap.parse_args()
    app = RiskPlayer(video=args.video)
    app.mainloop()


if __name__ == "__main__":
    main()

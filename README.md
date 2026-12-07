# 行驶接近风险预警系统 (DRIVESAFE)

面向前视行车视频的**离线回放风险预警系统**：自动识别车辆、行人等目标，利用目标在画面中的**位置**、**目标框大小及其连续变化**生成接近风险提示，支持导入视频并实时叠加目标框与预警信息。

## 功能

- **目标识别**：车辆 / 行人 / 骑行者(自行车、摩托车)。
- **接近风险评估**：
  - 目标框尺寸连续变化 → 估计接近速率与 **TTC(碰撞时间)**；
  - 画面位置 → 车道区域(正前方 / 左前 / 右前 / 侧面远处)；
  - 目标类型加权(行人、骑行者权重更高)。
- **四级风险提示**：`LOW`(绿) / `ATTENTION`(黄) / `CAUTION`(橙) / `DANGER`(红)，DANGER 红色闪烁横幅 + 提示音。
- **可视化窗口**：播放/暂停/进度拖动/倍速、目标列表、场景风险仪表、预警事件日志、一键导出标注视频。
- **命令行批处理**：整视频分析，输出标注视频 + JSON 报告 + CSV 事件。

## 快速开始

### GUI 可视化窗口(推荐)

    python gui.py                # 打开窗口
    python gui.py --video a.mp4  # 直接打开视频

启动后会打开内置真实行车演示 samples/kitti.mp4，可直接播放查看目标框与风险提示；点 **导入视频** 可导入任意前视行车录像；**生成演示视频** 在缺少内置素材时生成合成道路视频；**导出标注视频** 可输出叠加目标框后的 mp4。

- 另有网页版分析台 risk_web.html(双击用浏览器打开, 离线可用): 中间视频回放、右侧支持「导入视频」(右上角按钮, 用本地视频替换播放内容; 文件名与 _annotated_report.json 对应的源视频同名时才显示风险曲线)、图片选择(预设帧/导入图片/当前帧截图)与风险-时间曲线, 点击/拖动曲线可定位视频到对应时刻。

### 命令行

    python main.py -i 输入视频.mp4 -o 输出.mp4 --csv 事件.csv
    # 可选: --backend ultralytics|onnx|hog   --max-frames 600   --beep  --preview

### 生成合成演示视频

    python make_sample.py --out samples/demo_road.mp4 --seconds 24

## 依赖

Python >= 3.10。核心依赖：

    pip install opencv-python numpy pillow
    pip install ultralytics    # 高质量检测(推荐；首次运行自动下载 yolov8n.pt)

- 检测后端自动选择：ultralytics(YOLOv8n，推荐) → onnx(需 model/yolov8n.onnx) → hog(OpenCV HOG 行人 + 背景差分车辆启发式，完全离线可运行)。
- 权重文件 yolov8n.pt 放在程序目录即可；国内网络可为 pip 加 --index-url https://pypi.tuna.tsinghua.edu.cn/simple。
- 本目录已内置 `py_deps/`(解包自 ultralytics 发行 wheel)，脚本启动时自动加入搜索路径，可完全离线运行。

## 风险模型

    ln(目标框等效尺寸) 的时间斜率 slope = d(ln s)/dt
    接近: slope > 阈值  =>  TTC = 1 / slope
    TTC -> 风险分: ttc<=0.8s -> 1.0;  ttc>=3.5s -> 0; 其间线性
    位置分区: 正前方(居中且靠近画面下方) lane=1.0; 左/右前 lane=0.75; 其余 lane=0.35
    目标风险 = (0.66 * 速度风险 + 0.34 * 车道分值) * 类型权重
    场景风险 = 各目标风险最大值(EMA 平滑)，按阈值分级
    分级阈值: ATTENTION>=0.45, CAUTION>=0.65, DANGER>=0.85

静止目标退化为“贴近度”风险(框底贴近画面底部、相对面积大)；远离目标风险显著压低。

## 目录结构

    config.py        配置(检测/跟踪/风险参数, 分级阈值)
    detector.py      检测后端: ultralytics / ONNX YOLOv8n / HOG+背景差分
    tracker.py       IoU 多目标跟踪, 保存目标尺寸-位置连续历史
    risk.py          接近风险评估引擎
    overlay.py       画面叠加(目标框/标签/风险条/预警横幅, 中文渲染)
    engine.py        检测->跟踪->评估->叠加流水线, 视频导出与报告
    main.py          命令行入口
    gui.py           可视化回放窗口
    make_sample.py   合成演示视频生成器
    test_pipeline.py 端到端自测脚本

## 输出

- 标注视频: xxx_annotated.mp4
- 分析报告: xxx_report.json(帧级风险时间线、预警事件、最高风险目标)
- 事件 CSV(可选)

## 已知限制

- hog 兜底后端主要靠运动与轮廓启发式，准确性低于 YOLO，建议安装 ultralytics。
- 目标框连续变化依赖跟踪稳定性，快速抖动/遮挡时 TTC 估计会暂时失效(自动回退到贴近度)。
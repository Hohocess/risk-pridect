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

- 另有网页版分析台 risk_web.html: 内嵌学习型模型对 kitti 演示视频的报告(标题栏显示「模型 学习」), 中间视频回放、右侧支持「导入视频」、图片选择(预设帧/导入图片/当前帧截图)与风险-时间曲线, 点击/拖动曲线可定位视频到对应时刻。
- 网页版对导入视频做真实分析(不只是回放): 先启动本地服务 `python web_server.py`(默认 http://127.0.0.1:8010/, 也可 `run_web.bat`), 浏览器打开该地址后点「导入视频」——页面把视频上传给服务, 服务用 YOLOv8n 逐帧检测/跟踪并计算接近风险, 导出带目标框与风险标注的 mp4 和 JSON 报告, 进度条显示 已处理帧/总帧数, 完成后自动换成标注视频、重绘风险-时间曲线与预警事件列表; 「⚙ 分析/重标注」可对同一视频重新分析。若直接双击以 file:// 打开, 浏览器禁止跨源上传, 只能回放原始画面(页面会提示)。换视频时右侧曲线/事件列表会先整块清空, 分析完成后再重建, 不会残留上一段视频的数据点; 视频过短(时间线采样点不足 2 个)时曲线区给出文字提示, 不画孤点。服务默认只监听本机; 需要局域网/他机访问时用 `python web_server.py --host 0.0.0.0 --port 8010`(run_web.bat 已默认如此), 并在防火墙放行 TCP 8010(管理员执行: netsh advfirewall firewall add rule name="DriveSafe Web 8010" dir=in action=allow protocol=TCP localport=8010)。
- 分析产物保存在 samples/web_out/<任务id>/(input 原视频 + annotated.mp4 + annotated_report.json), 服务只监听 127.0.0.1, 单线程排队处理。

### 命令行

    python main.py -i 输入视频.mp4 -o 输出.mp4 --csv 事件.csv
    # 可选: --backend ultralytics|onnx|hog   --max-frames 600   --beep  --preview
    # 仓库内已附学习型演示产物: samples/kitti_learned_annotated.mp4 + 同名 _report.json + _events.csv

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

**速度连续性与平滑**：速度不再用相邻两三帧求差分，而是在最近 0.6s 的跟踪历史上做加权线性回归(越新权重越大)，再按 0.35s 时间常数做 EMA 平滑；若某帧漏检(目标框暂时丢失)，该目标继续沿用上一帧的平滑速度与风险(最多 0.5s，画面标签标注「保持」)，跟踪器也会把这类目标保留在结果里。因此逐帧速度、TTC 与风险是连续变化的，不会一帧有一帧没有。参数见 `config.py` 的 `MOTION_SMOOTH`。

### 学习型风险参数(可选)

存在 `risk_params.json` 时，引擎改用学习型模型评分(叠加画面中会显示「模型 学习」)：

- **区域网格**：6x8 网格覆盖画面，网格权重 W_reg 反映以自身为参考系各区域的风险贡献；
- **运动状态**：由目标框大小(ln 尺寸)拟合速度/加速度，外推未来 1s 位置；
- **时间加权**：过去/当前/未来三时点的区域风险按 w_time 加权；
- **已训练结果**：Nexar FULL 997 视频特征训练(保留集 156, Youden 校准 TPR=0.60/FPR=0.22, val_auc=0.74)；最终风险取 学习型 与 启发式近碰 的 max 融合，保证近距离接近仍触发 CAUTION/DANGER；
- **类别权重**：pedestrian/cyclist/vehicle/unknown 四类独立权重；
- **训练**：`python nexar_feat.py --split train`(先提取特征) → `python train_risk_net.py`，以视频级异常标签(target)为监督做反向传播，输出 `risk_params.json` + `risk_params_report.md`(参数确认报告)。

训练脚本默认从 `F:/nexar-full` 读取 Nexar FULL 数据集(与您既有的 mmaction2 异常预期项目共用同一数据集)。

## 目录结构

    # 核心流水线
    config.py        配置(检测/跟踪/风险参数, 分级阈值, MOTION_SMOOTH)
    detector.py      检测后端: ultralytics / ONNX YOLOv8n / HOG+背景差分
    tracker.py       IoU 多目标跟踪, 保存目标尺寸-位置连续历史(含漏检保持)
    risk.py          接近风险评估引擎(启发式 + 学习型 max 融合)
    risk_learned.py  学习型风险评分器(载入 risk_params.json)
    overlay.py       画面叠加(目标框/标签/风险条/预警横幅, 中文渲染)
    engine.py        检测->跟踪->评估->叠加流水线, 视频导出与报告
    main.py          命令行入口
    gui.py           桌面可视化窗口(Tkinter)

    # 网页版
    risk_web.html    网页分析台(内置演示报告; 导入视频会提交给本地服务分析)
    web_server.py    本地分析服务(检测 + 风险标注 + 报告, 供网页导入视频使用)

    # 训练与自测
    nexar_feat.py     Nexar FULL 特征提取(目标轨迹样本)
    train_risk_net.py 反向传播训练风险参数 -> risk_params.json
    risk_params.json / risk_params_report.md   训练产物与参数确认报告
    risk_train_curve.json / risk_train_report.json  训练曲线与统计
    make_sample.py    合成演示视频生成器
    test_pipeline.py  端到端自测脚本
    make_ppt_assets.py 演示 PPT 素材(关键帧/特征图/热力图/曲线/流程图)
    build_ppt.py      演示 PPT 生成器(代码片段 + 输出图 + 入场动画)

    # 启动脚本
    run_gui.bat / run_cli.bat / run_web.bat

    # 目录
    samples/      演示视频与标注结果(kitti.mp4、*_annotated.mp4、报告/截图)
    model/        ONNX 模型目录(可选, 当前用 yolov8n.pt)
    py_deps/      离线依赖(解包的 ultralytics 等 wheel, 启动时自动加入 sys.path)
    nexar_feat/   Nexar 特征缓存(训练用, 已被 .gitignore 忽略)
    assets/ppt/   演示素材与成品 PPT(drive_risk_demo.pptx, 20 页)
    tools/        辅助与一次性脚本(环境诊断、报告生成、OCR、截图校验等, 不参与运行)
    archive/      其他实验材料归档(机器学习课程实验与报告 PDF 等, 不参与运行)

## 输出

- 标注视频: xxx_annotated.mp4
- 分析报告: xxx_report.json(帧级风险时间线、预警事件、最高风险目标)
- 事件 CSV(可选)

## 演示 PPT

- 成品: `assets/ppt/drive_risk_demo.pptx`(20 页, 16:9 深色主题)。每页元素按 0.35s 间隔、0.4s 淡入级联, 切页为淡入淡出。
- 主线: 需求→文件映射 / 系统架构 / 检测·跟踪·学习型评分·渲染四段关键代码(带注释)配原图、检测图、特征图、风险热力图、成品帧 / 6×8 区域权重 / 训练曲线与参数确认 / 学习型与启发式融合 / 风险-时间曲线 / GUI 与网页端 / 内嵌演示视频 / 技术与参考文件清单。
- 重新生成: 先 `python make_ppt_assets.py` 出图, 再 `python build_ppt.py` 生成并写入动画。
- 注: 本项目为单目前视, 不含 LSS/LiDAR 深度模块; "特征图"取 YOLOv8n 主干 P3/P4/P5 通道均值与 6×8 区域权重, 课件中已注明。

## 已知限制

- hog 兜底后端主要靠运动与轮廓启发式，准确性低于 YOLO，建议安装 ultralytics。
- 目标框连续变化依赖跟踪稳定性，快速抖动/遮挡时 TTC 估计会暂时失效(自动回退到贴近度)。
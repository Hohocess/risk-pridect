# 行驶接近风险预警系统 (DRIVESAFE)

面向前视行车视频的**离线回放风险预警系统**：自动识别车辆、行人、骑行者等目标，利用目标在画面中的**位置**、**目标框大小及其连续变化**估计接近速率与碰撞时间(TTC)，生成四级风险提示并叠加到视频画面上。系统同时内置**启发式规则模型**与**在 Nexar FULL 真实事故数据集上训练的学习型风险模型**，两种模型按 max 融合，兼顾可解释的规则逻辑与数据驱动的泛化能力。

## 功能特性

- **目标识别**：车辆 / 行人 / 骑行者(自行车、摩托车)，由检测后端自动识别并持续跟踪。
- **接近风险评估**：
  - 目标框尺寸连续变化 → 估计接近速率与 **TTC(碰撞时间)**；
  - 画面位置 → 车道区域分区(正前方 / 左前 / 右前 / 侧面远处)，分区加权；
  - 目标类型加权(行人、骑行者权重更高)；
  - 运动状态平滑(加权回归 + EMA)，逐帧连续无跳变，漏检时保持上一帧速度与风险(最多 0.5s)。
- **四级风险提示**：LOW(绿) / ATTENTION(黄) / CAUTION(橙) / DANGER(红)，DANGER 红色闪烁横幅 + 提示音。
- **学习型风险模型(可选)**：6×8 区域网格权重 + 运动状态(尺寸→速度/加速度→外推未来 1s 位置) + 过去/当前/未来时间加权，在 Nexar FULL 事故数据上训练，与启发式近碰风险 max 融合。
- **三种交互形态**：
  - GUI 桌面窗口(播放/暂停/进度/倍速、目标列表、风险仪表、事件日志、导出标注视频)；
  - 网页分析台(risk_web.html + web_server.py，浏览器实时分析导入视频、风险-时间曲线、标注视频导出)；
  - 命令行批处理(整视频分析 → 标注视频 + JSON 报告 + CSV 事件)。
- **离线可用**：内置 py_deps/ 离线依赖(ultralytics 等 wheel 解包)，无网络也能运行；无 GPU 也可用 CPU 推理。

## 系统架构

```
输入视频/图片
   │
   ▼
detector.py ──► 目标检测(YOLOv8n / ONNX / HOG+背景差分, 按可用性自动选)
   │
   ▼
tracker.py ───► IoU 多目标跟踪(保存尺寸-位置连续历史, 漏检保持 ≤0.5s)
   │
   ▼
risk.py ──────► 接近风险评估(启发式: ln尺寸斜率→TTC→风险分)
   │              risk_learned.py(若存在 risk_params.json: 学习型区域网格+运动外推评分)
   │              final = max(启发式近碰, 学习型)  → 四级分级
   ▼
overlay.py ───► 画面叠加(目标框/类别/风险条/预警横幅, 中文渲染)
   │
   ▼
engine.py ────► 输出 标注视频(annotated.mp4) + 分析报告(JSON) + 事件表(CSV)
```

- **入口**：gui.py(桌面窗口) / web_server.py + risk_web.html(网页) / main.py(命令行)。三者共用同一套 detector→tracker→risk→overlay 流水线(engine.py)。
- **配置**：所有检测/跟踪/风险/分级参数集中在 config.py，修改后所有入口即时生效。

## 快速开始

环境：Python ≥ 3.10。

    pip install opencv-python numpy pillow
    pip install ultralytics    # 高质量检测(推荐; 首次运行自动下载 yolov8n.pt)

仓库已内置 py_deps/(离线的 ultralytics 等依赖)，脚本启动时自动把 py_deps/ 加入搜索路径，**无网络 / 未安装 ultralytics 也能运行**(自动回退到 ONNX 或 HOG 后端)。

### GUI 可视化窗口(推荐)

    python gui.py                # 打开窗口
    python gui.py --video a.mp4  # 直接打开视频

启动后自动加载内置真实行车演示 samples/kitti.mp4，可直接播放查看目标框与风险提示；「导入视频」可导入任意前视行车录像；「生成演示视频」在缺少内置素材时合成道路视频；「导出标注视频」输出叠加目标框后的 mp4。

### 网页版分析台

    python web_server.py              # 默认 http://127.0.0.1:8010/
    # 或双击 run_web.bat

浏览器打开后：
- 页面内嵌 kitti.mp4 的学习型模型演示报告(标题栏「模型 学习」)；
- 中间视频回放；右侧支持 **导入视频**、图片选择(预设帧/导入图片/当前帧截图)与 **风险-时间曲线**；点击/拖动曲线可把视频定位到对应时刻；
- 「导入视频」会把视频**上传给本地服务做真实分析**(YOLOv8n 逐帧检测/跟踪 + 风险计算)，进度条显示已处理帧/总帧数，完成后自动切换为标注视频、重绘风险-时间曲线与预警事件列表；「⚙ 分析/重标注」可对同一视频重新分析；
- 换视频时右侧曲线/事件列表会先整体清空、分析完成后再重建，不会残留上一段视频的数据点(任务序列号防止旧结果回填)；时间线采样点不足 2 个时不画孤点并给出文字提示。

注意事项：
- 请通过 http://127.0.0.1:8010/ 访问；若直接双击以 file:// 打开，浏览器禁止跨源上传，只能回放原始画面(页面会提示)。
- 服务默认只监听本机；需要局域网/他机访问时：python web_server.py --host 0.0.0.0 --port 8010(run_web.bat 已默认如此)，并放行防火墙：

      netsh advfirewall firewall add rule name="DriveSafe Web 8010" dir=in action=allow protocol=TCP localport=8010

- 产物保存于 samples/web_out/<任务id>/(input 原视频 + annotated.mp4 + annotated_report.json)；服务单线程排队处理。

### 命令行批处理

    python main.py -i 输入视频.mp4 -o 输出.mp4 --csv 事件.csv
    # 可选: --backend ultralytics|onnx|hog    --max-frames 600    --beep  --preview

- 仓库已附学习型模型演示产物：samples/kitti_learned_annotated.mp4 + 同名 _report.json + _events.csv。

### 生成合成演示视频

    python make_sample.py --out samples/demo_road.mp4 --seconds 24

## 风险模型

### 启发式规则模型(默认)

对每个被跟踪目标：

    ln(目标框等效尺寸) 的时间斜率 slope = d(ln s)/dt     ← 框连续变大 = 接近
    接近: slope > 阈值  ⇒  TTC = 1 / slope
    TTC → 速度风险分: ttc≤0.8s → 1.0;  ttc≥3.5s → 0; 其间线性
    位置分区: 正前方(居中且靠近画面下方) lane=1.0; 左/右前 lane=0.75; 其余 lane=0.35
    目标风险 = (0.66 × 速度风险 + 0.34 × 车道分值) × 类型权重
        类型权重: pedestrian 1.25 / cyclist 1.2 / vehicle 1.0
    场景风险 = 各目标风险最大值(EMA 平滑)，按阈值分级
    分级阈值: ATTENTION ≥ 0.45, CAUTION ≥ 0.65, DANGER ≥ 0.85

- 静止目标退化为「贴近度」风险(框底贴近画面底部、相对面积大)；远离目标风险显著压低。
- **速度平滑**：速度不直接用相邻帧差分，而是在最近 0.6s 跟踪历史上做加权线性回归(越新权重越大) + 0.35s 时间常数 EMA；某帧漏检时沿用上一帧平滑速度与风险(最多 0.5s，画面标签标注「保持」)。因此逐帧速度、TTC、风险连续变化，不会一帧有一帧没有。参数见 config.py 的 MOTION_SMOOTH。

### 学习型风险参数(可选)

存在 risk_params.json 时自动启用，叠加画面显示「模型 学习」，最终风险 = max(学习型评分, 启发式近碰风险)：

- **区域网格**：6×8 网格覆盖画面，网格权重 W_reg 反映以自车为参考系各区域的风险贡献；
- **运动状态**：由目标框大小(ln 尺寸)拟合速度/加速度，外推未来 1s 位置(r_past/r_cur/r_fut 等 14 维特征)；
- **时间加权**：过去/当前/未来三时点的区域风险按 w_time 加权(w_cls 按类别、未知类单独权重)；
- **训练成绩**(Nexar FULL 997 视频特征训练，保留集 156)：Youden 校准 TPR=0.60 / FPR=0.22，val_auc=0.74；
- **融合策略**：max 融合保证近距离真实接近仍触发 CAUTION/DANGER，不被学习模型稀释。

重新训练：

    python nexar_feat.py --split train   # 第一步: 提取 Nexar FULL 特征(14 维目标轨迹样本)
    python train_risk_net.py             # 第二步: 反向传播训练 → risk_params.json + risk_params_report.md

训练脚本默认从 F:/nexar-full 读取 Nexar FULL 数据集(与 mmaction2 异常预期项目共用同一数据集)；训练曲线与统计见 risk_train_curve.json / risk_train_report.json。

## 目录结构

    # 核心流水线
    config.py           配置(检测/跟踪/风险参数、分级阈值、MOTION_SMOOTH)
    detector.py         检测后端: ultralytics / ONNX YOLOv8n / HOG+背景差分
    tracker.py          IoU 多目标跟踪, 保存目标尺寸-位置连续历史(含漏检保持)
    risk.py             接近风险评估引擎(启发式 + 学习型 max 融合)
    risk_learned.py     学习型风险评分器(载入 risk_params.json)
    overlay.py          画面叠加(目标框/标签/风险条/预警横幅, 中文渲染)
    engine.py           检测→跟踪→评估→叠加流水线, 视频导出与报告
    main.py             命令行入口
    gui.py              桌面可视化窗口(Tkinter)

    # 网页版
    risk_web.html       网页分析台(内置演示报告; 导入视频提交本地服务做真实分析)
    web_server.py       本地分析服务(标准库 http.server, 检测+风险标注+报告)

    # 训练与自测
    nexar_feat.py       Nexar FULL 特征提取(目标轨迹样本, 14 维)
    train_risk_net.py   反向传播训练风险参数 → risk_params.json
    risk_params.json / risk_params_report.md   训练产物与参数确认报告
    risk_train_curve.json / risk_train_report.json   训练曲线与统计
    make_sample.py      合成演示视频生成器
    test_pipeline.py    端到端自测脚本

    # 启动脚本
    run_gui.bat / run_cli.bat / run_web.bat

    # 文档
    README.md           本文件
    RELATED_WORK.md     相关工作与技术调研

    # 目录
    samples/        演示视频与标注结果(kitti.mp4、*_annotated.mp4、报告/截图)
    model/          ONNX 模型目录(可选, 当前用 yolov8n.pt)
    py_deps/        离线依赖(解包的 ultralytics/psutil/thop 等 wheel, 启动时自动加入 sys.path)
    assets/ppt/     演示素材与成品 PPT(drive_risk_demo.pptx, 20 页)
    report/         报告文档资产(架构图、提取的媒体与修复后代码截图)
    nexar_feat/     Nexar 特征缓存(训练用, 已被 .gitignore 忽略)
    _dev_tools/     开发期工具(一次性诊断/修复脚本 script_*.py|*.sh、PPT 生成器
                    build_ppt.py / make_ppt_assets.py 等, 不参与运行, 已被 .gitignore 忽略)
    archive/        其他实验材料归档(机器学习课程实验与报告 PDF 等, 不参与运行)
    tools/          辅助与一次性脚本(不参与运行)

## 模块说明

| 模块 | 职责 | 关键点 |
|---|---|---|
| config.py | 全局配置 | COCO_TO_CLASS 类别映射(person→pedestrian 等); RISK: ttc_lo/ttc_hi/approach_slope/forward_x/level_th/type_weight |
| detector.py | 检测后端 | ultralytics(YOLOv8n) → onnx → hog 自动选择; 权重 yolov8n.pt 放程序目录 |
| tracker.py | 多目标跟踪 | IoU 匹配 + 漏检保持; 维护每目标 ln 尺寸历史供斜率估计 |
| risk.py | 风险引擎 | ln 尺寸斜率→TTC→风险分; 位置/类型加权; EMA 平滑; max 融合学习型 |
| risk_learned.py | 学习型评分 | 6×8 网格 W_reg × 运动外推 × 时间加权; 载入 risk_params.json |
| overlay.py | 叠加渲染 | cv2 + PIL 中文字体; 目标框/风险条/颜色分级/闪烁横幅 |
| engine.py | 流水线 | 检测→跟踪→评估→叠加→导出(annotated.mp4/JSON/CSV) |
| main.py | CLI | -i/-o/--backend/--max-frames/--no-save/--beep/--csv/--preview |
| gui.py | 桌面窗口 | Tkinter; 自动把 py_deps 加入 sys.path |
| risk_web.html | 网页前端 | 原生 JS 无框架; 视频回放+曲线+导入分析; file:// 直接打开时受限提示 |
| web_server.py | 网页后端 | 标准库 http.server; 默认 8010; --host 0.0.0.0 局域网; 单线程排队 |
| nexar_feat.py | 特征提取 | 14 维: r_cur/c_cur/r_past/c_past/r_fut/c_fut/ln_area/v_ln/a_ln/xc/yb/v_x/v_y/cls |
| train_risk_net.py | 参数训练 | 视频级 target 监督反向传播; 输出 risk_params.json + 报告 |
| make_sample.py | 演示生成 | 合成道路视频(标注轨迹/接近目标) |
| test_pipeline.py | 自测 | 端到端冒烟测试 |

## 输出产物

- 标注视频：xxx_annotated.mp4(目标框 + 类别 + 风险条 + 预警横幅)
- 分析报告：xxx_report.json(帧级风险时间线、预警事件、最高风险目标)
- 事件 CSV(可选，--csv)
- 网页版任务产物：samples/web_out/<任务id>/(input + annotated.mp4 + annotated_report.json)

## 演示 PPT

- 成品：assets/ppt/drive_risk_demo.pptx(20 页, 16:9 深色主题; 每页 0.35s 间隔、0.4s 淡入级联动画, 切页淡入淡出)。
- 主线：需求→文件映射 / 系统架构 / 检测·跟踪·学习型评分·渲染四段关键代码(带注释)配原图、检测图、特征图、风险热力图、成品帧 / 6×8 区域权重 / 训练曲线与参数确认 / 学习型与启发式融合 / 风险-时间曲线 / GUI 与网页端 / 内嵌演示视频 / 技术与参考文件清单。
- 重新生成：先 python make_ppt_assets.py 出图(脚本已移至 _dev_tools/)，再 python build_ppt.py 生成并写入动画。
- 注：本项目为单目前视，不含 LSS/LiDAR 深度模块；"特征图"取 YOLOv8n 主干 P3/P4/P5 通道均值与 6×8 区域权重。

## 常见问题 (FAQ)

- **检测不到目标/全部为 0**：确认检测后端路由；HOG 兜底主要靠运动与轮廓启发式，静态画面可能检不出，建议安装 ultralytics。
- **首次运行下载 yolov8n.pt 失败**：国内网络为 pip 加 --index-url https://pypi.tuna.tsinghua.edu.cn/simple；也可手动将 yolov8n.pt 放入程序目录。
- **网页版导入视频没反应**：必须通过 http://127.0.0.1:8010/ 访问，file:// 打开时浏览器禁止跨源上传，只能回放。
- **局域网打不开网页**：用 --host 0.0.0.0 启动并放行防火墙 TCP 8010(见上文 netsh 命令)。
- **曲线与上一段视频的残留混在一起**：已通过任务序列号 + 清空重建机制修复；若仍异常请确认浏览器已刷新到最新版页面。
- **TTC 突然失效(风险回落)**：目标被遮挡/抖动时跟踪不稳定，斜率估计暂时失效，自动回退到贴近度风险，属设计行为。
- **无 GPU 能跑吗**：能，YOLOv8n CPU 推理即可；性能取决于机器。
- **如何重新训练风险参数**：python nexar_feat.py --split train → python train_risk_net.py，训练数据默认读 F:/nexar-full。

## 已知限制

- HOG 兜底后端准确性低于 YOLO，建议安装 ultralytics。
- 目标框连续变化依赖跟踪稳定性，快速抖动/遮挡时 TTC 估计会暂时失效(自动回退贴近度)。
- 单目视频，无深度传感器；TTC 基于框尺寸变化率估计，是相对量而非绝对米制距离。
- 网页服务为单线程排队，多任务并发时后到任务需等待。

## 更新记录

- 2026-12-11：整理项目目录(诊断脚本移入 _dev_tools/)，README 扩写(新增系统架构/模块说明/FAQ/更新记录)。

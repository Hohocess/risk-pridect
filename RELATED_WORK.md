# 相关工作调研: 单目前视行车视频的风险预警

调研时间 2026-12-11。结论先行: 这个方向有大量同类工作, 但"离线回放 + 标注叠加 + 风险-时间曲线/报告"的成品项目很少,
多数开源实现只做实时告警; 而"边界框尺寸变化率估 TTC"和"区域级可学习风险权重"这两种做法在论文/专利里都能找到对应。

## 一、同类开源项目

| 项目 | 关键做法 | 与我们重合点 |
| --- | --- | --- |
| mono-aeb (PyPI 0.4.1) | 检测 → 跟踪 → 路径内过滤 → 测距 → TTC → 风险决策; 标定无关的尺度 TTC, 只用目标图像尺寸变化率, 不依赖相机内参 | 与 risk.py / risk_learned.py 用 ln(框尺度) 斜率取 1/slope 完全同源; "路径内过滤"对应我们的 lane_zone |
| ravesandstorm/Vehicle-TTC-Calculation | YOLOv8 单次前向 + TTC 告警模型 | 同样以 YOLO 框 + TTC 作为核心信号 |
| samarthm04/Vehicle_Cut-In_Detection | YOLOv8 跟踪 + 动态道路范围 + TTC + cut-in 预警 + 画面叠加 | 与我们"框 + 风险叠加 + 预警"的呈现方式最接近 |
| Abrar0703/DADIS | 车辆检测 / 车道估计 / 距离估计 / 碰撞风险评估 / 驾驶决策 | 模块划分与我们 detector + risk + 决策分级类似 |
| Sherin-SEF-AI/Lyne-ADAS | Android 端实时 ADAS: 前向碰撞、可行驶区域、行人、车道、标志告警 | 前向碰撞 + 行人类别的多目标告警 |

## 二、数据集与基准

- Nexar Dashcam Collision Prediction Dataset and Challenge (CVPRW 2025, arXiv:2503.03848): 1500 段约 40s 的行车视频, 标注事件类型(碰撞/近碰撞 vs 正常)、
  光照/天气/场景, 以及碰撞时刻与"应告警时刻"。我们的离线训练集 F:\nexar-full 即同源 Nexar 数据(target=1 表示有异常起始帧)。
- DoTA — When, Where, and What? (arXiv:2004.03044): 4677 段第一视角视频, 时间/空间/类别三重标注, 提出 STAUC 指标。
- TSTTC (arXiv:2309.01539): 面向 time-to-contact 估计的大规模数据集, 用真值几何监督 TTC, 可作为校验我们"尺寸斜率代理 TTC"的参考。
- 常用对照组: KITTI(本项目演示视频来源)、BDD100K、JAAD、CCD(行车记录仪事故预测)。

## 三、方法与论文

- 区域级风险回归: Traffic Risk Estimation from On-vehicle Video by Region-based Spatio-temporal DNN trained using Comparative Loss (JSAI 2019)。
  把画面切区域逐块估风险, 与我们 6x8 网格 + 可学习区域权重同构, 差别是我们把网格权重直接乘进 logit 并用视频级弱标签反传。
- BADAS: Context Aware Collision Prediction Using Real-World Dashcam Data (arXiv:2510.14876): 行车记录仪数据做碰撞预测, 强调上下文(场景)特征。
- A study on front vehicle collision warning method based on lightweight YOLOv8 and DeepSort (ScienceDirect, 2025): 轻量 YOLOv8 + DeepSORT 做前车碰撞预警,
  与我们的 YOLOv8n + IoU 跟踪 + TTC 分级几乎同一条技术路线(该站点拦截自动抓取, 标题经检索索引确认)。
- 专利族: DE102018208278B4 / US20200401821A1 / JP2012098776A 明确"仅凭单目视频中目标框的缩放变化即可算 TTC/TTB 与碰撞可能性", 说明我们的核心假设有工业依据。
- 相关但未采用: Lift, Splat, Shoot (arXiv:2008.05711) 的 BEV 特征; 我们是纯单目 2D 框, 无深度, 所以没有 LSS 类中间特征图。
- 标准参考: ISO 15623 前向碰撞预警性能要求; TTC/THW 双指标分级是业内常见做法(我们目前只用 TTC + 尺度/位置代理)。

## 四、与本项目的对照

| 维度 | 常见开源/论文 | 本项目 |
| --- | --- | --- |
| 运行方式 | 实时摄像头/实时流告警 | 离线视频回放(可批量、可复现、可导出 mp4/CSV/JSON) |
| 风险建模 | 纯启发式 TTC 阈值 或 纯端到端黑箱 | 6x8 区域权重 + 类别权重 + 过去/当前/未来时点加权的可学习 logit, 再与启发式融合 |
| 监督信号 | 多为逐帧/逐段强标注 | 视频级弱标签(异常起始帧)反传, 用 logsumexp 聚合到视频级 |
| 呈现 | 画框 + 蜂鸣 | 画框 + 分级配色 + 风险条 + 目标表 + 风险-时间曲线 + 预警事件表 + JSON 报告 + 网页复盘 |
| 部署 | 依赖 GPU / 专用 SDK | 纯 CPU, ultralytics YOLOv8n + numpy, 可完全离线 |

## 五、可借鉴的三点

1. 路径内过滤(in-path filtering): mono-aeb 先用车道/航向筛掉不在本车路径上的目标再算 TTC, 可减少我们侧向远处目标的误报。
2. 多指标融合: 引入 THW(车头时距)与 DRAC(所需减速度)与我们现有 TTC/尺度代理互补, 让 DANGER 判定更稳。
3. 用 TSTTC 式的几何真值校验: 在 KITTI 上可用标注 3D 框/深度算真实 TTC, 反过来标定我们 1/slope 的偏差系数。

## 六、链接

- https://pypi.org/project/mono-aeb/
- https://github.com/ravesandstorm/Vehicle-TTC-Calculation
- https://github.com/samarthm04/Vehicle_Cut-In_Detection
- https://github.com/Abrar0703/DADIS---Driver-Assistance-Decision-Intelligence-System
- https://github.com/Sherin-SEF-AI/Lyne-ADAS
- https://arxiv.org/abs/2503.03848
- https://arxiv.org/abs/2004.03044
- https://arxiv.org/abs/2309.01539
- https://arxiv.org/abs/2510.14876
- https://www.jstage.jst.go.jp/article/pjsai/JSAI2019/0/JSAI2019_3Rin201/_article/-char/en
- https://www.sciencedirect.com/science/article/pii/S1110866525002543

_说明: 上述链接在 2026-12-11 均通过 HTTP 抓取核验可达(ScienceDirect 返回 403 反爬, 仅标题经索引确认)。_
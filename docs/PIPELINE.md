# 程序拆分与运行流程

`run.py` 负责读取数据目录、输入审查、SHA256 导入、生成本批配置、代码和输入指纹、执行日志、结果导航和目录搬迁。所有生成配置使用程序根目录的相对路径。外部输入只读，导入副本按 SHA256 核验。

GoPro 和 Ego 共用 `configs/boards/aprilgrid_6x6_55mm.json`。启动时验证 AprilGrid 字典、行列、编号、边框和几何一致性，终端显示 `BOARD` 与 `BOARD_CONFIG`。输入检查核对采集任务中提供的本轮标定板参数。

数据目录可提供 `board.json` 或通过 `--board-config` 选择目录内的自定义板文件。当前支持同版式 6×6 AprilGrid 的实测标签边长与间距调整。导入清单记录板文件的 SHA256，生成配置保存计算用的完整几何。Ego 在默认板上核验已冻结的检测器参数和算法，再按本批板几何运行 PnP。

原始 GoPro 入口扫描相机目录下的采集批次，读取 `gopro-intrinsics.json`、各轮 `tracker-camera/` 录制与可选机械臂记录。各站参考从共同有效的 Tracker 样本中选择。完整机械臂停留序列可确定预期关键帧数，随后与视频检测的停留数核对。其余情况使用同一套视频静止段和同步算法推断中途停留数，记录到 `analysis/gopro_keyframe_count.json`。下游站参考、原生坐标对照、报告与核验共用这个数量。

GoPro 原始导出入口在求解前记下停留数不一致、同步未通过和有效相机与 Tracker 配对不足的轮次。终端输出 `SKIP RUN`，`analysis/round_selection.json` 保存原始、采用和跳过清单。各参考系及独立核验使用同一组轮次。

可选的 `calibration.json` 为本批设置扫描频率、最短静止段、低速阈值、Tracker 平均窗口上限和预期中途姿态数。GoPro 按逐帧实际 PTS 选帧，两种流程的 Tracker 平均窗口均约束在对应的静止段内。

GoPro 的 `--workers` 控制按轮次并行的视频扫描和场景运动检测，默认最多 4 个线程，同时受逻辑 CPU 和轮数限制。每轮使用独立解码器，检测结果在写完后替换该轮的缓存。同步、取帧、PnP 和绘图按轮次顺序执行。

自动 Ego 入口从轮次目录读取采集设备、Tracker 位姿和本批双目 XML。输入校验阶段解析设备及半边映射、统计共同有效基站样本，并根据源文件内容确定批次名。导入清单 `data/<id>/import_manifest.json` 保存推断结果和源文件哈希。场景扫描识别各轮中途停留数量，用于生成左右目求解配置，随后执行 PnP、双目映射核验、同步和质量检查。 [Ego 输入格式](INPUT_FORMAT.md#ego-数据目录)

缺少 XML 半边标签时，输入检查会抽帧比较两种映射。两种假设在同帧均通过位姿检查的样本至少要有五帧，且较小的板原点预测误差中位数须低于另一种的一半。正式求解前仍在入选轮次的静止帧上独立复核。

导入时在 `results/` 下为每批分配 `<数据目录名>_result`。新批次遇到同名结果目录时，程序在 `_result` 前加短标识。`data/<id>/result_location.json` 记录相对路径，配置生成、断点续跑和复核都读取这个路径。

运行进度按输入检查、导入、视频扫描、位姿提取、参考系求解、生成报告及独立复核等阶段推进。扫描和位姿提取用已处理的轮次或帧更新进度。阶段内预计剩余时间按已完成工作和实际耗时估算。日志、进度、派生数据和诊断报告位于该批结果目录的 `analysis/`。

Ego 的视频扫描和 PnP 以完整录制轮次为并行任务。每轮的缓存、帧与位姿写入各自的子目录。视频扫描缓存完成后再发布，单目位姿文件完成后再替换。主线程按录制顺序汇总结果和报告，进度条叠加各轮已完成的工作量。

正式 Ego 入口在静止段、双目位姿和时间同步阶段记录单轮可识别的采集异常，终端输出 `SKIP RUN`。`analysis/round_selection.json` 保存原始轮次、采用轮次、跳过阶段及原因。`analysis/synchronization_audit.json` 逐轮保存同步分数，时间同步使用原有门限。后续双目映射验证、左右目的跨轮 2 mm 质量筛选、各参考系求解和独立核验共用同一组通过检查的轮次。结果至少需要两轮。原始输入及已生成的异常轮诊断仍可查阅。

复核通过后，比较各参考系在相同轮次上的三维平移样本标准差 `sqrt(σx² + σy² + σz²)`，其中每一轴均使用样本分母 `N−1`。Ego 双目用两目三维标准差的均方根排名，两目共享选出的输入参考系。程序使用各目已核验的算术平移均值和 SO(3) 旋转均值，将 `T_tracker_camera` 及其逆写入该批结果目录的 `final/handeye_extrinsics.json`。若可比较的参考系不足，`analysis/reference_selection.json` 记录原因。

| 环节 | Tracker–GoPro | Tracker–Ego |
|---|---|---|
| 完整入口 | `handeye_pipeline.py --stage reviewed` | `ego_handeye_pipeline.py --stage reviewed` |
| 编排 | `run_unified_batch.py` | `run_ego_stereo_batch.py` |
| 视频/同步 | `legacy_c1/extract_static_keyframes.py` | `analyze_ego_stereo.py`、`run_ego_stereo_batch.py` |
| PnP | `legacy_c1/estimate_camera_poses.py` | 同一原鱼眼 PnP + 冻结逐目检测配置 |
| 相机输入质量 | 原批次几何检查 | `ego_camera_pose_quality.py` 的 96 角点与跨轮 2mm 门限 |
| 站参考与求解 | `handeye_pipeline.py`、`legacy_c1/calibrate_handeye_*.py` | 每目复用相同数学与独立轮次求解 |
| 原生世界对照 | `calibrate_handeye_world.py` | 每目分别运行 |
| 7 项报告 | `unified_batch_report.py`、`report_reviewed_batch.py` | 每目同流程 + `report_ego_stereo_batch.py` |
| 回放 | `add_tracker_keyframe_axes.py`、`add_tracker_playback.py` | 每目使用同一原始 Tracker 记录 |
| 独立核验 | `verify_handeye_world.py`、`verify_tracker_playback.py` | `verify_ego_stereo_batch.py` 加双目 XML/半边核验 |

`legacy_c1` 是算法模块路径，保留它是为了保持冻结 SHA 与已有数值实现，不意味着输入限定 C1、19 轮或 12 个关键点。

每帧相机输入 `C_i=T_camera_board`；Tracker 输入 `H_i=T_station_tracker`。每轮独立求 `X=T_tracker_camera`，本轮 `H_i X C_i=Y_run` 近似恒定。全部 i<j 构造 `A_ij=inv(H_j)H_i`、`B_ij=C_j inv(C_i)`，求解 `A X=X B`。Park 旋转对数向量 SVD + 平移线性最小二乘，与 OpenCV Park 交叉检查。N 帧产生 N(N−1)/2 个相关运动约束，不视为独立样本。

每轮板只须在本轮内固定；Ego 当前跨轮相机输入门限额外要求板跨轮固定。多轮手眼不是跨轮共同拟合，平移算术均值、旋转 SO(3) 均值。手眼位置 RMS 分母 R；跨轮同号位置样本标准差分母 R−1，三维合成为 sqrt(trace(sampleCov))，不除 3 或 sqrt(R)。

保留逐轮外参、原配对、缺失原因、PnP 重投影、AX−XB 残差、板闭合、留一、运动条件数、冻结站对照、输入与代码哈希。冻结站仅为坐标不变性对照，不替代逐样本主参考。没有绝对真值时，这些结果表征一致性和重复性。

`provenance/upstream_files.json` 保存原运行依赖 SHA。核心检测/PnP 和质量模块保持原字节；`provenance/portability_changes.json` 说明本独立副本的路径读取、锁、通用核验取样和报告适配。原工程未被改写。没有打包历史分析、已选外参、实验脚本、旧 raw 数据、原虚拟环境或本机绝对路径。

软件环境通过 `requirements.txt` 锁定。本次实机验证环境为 macOS；Linux/Windows 使用同一 Python 入口，Windows 已提供锁与路径适配，但未做实机验证。报告字体取决于本机字体，缺少中文字体会影响静态图显示，不影响矩阵计算。

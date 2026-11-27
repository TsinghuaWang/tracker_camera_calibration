# Tracker–GoPro / Tracker–Ego 双目手眼标定

独立离线分析项目。给定数据文件夹，一条命令导入原始数据、提帧、软件时间对齐、PnP、逐基站与 Standing/Raw 手眼求解，并输出 7 项分析、误差检查、原始角点证据与离线轨迹回放。

仓库提供代码、配置模板和自动测试。使用时准备自己的录制，将数据放在仓库之外或本地的 `datasets/` 下，再通过 `--dataset` 指定。

本项目从已验证的标定程序提取运行依赖。运行不依赖原工程、原作者目录、历史结果或迁移归档。算法、坐标定义、缺失处理和 Ego 正式冻结参数沿用原流程。支持已验证的 OpenCV fisheye 四系数相机与 6×6 AprilGrid，不支持任意板或任意畸变模型。

## 安装

推荐 Python **3.10**，在本目录执行：

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py doctor
```

Windows 激活使用 `.venv\Scripts\activate`，也可使用 `conda env create -f environment.yml`。
安装依赖需要联网或预先准备对应平台的 wheel；安装完成后的标定、HTML 与回放可离线运行。不同时安装 `opencv-python` 与 `opencv-contrib-python`。

`doctor` 实际构建两个冻结配置的检测器，核验 OpenCV 版本、真实检测参数、字典、板与核心算法 SHA。它不重建或放宽冻结文件。

## 运行 Ego–Tracker 标定

在本批数据根目录放入 `cam_para_cali.xml` 和各轮原始导出目录。程序会自行读取设备和轮次、选择主参考站、检查双目映射与检测配置，并从视频识别中途关键帧。 [Ego 输入格式](docs/INPUT_FORMAT.md#ego-数据目录)

激活已安装项目依赖的 Python 环境，在本目录运行。

```sh
python run.py check --dataset "./datasets/ego_batch" --preview
python run.py run --dataset "./datasets/ego_batch" --workers 4
```

Ego 的视频扫描和双目 PnP 按轮次并行。默认最多同时处理 4 轮，实际并行数受逻辑 CPU 和录制轮数限制。每轮有自己的解码器和检测器，报告按原轮次顺序汇总。使用 `--workers 1` 可以顺序执行。

正式运行时，终端显示逐轮输入检查、当前分析阶段、加权总进度、已耗时和本阶段预计剩余时间。程序等待子进程时会定期刷新状态。

每组数据的结果保存在 `results/<数据目录名>_result/`。例如 `ego_batch` 对应 `results/ego_batch_result/`。

- `analysis/` 保存输入检查、`run.log`、`progress.json`、逐轮中间结果、坐标系比较和完整报告。Ego 报告入口为 `analysis/index.html`，GoPro 报告入口为 `analysis/reviewed_analysis/index.html`。
- `final/handeye_extrinsics.json` 保存复核通过后选出的参考系和平均外参，包含正反向矩阵。各参考系须在相同轮次上均有有效解，且至少两轮，才参与比较。按外参平移的三维样本标准差排名。Ego 双目用左右目标准差的均方根选择共同参考系，再分别输出两目的平均外参。

同一组数据和程序版本再次运行时沿用原结果目录。不同批次遇到同名目录时，程序会在 `_result` 前添加短标识，例如 `testdata_a1b2c3d4_result`。终端的 `RESULT_DIR` 显示本次使用的完整路径，`results/index.html` 提供各批次的结果入口。已有历史结果保留在原位置。

## 使用其他数据路径

Ego 和 GoPro 都可通过 `--dataset` 指定数据目录的相对或绝对路径。路径含空格时使用引号。 [GoPro 输入格式](docs/INPUT_FORMAT.md#trackergopro)

在本目录运行以下命令。

```sh
python run.py check --dataset /path/to/my_dataset
python run.py run --dataset /path/to/my_dataset
python run.py run --dataset /path/to/experiment02
```

`run` 开始时显示标定板型号、行列、标签边长、间距、中心距、有效区、编号和边框宽度。 `BOARD_CONFIG` 显示标定板配置文件的完整路径。两种相机共用 [6×6 AprilGrid 配置](configs/boards/aprilgrid_6x6_55mm.json)。

`check` 只读核验结构、设备身份、视频尺寸、Tracker 时间顺序和各参考站的共同有效样本。Ego 的 XML 缺少两个半边标签时，会额外抽帧识别映射。完整的位姿、同步、跨轮质量和可观测性检查在实际运行中执行。

每条 `run` 命令处理一个数据目录。HTML 报告可用浏览器离线打开，Plotly 与回放 JS 保存在本地。

## 运行 GoPro–Tracker 标定

```sh
python run.py check --dataset "./datasets/gopro_batch" --preview
python run.py run --dataset "./datasets/gopro_batch" --workers 5
```

GoPro 按轮次并行扫描视频和检测场景运动。省略 `--workers` 时最多并行 4 轮，实际并行数也受逻辑 CPU 和录制轮数限制。用 `--workers 1` 可顺序扫描。逐轮提帧、PnP 和结果核验按顺序执行。

原始导出自动识别本批内参、相机与 Tracker 序列号、轮次和各轮共同有效的基站。程序使用每轮的机械臂记录确定中途停留数，并在提帧时与视频核对。缺少完整机械臂记录时，从视频静止段确定各轮共同的停留数，并在报告中注明机械臂对照的跳过原因。

报告入口在本批结果目录的 `analysis/reviewed_analysis/index.html`。至少两轮通过计算和独立复核、且有可比较的参考系时，平均外参写入 `final/handeye_extrinsics.json`。

原始数据按 SHA256 独立复制进 `data/<id>/source`；源数据文件夹不会被修改。视频不转码、不重采样、不用符号链接。兼容现有内部格式时，会再创建规范副本，因此需要预留约原数据 2 倍容量，加上派生图像和报告。

```sh
# 只导入并生成配置
python run.py import --dataset /path/to/my_dataset
# 断点继续：无需原数据文件夹仍然存在
python run.py run --name my_dataset_id
# 独立复核已生成结果
python run.py verify --name my_dataset_id
# 同一批数据另建独立输出，避免覆盖
python run.py run --dataset /path/to/my_dataset --name comparison_copy
# 创建 GoPro 输入模板
python run.py template --type gopro --output /path/to/new_dataset
```

模板中的设备信息必须替换，物理条件须真实确认。没有默认排除某一姿态编号，不继承旧批次 11/23 号排除、同步窗口、旧帧或已选外参。

## 复制给其他人

**复制整个项目文件夹即可搬迁代码、输入和结果。** 接收者安装本机 Python 与依赖后使用相同命令。不要复制 `.venv` 作为跨机器环境；虚拟环境通常包含安装机器的绝对路径，应在目标机器重建。

尚未分析时只需代码、配置、assets 与自己的标准数据。已经分析的数据组由 `data/`、`configs/generated/`、`results/` 和 `.cache/` 共同组成；完整核验还使用 `.cache` 中的报告原始备份，整体搬迁时请保留隐藏文件夹。`.portable_roots.json` 记录本独立项目历次运行根路径，搬迁后 JSON 路径在读取时映射到新位置，不改原始数据字节或历史数值。

搬迁后的建议检查：

```sh
python run.py doctor
python run.py verify --name my_dataset_id
```

入口绑定导入清单、参数和代码指纹。按数据目录启动时，代码指纹变化会使用带版本后缀的新批次名。指定旧的 `--name` 时会提示另起批次。并行数量由启动参数控制，调整它可继续同版本的批次。

`--name` 使用 `import` 显示的批次 ID。`data/<id>/result_location.json` 保存批次与可见结果目录的对应关系。

## 采集条件变化时

不同批次可使用不同的中途姿态数量。同一批次建议各轮保持相同的姿态顺序。GoPro 原始导出和 Ego 会记录可识别的异常轮次，正式计算和外参排名使用筛选后的同一组轮次。

```sh
python run.py check --dataset "./datasets/gopro_batch" --preview
python run.py board-template --output "./datasets/new_batch/board.json"
```

`--preview` 增加抽帧标签覆盖和 Tracker 静止候选时长。短停留可通过数据目录内的 `calibration.json` 设置。数据目录内有 `board.json` 时读取本批板尺寸，其余批次使用内置默认板。当前换板范围为同版式 6×6 AprilGrid 的标签边长与间距。 [批次配置](docs/INPUT_FORMAT.md#批次配置)

## 分析内容

1. Standing 原生完整 Tracker 轨迹与 Station 位姿。
2. Raw 原生完整轨迹与 Station 位姿。
3. 各 Station 本体参考下逐样本完整相对轨迹。
4. 同号关键点跨轮波动、样本标准差，以及独立的窗口内抖动。
5. 本批各轮机械臂实际反馈对照；没有匹配记录仅跳过此项。
6. 各参考下每轮独立手眼、均值与跨轮重复性、闭合、留一和 OpenCV Park 交叉检查。
7. 从 PnP 逆矩阵得到的相机原点在板坐标下的位置分布。

Ego 额外保留双目映射核验、真实角点图、检测统计和 `camera_pose_quality.html/JSON`。至少 96/144 个不同实测保留角点；固定板同号姿态跨正式轮三维合成样本标准差 ≤2 mm，分母 n−1、至少两轮。超限或不足样本时整组同号姿态不参与正式求解，候选与原因仍保留。

Ego 标定发现可识别的单轮采集异常时，会在终端输出 `SKIP RUN <轮次>`，并在 `analysis/run.log` 和 `analysis/round_selection.json` 记录阶段和原因。可跳过的情形包括静止段或返回姿态无法确认、停留数与本批序列不一致、有效双目位姿或配对不足，以及时间同步未通过。Pearson 门限维持 0.90，同步实测值和门限另存于 `analysis/synchronization_audit.json`。

两目和各参考系用同一组通过检查的轮次完成跨轮质量筛选、计算和独立复核。最终 JSON 同时列出原始轮次、采用轮次和跳过原因。剩余不足两轮、批次级输入或核验错误会停止并保留诊断。

`T_tracker_camera` 为相机→Tracker；其逆为 `T_camera_tracker`。矩阵平移 m，图表 mm，角度 °，四元数 xyzw。重复性和拟合残差不等于绝对精度。`final/` 记录本批外参重复性排名选出的结果。

更多说明：[流程与代码依赖](docs/PIPELINE.md) · [输入格式](docs/INPUT_FORMAT.md) · [验证记录](docs/VALIDATION.md)。

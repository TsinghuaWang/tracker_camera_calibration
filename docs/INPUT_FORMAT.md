# 标准数据输入格式 v1

批次配置中的输入文件路径相对数据目录，使用 `/` 分隔。关键帧数指每轮中途停留，初始等待和返回等待各自单列。`id` 用于标识导入批次。结果目录按输入目录命名为 `<数据目录名>_result`。`label` 可指定显示名称，`acquisition_date` 可填写真实采集日期。

## Tracker–GoPro

### 原始导出目录

```text
gopro_batch/
└── <相机目录>/
    ├── gopro-intrinsics.json
    └── <采集批次>/
        ├── tracker-camera/
        │   ├── 01/
        │   │   ├── job.json
        │   │   ├── export.json
        │   │   ├── video/<相机ID>/<原视频>.MP4
        │   │   └── tracker/
        │   │       ├── metadata.json
        │   │       └── poses.jsonl
        │   └── 02/…
        └── 机械臂/                           可选
            └── 01/<本轮执行目录>/
                ├── run.jsonl
                └── trajectory_result.json
```

把 `--dataset` 指向上述数据根目录，或只包含一个采集批次的相机目录。也可直接指定采集批次目录，此时把对应的 `gopro-intrinsics.json` 放在批次目录内。原始导出会生成配置，例如 `python run.py run --dataset "./datasets/gopro_batch"`。

- `gopro-intrinsics.json` 按 GoPro 序列号存放四系数 OpenCV 鱼眼内参。每轮 `job.json` 和 `export.json` 用于核对录制身份、标定板和 MP4 归属。视频尺寸和记录的采集模式须与内参匹配。
- 从 Tracker 位姿流识别各轮均有状态 200 共同有效样本的基站。以各轮共同有效样本占比的最小值为得分，选得分最高的基站为主参考，得分相同时按序列号排序。
- 机械臂目录按录制轮次提供各自的真实 Fairino 执行记录。全部轮次的移动与停留序列一致时，自动确定中途停留数，提帧时与视频核对。缺少完整记录时，以视频检测为准，仅跳过机械臂对照。每轮准备起始和返回停留，各轮重复同一中途姿态顺序，至少四个中途姿态。
- 相机与 Tracker 须刚性固定，标定板和参考站在每轮内须稳定。原始导出里缺少跨轮固定确认时，报告保留这一信息。

### 显式清单目录

```text
my_gopro_dataset/
├── dataset.json
├── intrinsics.json
├── runs/
│   ├── 01/
│   │   ├── job.json
│   │   ├── export.json
│   │   ├── video/<相机目录>/<原视频>.MP4
│   │   └── tracker/
│   │       ├── metadata.json
│   │       └── poses.jsonl
│   └── 02/...
└── robot/01/                  可选：每轮自己的真实 Fairino 记录
    ├── run.jsonl
    └── trajectory_result.json
```

`dataset.json` 从 [GoPro 模板](../examples/gopro/dataset.json) 填写。`camera_serial` 与 job 的 `cameras.*.serial`、内参实际硬件一致；`tracker_serial` 与 job 的 `tracker.serial` 一致。`stations` 列出本批实际参考站，`reference_station` 是主参考。每个参考独立求解，不自动换站或求站间平均。

`intrinsics.json` 可为 `{实际序列号: 内参对象}` 或直接为内参对象：

```json
{
  "camera_matrix": [[800,0,960],[0,800,540],[0,0,1]],
  "dist_coeffs": [0.1,0.01,0.001,0.0001],
  "image_size": [1920,1080],
  "distortion_model": "opencv_fisheye"
}
```

以上数值只是字段示例，不能用于实际标定。图像尺寸、镜头/FOV/采集模式须与实际内参匹配。

`job.json` 保留采集程序的原始文件，至少包含实际 `cameras`、`tracker.serial`、`board`。默认板字段为 `rows=6`、`columns=6`、`marker_mm=55`、`spacing_mm=16.5`。使用自定义尺寸时，采集记录的尺寸须与该批板配置一致。`export.json` 保留原始导出来源。

## Tracker–Ego 双目

### Ego 数据目录

各轮目录与 `cam_para_cali.xml` 同级。每轮保留原始 `project.json`、Tracker 文件和一段未经矫正的并排双目 MP4。各轮的 Tracker 位姿流应独立采集。

```text
ego_data/
├── cam_para_cali.xml
├── 01/
│   ├── <原始双目视频>.mp4
│   ├── project.json
│   ├── config.json
│   ├── poses.jsonl
│   ├── metadata.json
│   ├── timings.jsonl
│   ├── manifest.json
│   └── archive.json
└── 02/…                           每轮采用相同布局
```

把本批完整导出和对应的 XML 放入同一个数据目录，例如 `datasets/ego_batch/`。程序会自动生成配置。目录下有 `dataset.json` 时，程序优先使用显式清单。

### 程序自动识别的参数

- 从各轮 `project.json` 和 Tracker `manifest.json` 读取采集 ID、Tracker 序列号和 Ego 逻辑设备 ID。自动入口要求每轮一台 Tracker 和一台 Ego，设备身份在各轮一致。
- 从位姿流识别各轮均有状态 200 共同有效样本的基站。主参考站按各轮中最低的共同有效样本占比择优，同分时按序列号排序。
- 用 XML 的 `R_1_0` 和 `T_1_0_mm` 区分光学左右目。XML 可成对提供 `cam0_input`、`cam1_input` 来标明互为左右的画面半边。两项都省略时，程序抽取原始视频帧，按两种映射分别做双目 PnP，比较用目间外参预测的板原点误差。证据不足或无法明确区分时停止。随批 XML 提供本批内参与目间外参，`project.json` 中其他任务绑定的内参和目顺序保留为采集记录。XML 使用 OpenCV 四系数鱼眼内参，平移字段单位为毫米。
- 单目高度为 1080 或 1200 时，选用相应的冻结检测配置进行计算。视频尺寸须与 XML 一致，实际结果须通过双目几何、同步与 PnP 等质量检查。
- 从视频静止段识别每轮中途停留。初始和返回等待单独划分，各轮须识别出同样数量的停留，且每轮至少四个。
- 按输入文件内容识别批次。不同批次使用同一个数据目录名时，新批次的结果目录会在 `_result` 前加短标识。

自动运行按固定采集条件处理。相机与 Tracker 须刚性固定，标定板和基站在本批采集期间保持固定，各轮重复同一姿态顺序。同步和跨轮质量检查在运行时执行。示例命令为 `python run.py run --dataset "./datasets/ego_batch"`。

## 批次配置

在数据根目录按需放置 `calibration.json`。下面以较短停留为例。省略的参数沿用默认值。 [参数模板](../examples/calibration.json)

```json
{
  "expected_keyframes": null,
  "scan_hz": 15,
  "minimum_static_duration_seconds": 0.4,
  "tracker_mean_half_window_seconds": 0.15
}
```

- `expected_keyframes` 填整数可指定每轮中途姿态数，最少四个。`null` 或省略时沿用入口规则。Ego 和 GoPro 原始导出会自动识别，GoPro 有完整机械臂记录时优先用其停留数，显式清单使用清单内的数量。
- `scan_hz` 默认 10。`minimum_static_duration_seconds` 默认 0.65，须覆盖至少三个扫描间隔。静止流速阈值 `static_flow_threshold_px_s` 默认 4。`tracker_mean_half_window_seconds` 默认 0.25，实际取样受该段边界和连续有效样本限制，短于 0.65 秒的段须有至少三个有效 Tracker 样本才能配对。
- GoPro 原始导出在静止段、同步或相机与 Tracker 上的有效配对不足时可跳过单轮，原因写入 `analysis/round_selection.json`。默认按一致数量选择可比较的轮次，各轮仍须使用相同姿态顺序。
- `check --preview` 每轮抽帧显示板标签数，并显示 Tracker 速度估计的候选静止段及其时长。同步后通过检查的中途姿态数在正式运行时确定。

换板时，先生成模板，再填写实测标签边长和间距，单位 mm。当前版支持默认字典、6×6 行列、编号、边框和角点排布。程序根据实测尺寸计算中心距和有效区。

```sh
python run.py board-template --output "./datasets/new_batch/board.json"
python run.py check --dataset "./datasets/new_batch" --board-config "board.json" --preview
```

`--board-config` 可指定本批目录内的另一份板文件。省略时先查找数据根目录的 `board.json`，再用内置板。采集文件记录了本轮板参数时，实测板配置须与记录相符。 [内置标定板](../configs/boards/aprilgrid_6x6_55mm.json)

## Tracker JSONL

每行一个采样记录，保持采集原始数值与时间：

- `sample_index`：递增源编号；`capture_monotonic_ns`：严格递增单调时钟。
- `devices` 以实际设备序列号为键；Tracker 与各站具有原生 `raw`、`standing` 位姿。
- 位姿包含 `matrix`、`connected`、`pose_valid`、`usable`、`tracking_result`，Tracker 原生流还含 `velocity_m_s`、`angular_velocity_rad_s`。
- 矩阵为原录制 3×4/4×4，平移 m；有效采样需布尔状态为真、矩阵有限且 `tracking_result=200`。
- 元数据、时间清单、设备类型和捕获身份保留采集器 schema，不把 CSV、别的四元数顺序或别的世界系直接伪装为此格式。

Station 参考使用**同一条原记录**中的共同有效样本：`inverse(T_raw_station) @ T_raw_tracker`，然后在静止中段窗口内平均；不先平均两者、只减位置、冻结首帧或插值失效站。Standing/Raw 分别使用自身原生有效采样。

## 可选机械臂

`robot_sources` 为空时仅第 5 项跳过。有记录时必须列出全部本批轮次：`{"01":"robot/01/run.jsonl","02":"robot/02/run.jsonl"}`，各 run.jsonl 同目录还需真实 `trajectory_result.json`；每轮自己的真实 Fairino 反馈，拒绝完全相同的日志冒充独立轮次。原代码核验 `source=fairino_native`、`simulated=false`、零 TCP offset、SI 到控制器单位约定、成功执行步骤及停留窗口。仅明确 `disabled+skipped` 的屏蔽步骤可在批次显式 `robot_allow_disabled_skipped_steps=true` 时接纳，其他失败步骤拒绝。

内置板为 6×6 AprilTag36h11，外黑边 55 mm、间距 16.5 mm、borderBits=2。板坐标和角点顺序由 `configs/boards/aprilgrid_6x6_55mm.json` 定义。同版式板可按批次提供实测尺寸。

GoPro 和 Ego 在运行前检查同一份板配置。终端的 `BOARD` 行显示几何参数，`BOARD_CONFIG` 行显示配置文件的完整路径。采集记录包含本轮板参数时，也会核对这些参数。采集器记录的历史内参任务用板与本轮手眼用板分别保存。

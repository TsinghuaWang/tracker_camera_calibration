# 验证程序环境与输入

安装依赖后，从仓库根目录运行环境检查和测试。

```sh
python run.py doctor
python -B -m unittest discover -s tests -v
```

`doctor` 核验 OpenCV 和两个 Ego 冻结检测配置。测试会在临时目录中生成小型模拟输入，覆盖导入指纹、配置、视图映射、姿态和停留处理、结果选择、回放校验和路径迁移。

准备好自己的录制后，可以用 `check` 核对输入。`--preview` 会抽查视频中可见的板标签，并列出 Tracker 数据中的静止候选段。

```sh
python run.py check --dataset "/path/to/dataset" --preview
```

正式运行时，独立复核会检查本次实际使用的采样、求解和回放数据。需要单独复核已生成的本地结果时，使用导入时显示的批次 ID。

```sh
python run.py verify --name my_batch_id
```

[数据目录和采集要求](INPUT_FORMAT.md)

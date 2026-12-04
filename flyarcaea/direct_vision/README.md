# 视觉读出

## 从录像生成多指轨迹

`touch_replay` 逐帧读取录像的 RGB 和媒体时间戳。地键读出根据六轨的光学特征估计按下时间，蛇轨读出根据历史图像预测 145 ms 后两种颜色的接触位置。每段回放重新初始化 v783 神经运行时，再把已确认的下压、移动和抬起交给虚拟触点发送端。输入可为普通视频，也可为含 `video.h264`、`video-pts.txt` 和 `report.json` 的原始录制目录。

需先按项目入口安装 `realtime` 依赖和下载连接组。以下命令假设已准备好自有的 `recording.mkv` 与兼容模型目录。地键目录包含 `model.npz`、`routing.npz` 和 `config.json`，蛇轨目录包含 `state.npz`、`routing.npz` 和 `threshold.json`。仅运行 `flyarcaea fetch` 会取得全图数据，视觉读出权重需另行准备。[项目入口](../../README.md) · [地键加载器](ground_onsets.py) · [蛇轨加载器](arc_positions.py)

```sh
uv run --no-sync python -m flyarcaea.direct_vision.touch_replay recording.mkv --ground-model models/ground --arc-model models/arc --start-s 10 --end-s 16 --output output/vision.json
uv run --no-sync python -m flyarcaea play-android output/vision.json --dry-run
```

`events` 的时刻为相对所选窗口起点的毫秒数，并附指号和归一化屏幕坐标。`timeline` 记录源帧 PTS、读出就绪、目标和虚拟发送时刻，单位为纳秒。录像回放可以核验完整动作序列，设备实际接收时间需在 Android 上采集。地轨位置可用含 `lane1`、`lane4` 的 `--calibration` 文件调整，`--camera-model` 接收含 `scale.npz` 的目录并据历史 RGB 估计广角缩放。Rust 加速库为可选输入。[神经运行时](../neural_runtime/README.md)

## 独立的四轨标定

`lane_benchmark` 在程序生成的四轨图案上训练、选择阈值并使用独立种子验证。输入是与 v783 配套的视觉映射 JSON，由调用者提供。地键估计使用视觉神经元的膜电位与放电历史。结果包含各条件的漏击、多击、双押组和时差。[基准程序](lane_benchmark.py)

```sh
uv run --no-sync python -m flyarcaea.direct_vision.lane_benchmark --mapping inputs/visual-map.json --out output/lane-calibration
```

用同一批模型运行 `lane_android_benchmark --mode real` 时，模型根据 Android 校准场画面预测，应用回调记录实际触点。`--mode transport` 使用校准场已知目标测量传输链路。`lane_android_step` 另支持主机逐步推进的 60 Hz 逻辑时钟。应用记录的逻辑判定误差与主机端推理、传输开销应分别报告。[Android 校准场](../../examples/android-calibration/README.md)

## 独立测量输入延迟

在同一主机与模拟器时钟会话中，先运行 `lane_android_benchmark` 保存回调归档，以下命令读取该次归档。

```sh
uv run --no-sync python -m flyarcaea.direct_vision.input_latency --serial emulator-5554 --archive output/session/calibration.zip --out output/session/input-latency.json
```

结果区分主机读出就绪、计划等待、实际发送、Android 事件与应用回调，并给出两端单调时钟换算的误差区间。`--dispatch-on-readout` 可用于对照模型读出后立即派发和按预测目标时刻派发。另有 `lane_game_shadow` 可用人工过线标签评分，未穷尽标注的时段仅能计数未匹配输出。[实时控制器](../realtime/README.md)

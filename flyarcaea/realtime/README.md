# 实时控制器

控制器把视觉或音频观察映射到媒体时钟，用神经门控确认动作，再按应用场景、目标时刻和触点状态决定如何派发。先从无设备验证开始。依赖和连接组的安装步骤见[项目入口](../../README.md)。

使用自备 AFF、音乐及屏幕轨迹时，`aff_perform check` 可在无设备环境核验资源，`aff_perform play` 负责选曲、同步、派发与记录。公开现场入口已通过离线测试。[AFF 现场演奏与录制](AFF_PLAY.md)

## 合成感知与回放

```sh
uv run --no-sync python -m flyarcaea.realtime verify-sensors
uv run --no-sync python -m flyarcaea.realtime self-test
uv run --no-sync python -m flyarcaea.realtime run --dry-run --duration 8 --mode real
```

`verify-sensors` 使用合成画面和 PCM，能单独验证节拍是否影响候选时刻。最后一条命令需要已下载的 v783 连接组，以合成输入推进完整感知、神经门控和虚拟调度。回放自有录像时可指定 `--dry-run --replay-video recording.mkv` 和 `--replay-start`、`--replay-end`。用相同录像、起止时刻和到达延迟比较模型。[感知模块](../perception/README.md) · [视觉模型回放](../direct_vision/README.md)

## 设备观察与注入

Windows 下可用 `scripts\Start-FlyArcaeaEmulator.ps1 -Window` 启动可见的模拟器。默认使用 `runtime/sdk/emulator` 里的可执行文件。比较已安装的模拟器版本时，加 `-EmulatorDirectory` 指向另一个含 `emulator.exe` 的目录，两个版本共用原有 SDK、AVD 和设备数据。请先正常退出上一实例，再启动同一个 AVD。

连接 Android 需要 ADB 和与协议兼容的 scrcpy 3.3.4 服务端。以下例子中的串口可替换为调用 `adb devices -l` 显示的序列号。先将下载的服务端放入指定位置。[scrcpy 3.3.4](https://github.com/Genymobile/scrcpy/releases/tag/v3.3.4)

```sh
uv run --no-sync python -m flyarcaea.realtime capture --serial emulator-5554 --server data/scrcpy-server-v3.3.4 --duration 30 --save-screens --save-pcm --out output/capture
```

`capture` 只观察，归档含视频或音频时序、采样画面及可选的 WAV。检查画面的轨道、判定线、透视和色彩，按需要生成设备标定并以 `--calibration` 指定。实际运行 `run --inject --arm-mode both` 前，模拟器必须处于离线状态，操作员已在游戏内开局，控制器收到人工交接和持续的新鲜谱面证据。暂停、退出局内、失去交接或传输出错时，控制器停止输出并处理残留触点。完整 CLI 见 `python -m flyarcaea.realtime run --help`。[交接、断网检查与时钟契约](INTEGRATION.md)

`summary.json` 与 `telemetry.jsonl` 记录视觉候选、神经门控输出、动作排程以及发送。主机的发送返回、Android 收到事件和游戏给出判定分别取自不同接口，核验某一环节时应使用对应的回执。[应用回调延迟测量](../direct_vision/README.md#独立测量输入延迟) · [游戏可见判定](../judgement/README.md)

## 训练批次与 agent 查询

```sh
uv run --no-sync python -m flyarcaea.training status
uv run --no-sync python -m flyarcaea.training template-status
uv run --no-sync python -m flyarcaea.training inspect --help
uv run --no-sync python -m flyarcaea.training run --help
```

`status` 读取所选设备的本地训练归档。查看 `active`、`phase`、`chart`、`gameplay` 与 `last_episode`。运行和查询需要使用相同的 `--root`、`--serial` 设置。`inspect` 读取当前前台应用并尝试识别选曲或结算画面。游戏菜单识别需要可用的界面模板，以及 Windows 英语 OCR。请把有权使用的 PNG 模板置于 `data/recognition-templates/`，也可用 `FLYARCAEA_TEMPLATE_DIR` 指定目录。`template-status` 可在无设备时检查每个模板及可用功能。

准备好这些资源后，训练入口支持从选曲页运行批次、核对谱面、读取结算并检查返回。用 `--repeat-current --freeze-timing` 可保持同谱面和初始时偏。研究中应保留游戏实际给出的成绩、遗漏的 HUD 读数、未完成回合及每局实际送出的触点。[本地模板的文件名、尺寸与用途](../training/TEMPLATES.md)

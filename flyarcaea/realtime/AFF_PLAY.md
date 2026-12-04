# AFF 轨迹的单局实机演奏

`flyarcaea.realtime.aff_perform` 把已生成的多指触点轨迹与设备采集到的游戏音乐对齐，并按屏幕上核实的选曲开一局。它在局内监视谱道和离线状态，记录音视频原始包、主机实际发送时刻与结算画面。入口使用谱面辅助轨迹，要求自备有权使用的游戏、谱面、音频及界面模板。[实时控制器](README.md) · [模板规格](../training/TEMPLATES.md)

## 准备输入

- `--aff` 和 `--trace` 指向同一份 AFF 和对应的触点轨迹。默认读取 `flyarcaea plan` 或 `mixed_training replay --screen-trace` 的规范化屏幕坐标。对于 `flywire-chart-space` 格式的轨迹，另传 `--map` 指定屏幕标定。入口核验 AFF 哈希并检查每个触点的生命周期。含宽镜头变化的谱面应先生成已逐帧投影的屏幕轨迹。
- `--music` 指向与该版本关卡一致的音乐。入口用最初约四秒作短窗对齐参考。首次触点早于可靠音频锁定的谱面可能在开局阶段超时。
- `--guest-clock` 指向同一设备、同一次来宾时钟会话的输入延迟测量 JSON，含 `serial` 与 `guest_to_host_ns`。重启模拟器后要重新测量。时间源在 live 启动时也会与 scrcpy 媒体时钟交叉核验。[测量方法](../direct_vision/README.md#独立测量输入延迟)
- `--timing` 指向 JSON。毫秒字段为 `crossing_minus_audio_prediction_ms`（画面过线减音乐预测），`capture_pts_minus_draw_ms`（画面采集减绘制），`send_to_callback_ms`（主机发送到应用回调）及可选 `in_game_adjustment_ms`。总派发偏移为 AFF 头部 AudioOffset 加第一项，减第二、三项，再加第四项。采集与输入延迟采用非负值。
- `--visual-reference` 可选。用已验证的同曲、同速度、同视口参考局生成 NPZ。运行时用已看到的进场音符比较两局相对音乐的相位，以渐变方式修正派发时钟。未提供参考时按音频与设备标定派发。

```sh
uv run --no-sync python -m flyarcaea.realtime.aff_visual_clock recordings/reference-run data/visual-reference.npz
```

## 检查本地资源

从仓库根目录安装 `realtime` 依赖。以下命令读取用户文件，打印谱面、轨迹与音乐 SHA-256、各相位动作数量，以及带 AFF 头部偏移的实际派发时间修正。可以在没有 ADB、模拟器和游戏的电脑上运行。

```sh
uv run --no-sync python -m flyarcaea.realtime.aff_perform check --aff data/my-chart.aff --trace data/screen-trace.json --music data/song.ogg --timing data/timing.json --guest-clock data/device-clock.json --serial emulator-5554
```

## 运行并停止

在自己的可见模拟器中打开游戏，确保来宾断网、横屏 16:9，并停在显示目标曲名、难度、等级及 START 的选曲页。设备命令使用指定串口，实机观察固定为 1280×720 以保持菜单识别、谱道检测和录像的坐标一致。先运行 `training template-status` 检查供 OCR 使用的本地模板。正式开局会核对曲名、难度档与显示等级，检查前台游戏及点击区域，然后按 START；识别到的速度确认或等级提示可处理一次。

```sh
uv run --no-sync python -m flyarcaea.realtime.aff_perform play --aff data/my-chart.aff --trace data/screen-trace.json --music data/song.ogg --timing data/timing.json --guest-clock data/device-clock.json --serial emulator-5554 --adb adb --server data/scrcpy-server-v3.3.4 --title "My Song" --difficulty FTR --level 9+ --out output/my-round --stop-file output/stop-round
```

曲名及等级是占位示例。每局使用新的 `--out` 目录。按 Ctrl+C，或创建指定的 `--stop-file`，均会终止；下次开局前由操作者确认并移除自己的停止标记。播放时若设备联网、画面过期、场景转为暂停或谱道与进度持续消失，控制器停止演奏。停止或退出时，控制层尝试释放仍按住的触点并记录结果。

`video.h264`、`video-pts.txt`、`audio.pcm` 和 `audio-pts.txt` 采用原始媒体包与微秒 PTS。`sent-clock.jsonl` 的 `send_begin_host_ns` 和 `send_host_ns` 是主机套接字写入前后时间，`send_pts_us` 是映射到媒体时钟的写入完成时刻。`deadline_pts_us` 是计划派发时刻，`optical_shift_ms` 是该动作采用的视觉修正。`report.json` 保存同步证据、最后活动触点数、强制释放数量、辨认到的结算和运行状态。结算数字未能稳定识别时，保留所见画面并返回 `result_unreadable`。这些本地记录可能包含游戏画面和音频，取用时请遵循原素材的使用条件。

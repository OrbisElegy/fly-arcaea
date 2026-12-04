# Android 四轨校准场

这是一个独立的横屏 Android 应用，用四条直轨和匀速矩形产生可复现的视觉刺激。每次运行保存目标经过判定线的时间、Android 收到的触点和应用每次绘制的状态。它可用于测量截图、控制器和输入注入组成的闭环。游戏内识别和游戏成绩需要另行验证。

## 构建和运行

在仓库根目录用 PowerShell 运行。构建脚本使用本机 JDK、Android SDK Platform 和 Build Tools，默认平台为 `android-37.0`、工具为 `36.0.0`，可用 `-AndroidSdk`、`-Jdk`、`-Platform`、`-BuildTools` 指定路径或版本。应用支持 Android API 34 及以上。

```powershell
.\examples\android-calibration\build.ps1
$serial = 'emulator-5554'
adb -s $serial install -r examples/android-calibration/build/calibration.apk
adb -s $serial shell am start -S -n com.flyarcaea.calibration/.CalibrationActivity --es profile mixed --ei seed 1 --ei groups 12 --ei lead_ms 900 --ei start_ms 2600 --ei interval_ms 570 --ez mirror false
```

脚本生成本地调试签名，在复制 APK 到 `build/` 前检查签名和 ZIP 对齐。重复构建复用该目录中的签名密钥。设备侧 `-S` 会先停止本应用，再启动新一轮。每次启动都会清空上一轮文件，请在重启前导出需要保留的记录。以下命令读取应用私有目录中的 UTF-8 数据。

```powershell
adb -s $serial exec-out run-as com.flyarcaea.calibration cat files/session.json
adb -s $serial exec-out run-as com.flyarcaea.calibration cat files/events.jsonl
adb -s $serial exec-out run-as com.flyarcaea.calibration cat files/clock.json
```

| Intent 参数 | 默认值 | 含义 |
|---|---|---|
| `clock_mode` | `wall` | `wall` 跟随来宾单调时钟，`step` 由主机逐步推进 |
| `profile` | `mixed` | `blank` 无目标，`singles` 每组一个，`chords` 每组两个，`mixed` 在第 2、5、8…组生成双键，`dense` 按单、双、三、四键循环 |
| `seed` | 1 | Java 有符号 32 位整数种子；同配置复现相同的轨道序列 |
| `mirror` | false | 水平镜像；轨道 `k` 变为 `3-k` |
| `groups` | 12 | 组数，1 至 512。空画面也用此值确定运行时长 |
| `lead_ms` | 900 | 目标从出现到经过判定线的时间，150 至 5000 ms |
| `start_ms` | 2600 | 首个目标的判定时刻距首帧的时间，范围为 `lead_ms` 至 120000 ms |
| `interval_ms` | 570，`dense` 为 150 | 相邻两组经过判定线的间隔，120 至 10000 ms |

## 图像与真值

坐标以应用绘图区左上角为原点，实际宽高记在 `session.json`。以下坐标均为宽高的比例。四条轨道从左到右编号 0 至 3，中心横坐标为 0.2、0.4、0.6、0.8。目标为 RGB(244,244,232) 的矩形，宽 0.075、高 0.035，背景为 RGB(17,20,28)。目标中心从纵坐标 0.22 匀速移动到判定线 0.78，经过判定线 80 ms 后消失。

`session.json` 在首次绘制后发布一次，包含 `schema_version=1`、`run_id`、启动参数、实际 `width` 和 `height`，以及 `notes`。每条记录包含从零编号的 `id`、`group`、镜像后的 `lane`，以及中心经过判定线的 `target_ns`。同组按键的 `target_ns` 完全相同。在默认 `wall` 模式，首帧 `t0_ns` 和目标时间采用来宾系统的单调纳秒时钟。在 `step` 模式，`t0_ns=0`，目标时间采用逻辑纳秒。第 `g` 组的目标时刻为 `t0_ns + (start_ms + g * interval_ms) * 1000000`。文件另存当时的 `uptime_ms` 和包含深度休眠的 `elapsed_realtime_ns`，供时钟域核验。视觉评测在完成推理后读取真值，将整份保留作计分依据。

`events.jsonl` 按应用回调顺序逐行追加。

| `kind` | 观测值 |
|---|---|
| `draw` | `frame_seq` 在 `wall` 模式从 1 递增，在 `step` 模式等于从 0 开始的逻辑步号。`draw_ns` 为进入 `onDraw` 的来宾单调时间，`ack_seq` 为本帧绘制时已接收的最后一条触控编号 |
| `touch` | `seq` 从 1 递增，`phase` 为 `down`、`pointer_down`、`move`、`pointer_up`、`up` 或 `cancel`；`pointers` 含该事件的全部 `{id,x,y}`，单位为绘图区像素。新增或抬起的触点取 `pointers[action_index]` |
| `complete` | 末组判定时刻后至少 250 ms 的首个绘制回调，包含 `run_id`、`draw_ns`、`frame_seq`、`ack_seq` |

触控事件的 `event_ns` 来自 `MotionEvent.getEventTimeNanos()`，`callback_ns` 是进入 `onTouchEvent` 时的 `System.nanoTime()`，并附 `uptime_ms`。两次按下之间可能有移动或抬起；`ack_seq` 会随每个已记录的触控回调递增。同一帧可以确认多个事件。运行结束后屏幕保持在末帧，新的触控仍会触发绘制。归档时按对应 `run_id` 的 `complete` 核对边界；强制退出留下的未完成日志单独计数。

1.1 版另行发布 `clock.json`，含 `schema_version=1`、`run_id` 和按实际读取顺序排列的三个时钟观测 `mono_before_ns`、`elapsed_realtime_ns`、`mono_after_ns`。前后两次 `System.nanoTime()` 夹住一次 `SystemClock.elapsedRealtimeNanos()`，可用单调时间中点估计两个来宾时钟域的差，并用前后读数的间距描述采样误差。实时控制器可单独读取此文件。

## 从采集画面核验触控

顶部两行标记用于将视频帧和应用日志配对。每行最左有固定色块，横坐标范围为 [0.010, 0.025)。第一行纵坐标为 [0.045, 0.070)，固定色 RGB(233,88,146)，编码 `frame_seq` 的低 16 位。第二行为 [0.092, 0.117)，固定色 RGB(62,188,225)，编码 `ack_seq` 的低 16 位。同一行的第 `i` 位从左到右排列，最低位在左，横坐标范围为 `[0.040 + 0.016*i, 0.052 + 0.016*i)`。亮为 1，RGB(230,230,230)；暗为 0，RGB(45,54,68)。有损编码后的图像可在各色块中心采样。

1.1 版在第一行的 [0.335, 0.350) 增加绿色固定色块 RGB(100,215,95)，后面 16 位的横坐标范围为 `[0.380 + 0.016*i, 0.392 + 0.016*i)`。绿色光码在默认模式编码 `floor(draw_ns / 1000000)` 的低 16 位，在步进模式编码 `floor(logical_ns / 1000000)` 的低 16 位。该值每 65.536 秒回绕一次。读取 1.0 版录制时，可通过原有帧号与绘制日志配对。

记录第一帧解出指定确认编号或更高编号时的主机单调接收时间，用于估计从主机发出触点到采集端看到反馈的时间。按 `frame_seq` 匹配 `draw` 行可进一步核对来宾绘制时刻。绘制回调、合成输出与主机收到视频的时刻分属不同环节，比较绝对时间前应先对齐时钟。用于训练或推理的图像应遮盖顶部两行标记。

## 主机控制的 60 Hz 固定步

1.2 版支持 `--es clock_mode step`。以下命令启动一轮短的密集谱面，并将设备的本地套接字转发到主机。第二条命令打印主机端口。

```powershell
adb -s $serial shell am start -S -n com.flyarcaea.calibration/.CalibrationActivity --es clock_mode step --es profile dense --ei groups 8 --ei lead_ms 600 --ei start_ms 800 --ei seed 3
adb -s $serial forward tcp:0 localabstract:flyarcaea-calibration-step
```

连接该端口后，每发一行 UTF-8 JSON 读一行回复。

1. 发 `{"cmd":"state"}`，等待 `ready=true` 并保存当轮 `run_id`。首帧 `step=0`、`ack_seq=0`。逻辑时间严格等于 `floor(step * 1000000000 / 60)`。主机做推理或等待触点时，谱面保持当前步。
2. 从实际采集帧同时校验步号和触控编号。如果本步要写入触点，按正常 scrcpy 输入协议发送并等待同一步画面显示新编号。每个实际送达的 MotionEvent 递增一次 `ack_seq`。无触点的步沿用前一编号。
3. 发 `{"cmd":"step","run_id":"<当前运行 UUID>","from":0,"expect_ack":0}`，用本步的实际步号和已确认触控编号替换示例值。只有上一步及其所有已接收触点均完成绘制才可前进。回复包含 `ok`、`run_id`、`ready`、`step`、`frame_seq`、`logical_ns`、`ack_seq`、`drawn_step`、`drawn_ack`、`complete`。推进成功的回复可先于新画面到达，主机需等新光码再处理下一步。重连或回复丢失时从 `state` 恢复，重复发送旧的 `from` 会返回 `step_mismatch`。设备未收到期望数量的触点会返回 `ack_pending`，画面还未绘制相应步或编号时返回 `not_drawn`。
4. 末组目标经过判定线后满 250 ms 即到终步，`complete=true`。随后仍会确认真实触控并刷新确认光码。结束采集后通过 `adb -s $serial forward --remove tcp:<主机端口>` 清理转发。

固定步的每条 `touch` 记录同时含 `logical_ns`、`step` 和实际来宾时间 `event_ns`、`callback_ns`。应用对每个新增触点按当前位置的轨道判定一次，在 ±100 ms 内匹配该轨最近的未命中目标。并列时优先较早目标。对应 `judgement` 日志包含 `touch_seq`、`matched`、`note_id`、`signed_error_ns`（正值为晚），未匹配时后两个字段为 null。`complete` 日志汇总到达终步时的 `hits`、`misses`、`extra_downs`。训练输入可使用遮住光码的画面，计分可在运行后读取这些文件。

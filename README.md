# Fly Arcaea

Fly Arcaea 用果蝇全脑连接组生成节奏游戏的多指触控。你可以用仓库里的原创谱面生成一段按下、移动、抬起的轨迹，也可以用合成画面和声音单独检查感知。两个演示都可以在没有 Android 设备和游戏的电脑上运行。

## 安装和验证

在仓库根目录运行。项目要求 Python 3.12 或更高版本，依赖版本由 uv 锁定。安装 `realtime` 额外依赖即可运行下列全部示例。[uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/) · [项目依赖](pyproject.toml)

```sh
uv sync --locked --extra realtime
uv run --no-sync python -m unittest -v flyarcaea.test_chart
uv run --no-sync python -m flyarcaea.realtime verify-sensors
```

第一个检查解析 AFF 物件和时钟。第二个检查给感知模块输入合成画面和节拍，输出观察到的目标以及音频对排程的影响。二者均可在依赖安装完成后离线执行。

## 用原创谱面生成触点

第一次运行 `fetch` 会按需下载约 104 MB 数据并验证 SHA-256。下载完成后，后两条命令可断网运行。输入谱面包含短键、长按、天键和蛇轨。[示例谱面](examples/demo.aff) · [下载来源与校验值](flyarcaea/brain.py)

```sh
uv run --no-sync python -m flyarcaea fetch
uv run --no-sync python -m flyarcaea plan examples/demo.aff --controls -o output/demo.json
uv run --no-sync python -m flyarcaea play-android output/demo.json --dry-run
```

在 `output/demo.json` 里，`events` 保存谱面毫秒时钟、指号、动作和归一化屏幕坐标。`report` 记录谱面摘要、神经元与边数，以及原始连接、打乱突触目标、阻断突触传递三种条件的结果。这份示例的 14 个物件生成 14 次按下、149 次移动和 14 次抬起，最多三指同时接触。后两组均输出零个动作。最后一条命令检查动作顺序和坐标范围。通过时会报告 177 个动作、174 组事件时刻。

## 模型看到什么

| 入口 | 决策输入 | 如何解读输出 |
| --- | --- | --- |
| AFF 规划或谱面辅助演奏 | 谱面提供时间、物件类别和位置，用这些信息产生刺激 | `plan` 在八条选定的兴奋性通路上读取放电，依此输出触点。谱面辅助的整局成绩还依赖设备标定、同步和实际注入。 |
| 录像视觉读出 | 当前及此前的 RGB 帧、帧时间戳，配套的视觉映射与读出权重 | 根据画面估计普通地键的时机和两色蛇轨的位置，输出带指号的触点轨迹。以录像或合成场景测试时，可分别量化漏检、误检和位置误差。 |
| 实时视听控制器 | 捕获的画面与声音、可见场景和反馈 | 图像追踪产生动作候选，音频可细化时机，接触门控和调度器决定动作何时可派发。设备端判定与虚拟回放分别记录。 |

全图包含 138,639 个神经元、15,091,983 条带符号的有向连接，简化的漏积分发放模型按 0.1 ms 推进。视觉编码、放电读出和触点调度是不同环节。查看视觉回放时，媒体目标时刻、主机发送时刻与 Android 应用接收时刻也需分别解读。[神经运行时](flyarcaea/neural_runtime/README.md) · [视觉读出](flyarcaea/direct_vision/README.md) · [时钟和调度契约](flyarcaea/realtime/INTEGRATION.md)

## Testify BYD 12 的实机结算

[在 B 站观看 Testify BYD 12 的 PURE MEMORY 全程录像](https://www.bilibili.com/video/BV18vkszyEnX/)

Testify BYD 12 的 QHD 第七局实机结算为 **PURE MEMORY，10,002,219 分，2,221 PURE、0 FAR、0 LOST，最大连击 2,221**。游戏渲染表面和原生录制均为 2560×1440，供现场控制器分析的独立画面为 1280×720。此前的 R9 在同一谱面取得 10,002,213 分的 PURE MEMORY。这是另一次从开局到结算的同谱复跑。两次演奏都使用 AFF 提供的物件位置和时间、冻结的神经读出及在该谱面上测得的标定；跨曲迁移需另测。

| 实机回合 | 高位双蛇设置 | 得分 | PURE | FAR | LOST | 最大连击 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 第八轮 | 四组校准坐标 | 9,993,214 | 2,219 | 0 | 2 | 1,984 |
| 第九轮 | 同样坐标，四组 DOWN/MOVE 提前 22 ms | **10,002,213** | **2,221** | **0** | **0** | **2,221** |

在第九轮的基础上，QHD 第七局对普通镜头下八对高到低双蛇重新投影，调整 342 条触点记录的空间位置，再单独修正四枚外侧下落蛇首个 DOWN 的横坐标。全曲仍有 12,396 条派发，指号、动作、时刻及顺序均沿用第九轮。重建的每一条记录均与 QHD 第七局实际发送日志中的谱面时刻、指号、动作、触点表面及横纵坐标一致。[普通镜头双蛇](docs/ordinary-forks.md) · [外侧蛇首点和测量值](docs/outer-arc-heads.md)

两局都允许同色蛇轨跨过唯一的 2 ms 断点沿用原指号。第九轮的 12,396 条实际派发依次与屏幕轨迹核对，含 1,427 次按下、9,542 次移动和 1,427 次抬起，结束时无活动触点。游戏给长按和蛇轨计入多个判定点，所以整局包含 2,221 个游戏判定。用先前的同谱录像作参考，本局还根据已观测的音符运动微调音频时钟。[分叉标定与时间修正](docs/fork-calibration.md) · [原始数值标定](examples/calibration/testify-wide-forks.json) · [同谱视觉时钟](flyarcaea/realtime/aff_visual_clock.py)

此前使用同一份基线屏幕轨迹的三次实际演奏均取得 TRACK COMPLETE。

| 得分 | PURE | FAR | LOST | 最大连击 |
| ---: | ---: | ---: | ---: | ---: |
| **9,993,213** | 2,219 | 0 | 2 | 1,984 |
| 9,979,696 | 2,216 | 0 | 5 | 1,196 |
| **9,975,199** | 2,215 | 0 | 6 | 1,285 |

三局各记录到 1,428 次实际按下，结束时全部触点已释放。

其中 9,993,213 分的基线局使用 Android Emulator 37.4.2、RTX 5080、3840 × 2160 设备画面和 1280 × 720 采集。游戏图层在开场、中段、后段的九次采样均值为 59.0–59.5 FPS。从首个到最后一个触控动作，录像约 174.6 秒，共 9,986 帧，平均 57.18 FPS。全部 12,397 个已发送动作的指号、预定时刻和坐标都与冻结轨迹逐项一致，实际发送相对排程的延迟 P95 为 2.81 ms。同一轮调试里，1440p 采集曾在谱面 96.4 秒因缺少新画面而停止派发。

### 用自己的素材重放 AFF 刺激

下例在项目根目录执行。把有权使用的目录清单、脉冲特征缓存、冻结读出、触点接续读出和 16:9 屏幕标定分别放在命令指定的位置。采用相同的原始素材和冻结参数时，可复验历史 Testify BYD 屏幕轨迹，SHA-256 为 `843fe6c52d6756e59e217a7bcedabd1600cf5030d4a0e4717a04f66aac0ec46e`。这份轨迹含 1,428 次按下、9,541 次移动和 1,428 次抬起。实际对局还需要同步到歌曲开头和设备触控时钟。

```sh
uv run --no-sync python -m flyarcaea.mixed_training replay --catalog data/charts/catalog.json --chart testify:3 --cache data/features --model data/model --binding-model data/bindings.json --map data/screen-map.json --screen-trace --wide-camera-16x9 --out output/testify
uv run --no-sync python -m flyarcaea play-android output/testify/screen-trace.json --dry-run
```

读取自己的谱面集合生成特征用 `mixed_training cache`。冻结读出可由 `mixed_training train`、`mixed_training train-bindings --include-floor-taps` 训练。划分文件包含 `train`、`validation`、`test` 三个键，各自对应曲目与难度标识的列表，例如 `testify:3`。三个集合的歌曲和谱面哈希必须互斥。不同训练集生成的读出通常会产生不同的触点轨迹。[训练及回放入口](flyarcaea/mixed_training.py)

### 复核第九轮轨迹与现场入口

将相同来源的输入换成下列本地路径，先生成带 2 ms 续接的原始屏幕轨迹，再按冻结触点的生命周期选出四对反向分叉，应用 22 ms 提前量。对第八轮去掉 `--advance-ms 22`。配套标定只包含数字和谱面散列。两个条件都已逐事件复现存档，对应事件数均为 12,396。[校准规格和单组选项](docs/fork-calibration.md)

```sh
uv run --no-sync python -m flyarcaea.mixed_training replay --catalog data/charts/catalog.json --chart testify:3 --cache data/features --model data/model --binding-model data/bindings.json --map data/screen-map.json --screen-trace --wide-camera-16x9 --continue-two-ms-gaps --out output/testify-gap2
uv run --no-sync python -m flyarcaea.fork_calibration output/testify-gap2/screen-trace.json examples/calibration/testify-wide-forks.json --chart data/charts/testify/3.aff --advance-ms 22 --out output/testify-pm/screen-trace.json
uv run --no-sync python -m flyarcaea.realtime.aff_perform check --aff data/charts/testify/3.aff --trace output/testify-pm/screen-trace.json --music data/testify.ogg --timing data/timing.json --guest-clock data/device-clock.json --serial emulator-5554
```

### 重建 QHD 第七局

接着使用上一步的第九轮屏幕轨迹，以及最初回放写出的 `output/testify-gap2/touch-trace.json`。下面两步分别处理普通镜头的八对双蛇和四枚外侧蛇的首个触点，结尾的 `check` 可离线检查最终轨迹、AFF、音频和时钟标定。四处独立的横坐标来自同谱录像中的标记中心。[数值配置](examples/calibration/testify-outer-arc-heads.json)

```sh
uv run --no-sync python -m flyarcaea.ordinary_forks output/testify-pm/screen-trace.json output/testify-gap2/touch-trace.json data/charts/testify/3.aff --expect-pairs 8 --out output/testify-ordinary/screen-trace.json
uv run --no-sync python -m flyarcaea.outer_arc_heads output/testify-ordinary/screen-trace.json output/testify-gap2/touch-trace.json data/charts/testify/3.aff examples/calibration/testify-outer-arc-heads.json --side both --out output/testify-qhd/screen-trace.json
uv run --no-sync python -m flyarcaea.realtime.aff_perform check --aff data/charts/testify/3.aff --trace output/testify-qhd/screen-trace.json --music data/testify.ogg --timing data/timing.json --guest-clock data/device-clock.json --serial emulator-5554
```

公开现场入口 `aff_perform` 集成选曲、开局、音频对齐、可选的同谱视觉参考、触控派发与录制。公开入口已通过离线资源检查、真实存档音频对时和模拟停止／释放测试。R9 与 QHD 第七局的实机 PM 均由本地实验现场控制器执行，成绩取自游戏原生结算卡。公开入口自身的独立实机 PM 仍待验证。完整开局命令、录制产物和测量条件见模块说明。[AFF 现场演奏与录制](flyarcaea/realtime/AFF_PLAY.md)

## 继续使用

- 查看如何把 RGB 图像与 PCM 转为视觉目标、起音和时机估计。[感知模块](flyarcaea/perception/README.md)
- 查看如何从 HUD 提取可见判定，以及相邻物件同时出现时如何保留歧义。[判定模块](flyarcaea/judgement/README.md)
- 回放自有录像，或在自己的离线 Android 模拟器上观察和控制。[实时控制器](flyarcaea/realtime/README.md)
- 用独立 Android 校准场测量从按下到应用回调与视频回执的延迟。可从仓库内的源代码生成场景和测试图案。[校准场说明](examples/android-calibration/README.md)

## 数据与第三方来源

原创代码及原创演示采用 Apache License 2.0。下载的连接组和另行准备的游戏材料各有自己的许可和引用要求。[项目许可](LICENSE) · [第三方来源与许可](THIRD_PARTY.md)

- 连接组来自 FlyWire 联盟的成体果蝇脑重建和细胞注释。本项目读取 Eon Systems 发布的 v783 处理图，固定到提交 `72b04ce1436cd2a6d864bfac7d278e3a168a6d4a`。模型动力学参考 Shiu 等的整脑计算模型。下载数据时请遵循上游项目的许可、引用和使用条件。[Dorkenwald 等的连接组论文](https://doi.org/10.1038/s41586-024-07558-y) · [Schlegel 等的细胞注释论文](https://doi.org/10.1038/s41586-024-07686-5) · [Eon Systems 数据与实现](https://github.com/eonsystemspbc/fly-brain) · [Shiu 等的模型论文](https://pubmed.ncbi.nlm.nih.gov/39358519/)
- Android 音视频与触控传输面向 Genymobile 的 scrcpy 3.3.4 协议。设备实验需要自行准备匹配版本的服务端、Android SDK Platform Tools 和可监督的离线模拟器。[scrcpy 3.3.4](https://github.com/Genymobile/scrcpy/releases/tag/v3.3.4)
- Arcaea 是 lowiro 的游戏。请自行准备有权使用的游戏安装、商业谱面、音乐、录像和界面模板。原创演示使用仓库内的 `demo.aff`。视觉模型路径和设备专用标定见各模块说明。[Arcaea 官网](https://arcaea.lowiro.com/)
- 本次代码整理、轨迹核验和文档编写使用 OpenAI Codex 协作完成。游戏内判定与结算由 Arcaea 产生。设备采集和触控传输使用 scrcpy；原始媒体包由本项目的录制适配器归档。[数据与工具归属](THIRD_PARTY.md) · [录制适配器](flyarcaea/realtime/aff_record.py)

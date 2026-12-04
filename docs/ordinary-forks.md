# 普通镜头下的高到低双蛇投影

`flyarcaea.ordinary_forks` 用于 16:9 固定普通镜头的局部校准。它从本地 AFF 找出一对中央高位向左右低位分开、随后在同色外端停留的彩蛇。再从配套的冻结神经轨迹取出两个完整指号的原始世界坐标，将其逐条投影到屏幕。触点的按下、移动、抬起、指号、时间与输出顺序均沿用输入屏幕轨迹。

## 用自己的文件运行

输入为同一谱面的 AFF、版本 1 的 `screen-trace.json` 及 `flywire-chart-space` 格式的 `touch-trace.json`。后者是混合神经回放生成的世界坐标读出。下面的 `8` 是 Testify BYD 的预期匹配数。在其他有独立标定的谱面上，根据核验过的形态填写相应数量。

```sh
python -m flyarcaea.ordinary_forks local/r9/screen-trace.json local/r9/touch-trace.json local/testify/3.aff --expect-pairs 8 --out local/ordinary/screen-trace.json
python -m unittest flyarcaea.test_ordinary_forks flyarcaea.test_arc_projection -v
```

可加 `--motor-sha256` 和原世界坐标文件的 SHA-256，核验该次神经读出的原始字节。程序始终核对 AFF 字节与两个输入各自声明的谱面 SHA-256。输出写入独立路径，`report.ordinary_forks` 给出匹配到的谱面起点、左右指号、所选和实际改动的事件数量及世界坐标文件散列。[相关高位分叉标定](fork-calibration.md)

## 适用形态与几何

同一 timing group 的青、红两根直蛇需同时自 AFF `(0.5,1)` 开始，经过 80–90 ms 分别到达 `(-0.25,0)`、`(1.25,0)`，各自恰好续接一条静止同色蛇。宽化与过渡镜头会排除相应时间段。每个物件必须对应一条从中央至该侧的冻结神经触点，DOWN 与谱面起点相差小于 12 ms，UP 与该侧静止段结束相差小于 40 ms。两条轨迹的每个入选事件必须有唯一对应的世界坐标、原普通镜头映射和完整的 DOWN→MOVE→UP 生命周期。匹配数量、散列、源坐标、事件时序或屏幕范围不符合要求时，生成失败。

投影使用项目独立实现的针孔相机。普通镜头的垂直视场角为 50°，俯角为 `atan(1/2)`，相机距判定平面与相机高度均为 9 个世界单位。角度与场地参数与本地 ArcCreate 参考的 16:9 普通视角相符。以 1280×720 换算，中央高点为 `(640.00,288.18)`，左、右低端为 `(216.73,567.85)` 和 `(1063.27,567.85)`。中间每条 MOVE 也使用神经输出的实际世界坐标。自定义相机、摇镜、其他纵横比以及游戏内部判定宽度需单独标定。[投影函数](../flyarcaea/arc_projection.py)

Testify BYD 的冻结输入匹配八对双蛇、十六条指号生命周期，共 342 个空间位置。整曲有 1,427 次 DOWN、9,542 次 MOVE、1,427 次 UP。与原几何候选的 12,396 条完整事件逐条一致。该核验给出同一输入的离线可复现性。[命令实现](../flyarcaea/ordinary_forks.py)

若同时使用外侧下落蛇的首点标定，可将本命令的输出作为下一步输入。两种方法在本次谱面上选择不同触点。[外侧蛇首点校准](outer-arc-heads.md)

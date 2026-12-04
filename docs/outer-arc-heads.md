# 校准外侧下落蛇的首个按下位置

`flyarcaea.outer_arc_heads` 只处理经本地 AFF、冻结神经读出与原屏幕点共同确认的彩蛇。对每个入选触点，仅将首个 DOWN 的横坐标替换为标定值。`--side right`、`left`、`both` 分别启用右侧、左侧或全部目标，缺省为 `both`。

```sh
python -m flyarcaea.outer_arc_heads local/ordinary/screen-trace.json local/r9/touch-trace.json local/testify/3.aff examples/calibration/testify-outer-arc-heads.json --side right --out local/ordinary-right/screen-trace.json
python -m flyarcaea.outer_arc_heads local/ordinary/screen-trace.json local/r9/touch-trace.json local/testify/3.aff examples/calibration/testify-outer-arc-heads.json --side both --out local/ordinary-both/screen-trace.json
python -m unittest flyarcaea.test_outer_arc_heads -v
```

`local/ordinary` 为普通镜头八对双蛇的校准输出。若需单独测量四个外侧首点，可以直接传入原屏幕轨迹。每条命令使用同一份原始世界坐标 `touch-trace.json`。输出的 `report.outer_arc_heads.targets` 给出实际行号（从零起）、指号、谱面时刻和替换前后的归一化横坐标。[普通镜头双蛇](ordinary-forks.md) · [数值标定](../examples/calibration/testify-outer-arc-heads.json)

| 冻结 DOWN（谱面 ms） | 下落彩蛇起点（AFF ms） | 邻近内侧天键（AFF ms） | 1280×720 下旧 x → 新 x |
| ---: | ---: | ---: | --- |
| 111905 | 111909 | 112021 | 235 → 138 |
| 121342 | 121347 | 121459 | 1045 → 1136 |
| 159770 | 159773 | 159885 | 1000 → 1078 |
| 160100 | 160110 | 160222 | 280 → 193 |

配置将数值绑定到特定 AFF 和冻结神经文件的 SHA-256。示例同时列出神经文件原始 Windows 行尾的散列，以及同一内容使用 LF 行尾时的散列，便于在两种平台复现。每项须从有色、定 x、`sisi` 型高到低蛇出发，在同一 timing group、同一侧及同一高度恰有指定时间的内侧天键。然后核对完整的原神经触点生命周期、至少一个 MOVE、起终点世界坐标、原屏幕起点与实际首触时刻。选择左右任一子集时仍校验整张配置表，冲突或输入不符会终止生成。

这些横坐标来自同谱 1280×720 控制画面中的标记中心，程序在归一化屏幕坐标中工作。它们针对的是邻近独立高天键出现之前的外侧蛇头。后续 MOVE 仍使用原世界轨迹的既有屏幕输出，UP 和所有动作时刻也沿用输入。更换谱面、读出模型、摄像机或画幅时须另行测量。

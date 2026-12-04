# 高位双蛇触点标定

`python -m flyarcaea.fork_calibration` 对已有的屏幕触点回放做离线后处理。它查找同一高度、近乎同时从中央向两侧展开的两根手指，校准它们的横向范围和高度。可选的运动提前量作用于选定手指的 DOWN 和 MOVE。UP 保留原有时刻。

## 从原始屏幕轨迹生成候选

先用同一读出模型、物理绑定、`--continue-two-ms-gaps`、`--screen-trace`、`--wide-camera-16x9` 及已校准的 `--map` 生成原始 `screen-trace.json`。以下为 16:9、1280×720 输入标定的 Testify BYD 示例，谱面由操作者在本地提供。

```powershell
python -m flyarcaea.fork_calibration local/gap2/screen-trace.json examples/calibration/testify-wide-forks.json --chart local/testify/3.aff --out local/calibrated/screen-trace.json
python -m flyarcaea.fork_calibration local/gap2/screen-trace.json examples/calibration/testify-wide-forks.json --chart local/testify/3.aff --advance-ms 22 --out local/lead22/screen-trace.json
```

每次从最初的、带 2 ms 续接的屏幕轨迹生成一个输出文件。输出保留其他事件和原有元数据，并在 `report.fork_calibration.pairs` 中记录按时间排列的配对、实际指号、初始 DOWN 时刻和每组提前量。使用以目录为输入的播放器时，将原始的 `report.json` 和 `touch-trace.json` 放在相应输出目录。模型、神经读出和游戏数据由原实验提供。

| 参数 | 含义 |
| --- | --- |
| `--pairs 2 4` | 只校准第 2、4 组，按一对中较早的 DOWN 排序，从 1 编号。省略时校准所有匹配。 |
| `--advance-ms 22` | 将选中的 DOWN 和 MOVE 的轨迹时刻 `t_ms` 提前 22 ms。该时刻相对于谱面时钟。缺省为 0。 |
| `--advance-pairs 4` | 只对第 4 组提前。其余已选组仍进行几何校准。省略时所有已校准组采用相同提前量。 |
| `--chart chart.aff` | 读取本地文件并核对 SHA-256。每次处理还会核对输入轨迹记录的谱面 SHA-256 与标定文件。 |

## 配对条件与标定

识别按物理指号重建 DOWN 到 UP 的完整生命周期。示例要求两个不同指号、均在空中，开始横坐标为 0.5（容差 0.000001），全段高度在 0.3623333 ± 0.008，持续超过 120 ms。两根手指起点相隔小于 12 ms，在时间上有重叠，且最终横坐标分别接近 0.21875、0.78125（容差 0.008）。平行同向、超出高度、配对不唯一或实际匹配数不等于配置值时，不能把相应歧义当作有效双蛇。示例谱面预期四组。

1280×720 的实测水平端点从 280/1000 px 标定为 184/1096 px。以画面中心为原点，将水平偏移乘以 912/720，纵坐标固定为 290/720。所有模板数值均在配置文件中，可为其他有独立标定的轨迹使用另一个配置。处理前后检查有限值、归一化坐标、指号、非负时间、生命周期及活动触点上限。提前后同指时序相交或坐标越界会使输出失败。建议将新输出保存在独立路径。

## 已核验范围

用上述两条命令对应的参数，从相同的续接轨迹出发，各自生成 12,396 条事件。每个时间、指号、相位、坐标、表面及事件顺序均与相应的原始回放一致。实验中，仅校准几何的一局得到 9,993,214，2,219 PURE、0 FAR、2 LOST；四组同时提前 22 ms 的一局得到 10,002,213，2,221 PURE、0 FAR、0 LOST，最大连击 2,221。这是同一谱面和本机设置下的两次游戏结算。选择部分组或换显示与时钟条件后，应保留单独的核验记录。

可运行 `python -m unittest flyarcaea.test_fork_calibration -v` 执行合成测试，测试自行建立形态、异常输入和临时输出文件。

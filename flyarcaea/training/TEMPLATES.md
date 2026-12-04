# 本地选曲与结算识别模板

安装项目的 `realtime` 依赖后，可以在没有模拟器的电脑上检查模板。将自己有权使用的文件放在项目的 `data/recognition-templates/`，或通过 `FLYARCAEA_TEMPLATE_DIR` 指定已有目录。模板留在本地。

```powershell
$env:FLYARCAEA_TEMPLATE_DIR = "D:\my-templates"
python -m flyarcaea.training template-status
```

命令打印 JSON。每个文件有 `ready`、`missing`、`invalid` 三种状态，`features` 汇总各功能依赖。检查涵盖文件读取、像素尺寸和对比度，实际识别质量需用自己的截图验证。运行中的识别器会根据文件大小和修改时间重新加载更换后的模板。

## 文件规格

为 1280 像素宽的参考游戏画面制作灰度 PNG。按比例缩放后再裁切菜单文字或控件，保留目标在矩形中心的位置。匹配器用命中模板的中心作为点击坐标。字形表按规定顺序横向无间隔拼接，每格独立归一到指定尺寸，亮笔画在暗底上。空白或纯色图块无效。

| 文件 | 宽 × 高 | 用途 |
| --- | --- | --- |
| `menu-past.png` | 39 × 20 | 左上 PAST 档位标签 |
| `menu-present.png` | 74 × 20 | 左上 PRESENT 档位标签 |
| `pack-header.png` | 50 × 26 | 上部曲包标题区的固定标记 |
| `selected-start.png` | 136 × 38 | 展开选中行的 Start 控件 |
| `random-button.png` | 32 × 40 | 列表中的随机选曲控件 |
| `menu-digits.png` | 260 × 36 | 等级字形 0–9，每格 26 × 36 |
| `level-2468.png` | 104 × 36 | 选中行的可选变体 2、4、6、8，每格 26 × 36 |
| `score-digits.png` | 320 × 44 | 结算总分的字形 0–9，每格 32 × 44 |
| `grade-digits.png` | 320 × 44 | 结算 PURE、FAR、LOST 计数的字形 0–9，每格 32 × 44 |

## 可用功能

- 识别歌曲菜单需要前三个固定标记。能找到 Start 时才读取选中行；等级需要选中行和左上对应档位读数一致。缺少必要图块时，该控件或字段返回空值。
- 自动重玩需要前三个标记、Start 和基础等级字形，共五个文件。自动随机选曲还需要随机按钮图块。缺文件或尺寸无效时，`training run` 会在访问设备之前列出需要补齐的文件。
- 结算读取原本使用 Windows 英文 OCR。缺少一个结算字形表时，对应字段仍可用满足格式与场景校验的 OCR 数字。无法完整确认时，该帧没有结算读数。已提供字形且与 OCR 发生冲突时，同样保留歧义。
- `training inspect` 的结果带有模板状态。仅需查看本地素材时使用 `template-status`。

公开测试运行时自行绘制控件纹理与数字，覆盖选中行、点击坐标、等级和无法识别的状态。可选的已知画面回归使用与既有参考相符的本地资料。其中 `fixtures/present-level-suffix.png` 位于模板目录之下，要求尺寸 150 × 138，横向是选中行和左上角徽标，纵向是两次已知的选曲状态。`FLYARCAEA_BE_THERE_RESULT` 可以指向已知的 Be There 结算画面，预期总分 4,267,943，PURE 317、FAR 42、LOST 433。这两项不会影响普通运行。

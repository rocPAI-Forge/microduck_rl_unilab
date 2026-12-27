# 已发布策略合集索引

UniLab 训练的 MicroDuck ONNX **权威归档**：

**[alexhegit/microduck-policies](https://huggingface.co/alexhegit/microduck-policies)**

旧的「一策一仓」（如 `alexhegit/microduck-sprint-dense2-rocm`）仍保留，方便 Arena 排行榜链接。日常下载与引用请优先用合集仓路径。

比赛成绩与上榜历史见 [`ARENA.md`](ARENA.md)。本文是**归档索引**，不是计分板。

## 命名规则

```text
{stem}-{servo}-{trainer}-v{N}
```

| 字段 | 含义 | 示例 |
|---|---|---|
| `stem` | 做什么 | `sprint-dense2`、`sitstand`、`pirouette180` |
| `servo` | 电机 / BAM | `xl330`（原版 Pollen）、`hd1910`（FT） |
| `trainer` | 训练栈 | 现为 `unilab`；以后可能有 `isaac` / `mjwarp` |
| `vN` | 同组合的版本 | `v1`、`v2` |

旧 Hub 名里的 `*-rocm` 表示「在 ROCm 上用 UniLab、对着 **xl330** 参数训」。合集 ID 去掉 `rocm`，写成 `-xl330-unilab-`。

下载：

```text
https://huggingface.co/alexhegit/microduck-policies/resolve/main/policies/{id}/{id}.onnx
```

机器可读目录：[Hub `manifest.json`](https://huggingface.co/alexhegit/microduck-policies/blob/main/manifest.json)。  
旧仓对照：[Hub `LEGACY_REDIRECTS.md`](https://huggingface.co/alexhegit/microduck-policies/blob/main/LEGACY_REDIRECTS.md)。

英文版：[POLICIES_HUB.md](POLICIES_HUB.md)。

## 本仓相关（xl330）

下表策略主要在本仓库 `microduck_rl_unilab` 中训练/导出，电机字段为 `xl330`。

| 合集 ID | 用途 | 本仓来源（常见） | 旧 Hub 镜像 |
|---|---|---|---|
| [`sprint-dense2-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-dense2-xl330-unilab-v1) | Arena sprint-2m | [`examples/dense_sprint/`](../examples/dense_sprint/) | [`microduck-sprint-dense2-rocm`](https://huggingface.co/alexhegit/microduck-sprint-dense2-rocm) |
| [`sprint-race-straight-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-race-straight-xl330-unilab-v1) | Arena sprint（`-rocm` 权重） | [`examples/sprint_race_straight/`](../examples/sprint_race_straight/) 等 | [`microduck-sprint-race-straight-rocm`](https://huggingface.co/alexhegit/microduck-sprint-race-straight-rocm) |
| [`sprint-race-straight-xl330-unilab-v2`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-race-straight-xl330-unilab-v2) | 另一份 sprint 权重 | 同系列 | [`microduck-sprint-race-straight`](https://huggingface.co/alexhegit/microduck-sprint-race-straight) |
| [`sprint-straight-cmd-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-straight-cmd-xl330-unilab-v1) | 速度可控冲刺 | [`examples/sprint_straight_cmd/`](../examples/sprint_straight_cmd/) | [`microduck-sprint-straight-cmd`](https://huggingface.co/alexhegit/microduck-sprint-straight-cmd) |
| [`sprint-stand-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-stand-xl330-unilab-v1) | 行走 + 原地站立 | [`examples/sprint_stand/`](../examples/sprint_stand/) | [`microduck-sprint-stand`](https://huggingface.co/alexhegit/microduck-sprint-stand) |
| [`sprint-head-upright-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-head-upright-xl330-unilab-v1) | 收头冲刺 | [`examples/sprint_head_upright/`](../examples/sprint_head_upright/) | [`microduck-sprint-head-upright`](https://huggingface.co/alexhegit/microduck-sprint-head-upright) |
| [`hill-dense2-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/hill-dense2-xl330-unilab-v1) | Arena 爬坡 | [`examples/dense_hill/`](../examples/dense_hill/) 等 | [`microduck-hill-dense2-rocm`](https://huggingface.co/alexhegit/microduck-hill-dense2-rocm) |
| [`hill-race-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/hill-race-xl330-unilab-v1) | Arena 爬坡（`-rocm`） | [`examples/hill_race/`](../examples/hill_race/)、[`hill_v2/`](../examples/hill_v2/) | [`microduck-hill-race-rocm`](https://huggingface.co/alexhegit/microduck-hill-race-rocm) |
| [`hill-race-xl330-unilab-v2`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/hill-race-xl330-unilab-v2) | 另一份 hill 权重 | 同系列 | [`microduck-hill-race`](https://huggingface.co/alexhegit/microduck-hill-race) |
| [`heist-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/heist-xl330-unilab-v1) | Sock Heist | [`examples/heist/`](../examples/heist/) | [`microduck-heist`](https://huggingface.co/alexhegit/microduck-heist) |
| [`heist-stopgo-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/heist-stopgo-xl330-unilab-v1) | Heist 停走 | [`examples/heist_v2/`](../examples/heist_v2/) 等 | [`microduck-heist-stopgo-rocm`](https://huggingface.co/alexhegit/microduck-heist-stopgo-rocm) |
| [`heist-peak-hunt-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/heist-peak-hunt-xl330-unilab-v1) | Heist peak-hunt | [`examples/heist_peak_hunt/`](../examples/heist_peak_hunt/) | [`microduck-heist-peak-hunt-rocm`](https://huggingface.co/alexhegit/microduck-heist-peak-hunt-rocm) |
| [`roller-sprint-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/roller-sprint-xl330-unilab-v1) | 轮式冲刺 | [`examples/roller_sprint/`](../examples/roller_sprint/)、[`roller_v4/`](../examples/roller_v4/) | [`microduck-roller-sprint`](https://huggingface.co/alexhegit/microduck-roller-sprint) |
| [`tug-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/tug-xl330-unilab-v1) | 拔河（`-rocm`） | [`examples/tug/`](../examples/tug/)、[`tug_v2/`](../examples/tug_v2/) | [`microduck-tug-rocm`](https://huggingface.co/alexhegit/microduck-tug-rocm) |
| [`tug-xl330-unilab-v2`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/tug-xl330-unilab-v2) | 另一份 tug 权重 | 同系列 | [`microduck-tug`](https://huggingface.co/alexhegit/microduck-tug) |
| [`sitstand-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sitstand-xl330-unilab-v1) | 坐下/站起 | [`examples/sitstand/`](../examples/sitstand/) | [`microduck-sitstand`](https://huggingface.co/alexhegit/microduck-sitstand) |
| [`roulade-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/roulade-xl330-unilab-v1) | 前滚翻 | [`examples/roulade/`](../examples/roulade/) | [`microduck-roulade`](https://huggingface.co/alexhegit/microduck-roulade) |
| [`domino-ducks-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/domino-ducks-xl330-unilab-v1) | Got a Talent | [`examples/tumble/`](../examples/tumble/) 等 | [`microduck-domino-ducks`](https://huggingface.co/alexhegit/microduck-domino-ducks) |

本地路径是常用训练/导出目录；Hub 上的 ONNX 可能是做过 Arena remap 的导出。有疑义时用 Hub `manifest.json` 里的 SHA-256 核对。

## 相关：HD1910（另一训练仓）

FT / HD1910 策略在 **`microduck_ft_unilab`** 训练，但仍收在同一合集仓：

| 合集 ID | 用途 |
|---|---|
| [`walk-sim-v1-hd1910-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/walk-sim-v1-hd1910-unilab-v1) | HD1910 行走基线 |
| [`walk-wet-yaw-trim-hd1910-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/walk-wet-yaw-trim-hd1910-unilab-v1) | wet-yaw-trim 候选 |
| [`pirouette180-hd1910-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/pirouette180-hd1910-unilab-v1) | DancePirouette180 |
| [`pirouette360-hd1910-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/pirouette360-hd1910-unilab-v1) | DancePirouette360 |

## 维护

- **权威列表：** Hub 上的 `manifest.json`（含哈希）。
- **本文：** 方便本仓贡献者跳转；有新导出进合集时再更新行。
- Arena 条目名里的 `*-rocm` **不是**电机字段，引用请用合集 ID。

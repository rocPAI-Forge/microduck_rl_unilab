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

| 合集 ID | 用途 | 本仓来源（SHA-256 一致） | 旧 Hub 镜像 |
|---|---|---|---|
| [`sprint-dense2-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-dense2-xl330-unilab-v1) | Arena sprint-2m | [`examples/dense_sprint2/`](../examples/dense_sprint2/) | [`microduck-sprint-dense2-rocm`](https://huggingface.co/alexhegit/microduck-sprint-dense2-rocm) |
| [`sprint-race-straight-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-race-straight-xl330-unilab-v1) | Arena sprint（`-rocm` 权重） | [`examples/dense_sprint3/`](../examples/dense_sprint3/) | [`microduck-sprint-race-straight-rocm`](https://huggingface.co/alexhegit/microduck-sprint-race-straight-rocm) |
| [`sprint-race-straight-xl330-unilab-v2`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-race-straight-xl330-unilab-v2) | Arena sprint，早于 v1 | [`examples/sprint_race_v2/`](../examples/sprint_race_v2/) | [`microduck-sprint-race-straight`](https://huggingface.co/alexhegit/microduck-sprint-race-straight) |
| [`sprint-straight-cmd-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-straight-cmd-xl330-unilab-v1) | 速度可控冲刺 | [`examples/sprint_straight_cmd/`](../examples/sprint_straight_cmd/)（仓内无 ONNX） | [`microduck-sprint-straight-cmd`](https://huggingface.co/alexhegit/microduck-sprint-straight-cmd) |
| [`sprint-stand-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-stand-xl330-unilab-v1) | 行走 + 原地站立 | [`examples/sprint_stand/`](../examples/sprint_stand/) | [`microduck-sprint-stand`](https://huggingface.co/alexhegit/microduck-sprint-stand) |
| [`sprint-head-upright-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-head-upright-xl330-unilab-v1) | 收头冲刺 | [`examples/sprint_head_upright/`](../examples/sprint_head_upright/)（仓内无 ONNX） | [`microduck-sprint-head-upright`](https://huggingface.co/alexhegit/microduck-sprint-head-upright) |
| [`hill-dense2-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/hill-dense2-xl330-unilab-v1) | Arena 爬坡 | [`examples/dense_hill2/`](../examples/dense_hill2/) | [`microduck-hill-dense2-rocm`](https://huggingface.co/alexhegit/microduck-hill-dense2-rocm) |
| [`hill-race-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/hill-race-xl330-unilab-v1) | Arena 爬坡（`-rocm`） | [`examples/hill_v2/`](../examples/hill_v2/) | [`microduck-hill-race-rocm`](https://huggingface.co/alexhegit/microduck-hill-race-rocm) |
| [`hill-race-xl330-unilab-v2`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/hill-race-xl330-unilab-v2) | Arena 爬坡，早于 v1 | [`examples/hill_race/`](../examples/hill_race/) | [`microduck-hill-race`](https://huggingface.co/alexhegit/microduck-hill-race) |
| [`heist-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/heist-xl330-unilab-v1) | Sock Heist | [`examples/heist_v2/`](../examples/heist_v2/) | [`microduck-heist`](https://huggingface.co/alexhegit/microduck-heist) |
| [`heist-stopgo-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/heist-stopgo-xl330-unilab-v1) | Heist 停走 | [`examples/dense_heist2/`](../examples/dense_heist2/) | [`microduck-heist-stopgo-rocm`](https://huggingface.co/alexhegit/microduck-heist-stopgo-rocm) |
| [`heist-peak-hunt-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/heist-peak-hunt-xl330-unilab-v1) | Heist peak-hunt | [`examples/heist_peak_hunt/`](../examples/heist_peak_hunt/) | [`microduck-heist-peak-hunt-rocm`](https://huggingface.co/alexhegit/microduck-heist-peak-hunt-rocm) |
| [`roller-sprint-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/roller-sprint-xl330-unilab-v1) | 轮式冲刺 | [`examples/roller_v4/`](../examples/roller_v4/) | [`microduck-roller-sprint`](https://huggingface.co/alexhegit/microduck-roller-sprint) |
| [`tug-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/tug-xl330-unilab-v1) | 拔河（`-rocm`） | [`examples/tug_v2/`](../examples/tug_v2/) | [`microduck-tug-rocm`](https://huggingface.co/alexhegit/microduck-tug-rocm) |
| [`tug-xl330-unilab-v2`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/tug-xl330-unilab-v2) | 拔河，早于 v1 | [`examples/tug/`](../examples/tug/)（与 `hill-race…v2` 字节相同） | [`microduck-tug`](https://huggingface.co/alexhegit/microduck-tug) |
| [`sitstand-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sitstand-xl330-unilab-v1) | 坐下/站起 | [`examples/sitstand/`](../examples/sitstand/) | [`microduck-sitstand`](https://huggingface.co/alexhegit/microduck-sitstand) |
| [`roulade-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/roulade-xl330-unilab-v1) | 前滚翻 | [`examples/roulade/`](../examples/roulade/) | [`microduck-roulade`](https://huggingface.co/alexhegit/microduck-roulade) |
| [`domino-ducks-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/domino-ducks-xl330-unilab-v1) | Got a Talent | [`examples/tumble/`](../examples/tumble/) | [`microduck-domino-ducks`](https://huggingface.co/alexhegit/microduck-domino-ducks) |
| [`last-pirouette-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/last-pirouette-xl330-unilab-v1) | Got a Talent 合成策略（站立、走路、前滚翻、360） | [`examples/pirouette_finale/`](../examples/pirouette_finale/) | [`microduck-last-pirouette`](https://huggingface.co/alexhegit/microduck-last-pirouette) |
| [`pirouette-soloist-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/pirouette-soloist-xl330-unilab-v1) | Got a Talent 合成策略（站立 + 两个旋转） | [`examples/pirouette_troupe/`](../examples/pirouette_troupe/) | [`microduck-pirouette-soloist`](https://huggingface.co/alexhegit/microduck-pirouette-soloist) |
| [`hill-dense-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/hill-dense-xl330-unilab-v1) | Arena 爬坡，1.389 s | [`examples/dense_hill/`](../examples/dense_hill/) | — |
| [`sprint-cont-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-cont-xl330-unilab-v1) | Arena sprint-2m，1.398 s | [`examples/sprint_v4/`](../examples/sprint_v4/) | — |

来源列按 SHA-256 与各目录的 `deploy/policy.onnx` 核对过。

`sprint-race-straight`、`hill-race`、`tug` 的 v1 是**较新**的权重：首次归档时 v1 取自 `-rocm` 仓，v2 取自更早的非 `-rocm` 仓。ID 不再改动，下一版从 v3 起，之后数字越大越新。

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
- **发布新版：** `scripts/arena_publish.py --policy-id <id>`，见 [`ARENA.md`](ARENA.md#publish)。同一 ID 不会更换权重，新权重用下一个 `vN`。
- **旧单仓：** 保留不删。榜单条目和 `arena_entries/talent/*.json` 按 commit 引用它们。
- **本文：** 方便本仓贡献者跳转；有新导出进合集时再更新行。
- Arena 条目名里的 `*-rocm` **不是**电机字段，引用请用合集 ID。

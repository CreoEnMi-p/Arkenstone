# Issue #14 多卡规划消融

本次评测使用修复支付锁定和移牌成本后的代码 `956edea`。

正式卡表通过 40/30/20 张发展卡及 10 张贵族的检查。各模型用同一个 #12 Entity-Attention checkpoint 热启动，在同一份包含 8 局、546 个位置的冻结 Gumbel-AZ 回放上更新 24 步。每步抽取 64 个位置，三种网络使用相同抽样顺序。有引导和无引导的 Plan-Attention 共用同一份训练权重。

训练种子为 `42414`。主对照使用独立种子 `140958`，每组 3 个盘面，每个盘面交换双方座次，用 8 次模拟决策。规划最多 3 张牌，beam 宽度 2，引导权重 0.75。双方使用 always-search，固定单一合法动作直接走，关闭残局覆盖和 Gumbel 扰动。分差和胜率均从实验组视角计算，深度以微步为单位，在执行搜索的模拟中统计。

## 胜率、分差与深度

| 实验组与对手 | 胜–负–和 | 胜率 | 平均分差 | 实验组平均 / 最大深度 | 对手平均 / 最大深度 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Entity-Attention 对基线 | 3–3–0 | 50.0% | +0.00 | 1.37 / 4 | 1.37 / 4 |
| + 多卡特征 对基线 | 3–3–0 | 50.0% | -0.33 | 1.33 / 3 | 1.36 / 3 |
| + Plan-Attention 对基线 | 4–2–0 | 66.7% | +1.33 | 1.33 / 3 | 1.34 / 3 |
| + 计划引导搜索 对基线 | 3–3–0 | 50.0% | -1.50 | 1.31 / 3 | 1.32 / 3 |
| 8 次模拟 计划引导对 Plan-Attention | 2–4–0 | 33.3% | -2.00 | 1.35 / 3 | 1.28 / 3 |
| 16 次模拟 计划引导对 Plan-Attention | 2–2–0 | 50.0% | +1.00 | 1.48 / 4 | 1.48 / 4 |

主对照和补充对照各只有 3 对和 2 对，足以复现这批盘面的结果。棋力增益仍待更大规模的独立评测，现有默认策略保持关闭计划模块和计划先验。16 次模拟的补充对照使用独立种子 `140959` 和同一份 Plan-Attention 权重。

## 逐局比分

比分按实验组–对手记录。座次 0 是先手，座次 1 是后手。

| 实验组与对手 | 盘面种子 | 座次 0 | 座次 1 |
| --- | --- | ---: | ---: |
| Entity-Attention 对基线 | `8241771069398395300` | 16–14 | 14–16 |
| Entity-Attention 对基线 | `7979432254533143536` | 6–15 | 15–6 |
| Entity-Attention 对基线 | `1404716773754100466` | 9–18 | 18–9 |
| + 多卡特征 对基线 | `8241771069398395300` | 17–8 | 16–11 |
| + 多卡特征 对基线 | `7979432254533143536` | 5–15 | 9–15 |
| + 多卡特征 对基线 | `1404716773754100466` | 15–11 | 11–15 |
| + Plan-Attention 对基线 | `8241771069398395300` | 18–15 | 15–16 |
| + Plan-Attention 对基线 | `7979432254533143536` | 15–11 | 15–12 |
| + Plan-Attention 对基线 | `1404716773754100466` | 10–15 | 16–12 |
| + 计划引导搜索 对基线 | `8241771069398395300` | 8–16 | 17–13 |
| + 计划引导搜索 对基线 | `7979432254533143536` | 16–18 | 15–11 |
| + 计划引导搜索 对基线 | `1404716773754100466` | 7–15 | 15–14 |
| 8 次模拟 计划引导对 Plan-Attention | `8241771069398395300` | 14–16 | 15–9 |
| 8 次模拟 计划引导对 Plan-Attention | `7979432254533143536` | 5–18 | 11–16 |
| 8 次模拟 计划引导对 Plan-Attention | `1404716773754100466` | 17–12 | 13–16 |
| 16 次模拟 计划引导对 Plan-Attention | `13636546369829615505` | 15–9 | 15–7 |
| 16 次模拟 计划引导对 Plan-Attention | `1252806934855270624` | 12–17 | 10–15 |

## 自博弈与竞技场

用同一正式卡表和 #12 checkpoint 热启动带计划的 Gumbel-AZ。第一波完成 2 局并更新 9 步。从 `last.pt` 恢复后累计完成 4 局，第二波更新 8 步。两波计划价值损失分别为 0.9188 和 1.1002。终评种子为 `958193`，分别完成对 Greedy 和冻结初始快照的换座对局。另用 Rust 推进棋局、Python 执行计划策略，完成了种子 `98590` 的两局换座检查。

## 复现

```powershell
python -m train.plan_ablation --device cpu --checkpoint results/issue12/cuda/best.pt --cards local-data/cards.json --nobles local-data/nobles.json --seed 42414 --train-games 8 --eval-games 6 --simulations 8 --plan-beam 2 --workers 6 --optimizer-steps 24 --output-dir results/issue14/review-ablation
$run = 'results/issue14/review-ablation'
python -m eval.quick_eval --cards local-data/cards.json --nobles local-data/nobles.json --standard-counts --backend python --parallel-games 4 --agent-a hybrid --checkpoint-a "$run/attention.pt" --agent-b hybrid --checkpoint-b "$run/attention.pt" --hybrid-mode always --no-endgame --plan-prior-weight-a 0.75 --simulations 16 --games 4 --seed 140959 --output "$run/guidance-16.json"
```

- 初始 checkpoint SHA-256 `0223aa0994ce62cff5f5743da0c01bb87fbf3125396fc566edea9d112bb576e1`
- 发展卡 SHA-256 `23cd7b9672cb63ab91b02e56076e1e0e01afe69880ecc1e47b09773cefb8e49c`
- 贵族 SHA-256 `1f45d60e0da8dbdb53e27151b2e7897e49d229eabc21fe5fa72f88827cf1f558`

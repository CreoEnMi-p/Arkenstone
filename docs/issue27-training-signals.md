# Issue #27 · Gumbel-AZ 训练信号

`--training-signals` 开启下表的实验设置。原训练命令保留标量价值、SmoothL1 分差、均匀回放和实时权重。

| 设置 | 套件配置 | 独立开关 |
| --- | --- | --- |
| 终局价值 | WDL 交叉熵，推理返回 `P(win) - P(loss)` | `--wdl` / `--no-wdl` |
| 分差 | HL-Gauss，41 桶覆盖归一化分差 `[-2, 2]`，超出范围截到边界 | `--hl-gauss` / `--no-hl-gauss` |
| 归属辅助 | 权重 0.25，适用 Entity/Color-Attention | `--ownership-weight` |
| 回放 | 从最近 `min(已存位置数, floor(4 × N^0.75))` 个位置均匀采样，`N` 为累计写入位置数 | `--replay-window-scale`，0 关闭 |
| EMA | 每次优化器更新后衰减 0.995 | `--ema-decay`，0 关闭 |
| 对手响应 | 0 | `--opp-policy-weight` |
| 搜索值混合 | 0 | `--search-value-weight` |
| 浅搜策略 | 0 | `--fast-policy-weight` |

归属标签以对局结束时的购买、获贵族记录为准，按当时可见实体 ID 对齐。空槽和未知身份的对手暗留牌没有标签，仍未买入的预留牌归为无人获得。对手响应标签是下个对手完整回合的首个实际动作。常规价值监督的 WDL 标签直接取行动者视角的真实终局结果。实验性搜索值只在权重大于零时存入回放。跳过搜索的局面照常学习真实终局结果。

自博弈使用实时权重。周期选模、`best.pt` 和编号快照使用 EMA，辅助训练头只存入 `last.pt` 的训练状态。`--resume` 恢复实时模型、EMA、辅助头、优化器和窗口年龄，并沿用已保存的训练信号设置。回放内容在恢复后沿用原有行为，重新采集并预热。`last.pt` 用于续训，`best.pt` 用于推理及导出。

## 从零训练 50,000 局并导出

以下为 PowerShell 示例。标准卡表保存在本地 `local-data`，验证 ONNX 需要 `onnx` 和 `onnxruntime`。

```powershell
$catalog = @('--cards', 'local-data/cards.json', '--nobles', 'local-data/nobles.json', '--standard-counts')
python -m train.gumbel_az @catalog --backend rust --device cuda --amp --training-signals `
    --num-workers 64 --rust-threads 8 --games-per-wave 100 --waves 500 --eval-every 10 `
    --replay-mmap results/az-50k/replay --output-dir results/az-50k
python -m nn.export_onnx results/az-50k/best.pt results/az-50k/best.onnx --verify @catalog
```

## 固定局数验收

基线使用 `f69ef1d`，从零训练 100 波、每波 100 局。实验臂启用 `--training-signals`。两臂固定训练种子 `27133`、同一卡表、Entity-Attention、64 个并行对局、8 个 Rayon 线程、16/128 次模拟和 25% 深搜比例。每 10 波选模。固定局数比较使用基线 `last.pt` 和实验臂 `wave-0100.pt`。外部竞技场使用实验臂 `best.pt`。

```powershell
$shared = @('--backend', 'rust', '--device', 'cuda', '--amp', '--seed', '27133', '--num-workers', '64',
    '--rust-threads', '8', '--games-per-wave', '100', '--waves', '100', '--eval-every', '10', '--no-final-eval')
# 在基线 checkout 运行第一条命令。目录参数使用同一批结果的绝对路径。
python -m train.gumbel_az @catalog @shared --keep-last 0 --output-dir $baselineRun
python -m train.gumbel_az @catalog @shared --keep-last 1 --training-signals --output-dir $experimentRun
python -m eval.training_ablation @catalog --backend rust --device cuda --amp --rust-threads 8 --seed 27501 `
    --pairs 1024 --simulations 16 --checkpoint "$experimentRun/wave-0100.pt" --baseline "$baselineRun/last.pt" `
    --output-dir $ablationRun
python -m eval.splendor_zero_adapter @catalog --splendor-zero $splendorZero --checkpoint "$experimentRun/best.pt" `
    --opponent l2 --opponent-simulations 64 --simulations 16 --pairs 200 --seed 27800 --rng-seed 27900 `
    --output $arenaReport
```

每个盘面的两局合成一次顺序似然更新。和局记半分，检验 `H0: ΔElo ≤ 0` 对 `H1: ΔElo ≥ +20`，双侧错误率各 0.05。达到边界后停止统计。Value Brier 与 10 桶 ECE 使用双方各自有实际选着的局面，以 `(value + 1)/2` 对照真实 `胜=1、和=0.5、负=0`，不含强制着。外部竞技场沿用 Splendor-Zero V1 规则和换座配对置信区间。

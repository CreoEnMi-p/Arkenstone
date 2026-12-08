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

## 实测结果

两臂均在 Ryzen 9 7940HX 和 RTX 4070 Laptop 8 GB 上完成 10,000 局，从未训练的 Entity-Attention 开始。实验代码为 `7ff4675`，环境为 PyTorch `2.12.0+cu126`、BF16 和 Rust API 3。独立评测种子 `27501` 生成换座盘面，SPRT 在第 **278 对 / 556 局**越过 `+2.996` 上界，LLR 为 **+3.021**。实验臂 333 胜、4 平、219 负，得分率 **60.25%**。该批次实际完成 288 对，统计在首次越界处截断。

| 指标 | 原管线 | 新管线 |
| --- | ---: | ---: |
| 自博弈位置数 | 674,251 | 659,436 |
| 优化器更新步数 | 10,450 | 10,271 |
| 结束时回放采样窗口 | 500,000 | 92,563 |
| Value Brier | 0.18473 | 0.17597 |
| 10 桶 ECE | 0.11050 | 0.06301 |
| 校准位置数 | 18,417 | 16,891 |
| 峰值进程工作集，GiB | 2.59 | 3.14 |
| 峰值采样设备显存，GiB | 2.81 | 2.48 |

Windows 报告进程工作集高水位，`nvidia-smi` 每约 10 秒采样整张卡的显存。新管线的 PyTorch 峰值分配为 0.51 GiB，峰值保留为 1.39 GiB，满足 15.2 GB RAM 和 8 GB VRAM 门槛。基线与实验臂日志分别记录 2,369 和 5,128 秒墙钟时间，中间存在长时间停顿，包括实验臂主机采样同时出现约 49 分钟空档。本次结论按相同局数计算。两臂共用一个训练种子，校准指标来自双方各自实际走到的局面。

实验臂第 100 波 `best.pt` 对 Splendor-Zero L2（64 次模拟）完成 **393 胜、1 平、6 负**，得分率 **98.38%**，200 对 bootstrap 95% CI **[97.0%, 99.5%]**，全部完赛。上游版本为 `f48ce74531acde06b7cdefc4f7dd3683e4cc6304`。实测将同一 Arena 的 `play` 并行分给 4 个 CPU 进程，仍用原顺序分配种子及汇总，先用 2 对盘面核对了与串行 CLI 的逐局结果。

`best.pt` 的 ONNX 保持 `logits` / `value` 两个输出。ONNX Runtime CPU 对照中，最大绝对误差为 logits `2.38e-6`、value `8.05e-7`，合法掩码和 argmax 完全一致。全套 pytest 通过 146 项，含 2 项单独运行的 CUDA 测试。权重、ONNX 和逐局报告保存在本地 `results/issue27/`。

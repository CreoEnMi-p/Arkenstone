# Issue #25 无状态搜索消融

双方共用 Issue #12 的冻结 Entity-Attention 权重、标准 40/30/20 张发展卡和 10 张贵族。每个盘面用同一初始种子换座打两局，每项使用独立的种子流。主试验每步使用 128 次模拟，只有一个合法动作时直接走。关闭残局改着、Gumbel 扰动与静态计划先验，深度计为微步。实验用 Rust 搜索和 RTX 4070 Laptop GPU 的 CUDA BF16 推理。

每组仅更改一个参数。基线的根宽度由合法动作数和预算决定，Q 使用 `c_visit=50`、`c_scale=1.0`、`q_norm=none`，每次模拟独立决定化。候选截断组启用自动上限 12，Q 组改为 `c_scale=0.2`，世界池组设置 `K=8`。世界池为每个根按需从行动者观测生成，根动作的第 n 次模拟使用同一池槽，从该世界的副本开始。

## 试验口径

SPRT 把每个换座对视为独立样本。单局胜、和、负分别得 1、0.5、0 分，取两局平均为配对得分 \(X\)。\(p_0=0.5\)，\(p_1=1/(1+10^{-15/400})\)。每对更新的似然比为 \(1+(p_1-p_0)(X-p_0)/(p_0(1-p_0))\)。这是两个端点 Bernoulli 似然比在区间 \([0,1]\) 上的线性插值，在 \(H_0\) 下其条件期望至多为 1，在 \(H_1\) 下其倒数的条件期望至多为 1。累计对数比达到 \(\pm\log(20)\) 才停止，单项两侧错误率上界各为 0.05。达到对局上限而未越界时记录为证据未决。顺序检验只消耗到首次越界的完整配对。

每项首轮以 128 对为上限。Q 缩放和世界池各自沿相同的配对序列续检到首次越界或 384 对；前 128 对只计一次。另用种子 `250716` 和 16 次模拟单独复核 Q 缩放，上限为 384 对。胜率按胜局除以总局数，分差从实验组视角计算。平均深度对实际搜索的模拟加权。

## 结果

| 单项改动 | 模拟次数 | 换座对数 | 胜–负–和 | 胜率 | 平均分差 | 平均深度（基线 → 实验） | 累计对数比 | SPRT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 候选上限 12 | 128 | 128 | 130–125–1 | 50.78% | +0.30 | 2.322 → 2.370 | +0.058 | 证据未决 |
| Q 缩放 0.2 | 128 | 295 | 367–220–3 | 62.20% | +1.68 | 2.201 → 1.973 | +3.037 | 支持 +15 Elo 备择 |
| 世界池 K=8 | 128 | 269 | 341–195–2 | 63.38% | +1.92 | 2.325 → 2.601 | +3.011 | 支持 +15 Elo 备择 |
| Q 缩放 0.2 | 16 | 384 | 453–313–2 | 58.98% | +1.21 | 1.457 → 1.379 | +2.842 | 证据未决 |

在 128 次模拟时，世界池的平均深度增加 0.276 微步，Q 缩放的胜率提高但平均深度缩短。候选上限达到预设局数时证据未决，继续由 `--auto-candidates` 控制。Q 缩放已通过 128 次预算的门槛，16 次预算复核仍未决，因此 `--c-scale` 保留原默认值 1.0。世界池仍按工单要求默认关闭，通过 `--determinization-pool 8` 启用。静态计划先验默认权重为 0，已标记为废弃实验。

## 验证

`cargo test` 通过 7 项。`pytest` 在 Python 3.12 完成 118 项，包括使用真实 Splendor-Zero 引擎的两项集成测试。两项 CUDA 测试在 CUDA Python 3.11 环境补跑通过。信息隔离测试同时启用和关闭世界池，交换真实对手暗留、打乱未见牌堆后，两种后端均保持相同决策，并检查所有返回动作、概率和访问次数符合合法掩码。另完成 Rust 自博弈和续训、蒸馏及外部竞技场的开关烟雾测试。

## 复现

```powershell
$common = @('--checkpoint', 'results/issue12/cuda/best.pt',
            '--cards', 'local-data/cards.json', '--nobles', 'local-data/nobles.json',
            '--backend', 'rust', '--rust-threads', '8',
            '--device', 'cuda', '--amp',
            '--batch-pairs', '32', '--parallel-games', '64')
python -m eval.search_ablation @common --seed 250714 --simulations 128 --arm candidates --pairs 128 --output-dir results/issue25/candidates
python -m eval.search_ablation @common --seed 250714 --simulations 128 --arm q_scale --pairs 384 --output-dir results/issue25/q-scale
python -m eval.search_ablation @common --seed 250714 --simulations 128 --arm world_pool --pairs 384 --output-dir results/issue25/world-pool
python -m eval.search_ablation @common --simulations 16 --seed 250716 --arm q_scale --pairs 384 --output-dir results/issue25/q-scale-16
```

每组的 `search-ablation.json` 保存逐局座次、比分、深度计数和每对的累计对数比。

- Checkpoint SHA-256 `0223aa0994ce62cff5f5743da0c01bb87fbf3125396fc566edea9d112bb576e1`
- 发展卡 SHA-256 `23cd7b9672cb63ab91b02e56076e1e0e01afe69880ecc1e47b09773cefb8e49c`
- 贵族 SHA-256 `1f45d60e0da8dbdb53e27151b2e7897e49d229eabc21fe5fa72f88827cf1f558`

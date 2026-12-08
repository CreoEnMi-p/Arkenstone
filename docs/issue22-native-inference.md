# Issue #22 原生推理性能

本分支在 Rust 中按行动者可见信息判定残局、计算门控并执行 Greedy 策略。原生评测只在 Python 策略或编码器需要观测时解包。信息集以公开前缀和紧凑状态索引，哈希碰撞继续比较完整字段，行动者私有保留牌独立区分。搜索节点和动作边使用连续存储。

快速评测默认仍用 MT19937。`--search-rng xoshiro` 启用惰性决定化。每棵树预建未见牌池，按需抽取对手暗留与实际翻牌。每层独立随机流保证池内同一个世界在跨候选动作复用时具有一致的翻牌顺序。

## 基准

AMD Ryzen 9 7940HX、GeForce RTX 4070 Laptop 8188 MiB、15.2 GiB RAM。NVIDIA 驱动 566.07，报告支持 CUDA 12.7。运行使用 PyTorch 2.12.0+cu126、CUDA BF16、8 个 Rayon 线程和 1 个 PyTorch 线程。基线与本分支分别编译 release 扩展。固定 12 个盘面并交换座次，共 24 局。两方为 gated Hybrid（每次搜索 32 次模拟）和 Greedy。每次只推进一局，在三种模式间交错运行。

下表是 2 轮完整配对的中位数，耗时单位为 ms。CPU 阶段与解包列为 24 局累计时间。单步平均和 P95 使用 Hybrid 的策略决策耗时。

| 版本 | determination_cpu | step_cpu | infoset_cpu | unpack_wall | 平均单步 | 单步 P95 | 解包次数 | 微步数 | 模拟次数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `7470855`（基线） | 49.77 | 5.67 | 72.76 | 73.53 | 7.94 | 14.60 | 1421 | 1421 | 13472 |
| 本分支 MT19937 | 44.70 | 5.31 | 60.57 | 0.00 | 6.72 | 12.43 | 0 | 1421 | 13472 |
| 本分支 Xoshiro | 23.89 | 5.20 | 60.67 | 0.00 | 6.78 | 12.92 | 0 | 1450 | 13216 |

- `7470855`（基线）的各轮 P95（ms）为 14.36、14.83。
- 本分支 MT19937的各轮 P95（ms）为 12.07、12.80。
- 本分支 Xoshiro的各轮 P95（ms）为 10.69、15.16。

MT19937 与基线的逐局比分、胜负、回合数和策略统计全部一致，平均单步下降 15.3%，P95 下降 14.8%。Xoshiro 的模拟次数不同，决定化时间按每次模拟归一化后下降 51.1%。

## 复现

使用已有标准数据和 checkpoint。下面列出 SHA-256 用于核对输入。

- `local-data/cards.json`（40/30/20 张） `23cd7b9672cb63ab91b02e56076e1e0e01afe69880ecc1e47b09773cefb8e49c`
- `local-data/nobles.json`（10 张） `1f45d60e0da8dbdb53e27151b2e7897e49d229eabc21fe5fa72f88827cf1f558`
- `results/issue10/ppo-deterministic/best.pt` `8d1d1dbb19199c7aabcd432e83d02874e85bf3cc72963f7681857b3ac34a1b4d`

从当前检出重新编译扩展。使用同一条评测命令，分别传入 `mt19937` 和 `xoshiro`。

```powershell
python -m pip install --force-reinstall --no-deps ./rust
python -m eval.quick_eval --backend rust --device cuda --amp --rust-threads 8 --threads 1 `
  --cards local-data/cards.json --nobles local-data/nobles.json --standard-counts `
  --agent-a hybrid --checkpoint-a results/issue10/ppo-deterministic/best.pt --agent-b greedy `
  --hybrid-mode gated --simulations 32 --parallel-games 1 --games 24 --seed 42 `
  --profile --search-rng xoshiro --output results/issue22/xoshiro.json
```

基线使用同一参数和 `7470855` 编译的扩展。该版本在调用 `quick_eval(..., backend=backend)` 前设置 `backend.profile = Counter()`，在返回后从 `backend.profile` 读取同名四项的累计纳秒值和 `unpack_count`。

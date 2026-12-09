# Phase 1 Benchmark

终版在 400 局内部换座赛中对 Greedy 得分率为 **99.0%**，对上一代模型为 **85.75%**。Splendor-Ref 与 Arkenstone 的桥接通过 10 局逐回合同步验证。两款外部对手在各自的原生规则下均出现可复现的门禁反例，外部正式赛为 **0 局**。

## 内部换座赛

按 [#40 最新评论](https://github.com/CreoEnMi-p/Arkenstone/issues/40#issuecomment-7549875733)，内部赛使用 Arkenstone 标准双人规则和现有 `quick_eval`。每个对手使用同一组 100 个独立初盘，每个初盘交换先后手，共 200 局。主种子为 `40091209`，单独预热的两局不计入结果。

- 我方为 `az-200k-v2-finetune/wave-0050.pt`，64 sims、世界池 K=4。上一代为 `az-200k-v2/wave-0100.pt`，64 sims、K=0。双方都关闭翻牌渐进拓宽、子树复用和新旧残局解算，搜索使用原生 Rust，网络使用 PyTorch CUDA BF16 eager。
- Greedy 为 Arkenstone 内置启发式，模拟数为 0。采用 RTX 4070 Laptop GPU、PyTorch 2.12.0+cu126、12 个 Rayon 线程、每批最多 100 局。计时为 `quick_eval` 计入每局的批次响应时间之和除以该方完整回合数。Greedy 的时间含同批等待。
- 胜率为胜局数除以全部正式局数。得分率以胜、负、和、死锁分别计 1、0、0.5、0.5。95% 区间以换座对为单位做 10,000 次百分位 bootstrap，种子为 `4009`。净胜分为我方最终得分减对手最终得分。

| 对手 | 胜–负–和–死锁 | 胜率 | 得分率 | 95% 配对区间 | 平均净胜分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy | 198–2–0–0 | 99.00% | 99.00% | 97.50%–100.00% | +8.79 |
| 上一代 `wave-0100.pt` | 171–28–1–0 | 85.50% | 85.75% | 81.00%–90.00% | +3.89 |

| 对手 | 我方回合均值（最小／中位／最大） | 对手回合均值（最小／中位／最大） | 我方秒／回合 | 对手秒／回合 |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 24.93（20／25／31） | 24.93（20／25／31） | 0.156 | 0.139 |
| 上一代 `wave-0100.pt` | 28.17（23／28／34） | 28.17（23／28／34） | 0.279 | 0.281 |

## Splendor-Ref 同步验收

裁判使用原版 [inhabae/Splendor-Ref @ 118f894](https://github.com/inhabae/Splendor-Ref/tree/118f894e80b62a65f42b4b20d7a16d8a96a37fec)。本地 90 张发展卡和 10 张贵族全部按属性唯一映射到裁判目录。每局只启动裁判，模型和推理缓存跨局保留。适配器把选取宝石、退还超限宝石、黄金支付和选贵族合并为单条裁判命令。盲预留对另一席只暴露等级。公开预留可从市场变化和公开的预留动作恢复。

Greedy 与 Random 在种子 `40090…40094` 交换座次完成 **10 局、578 回合**。逐回合比较市场、牌堆数量、宝石银行、双方库存、购买和预留、贵族、得分、下一行动方与终局。测试用裁判原生合法生成器比较主动作集合，并用原版裁判核验实际选中的完整命令。决策只读取当前行动方的视角，回合内未揭晓的补牌由本地采样。赛后同步对比才用裁判日志对齐真实补牌。非法落子和静默 fallback 均为 0。

冻结模型随后在裁判上以 64 sims、K=4 对 Greedy 做了 1 对模型通路检查，比分为 15:6、16:8。这两局用 CUDA FP32 串行推理，用于核验模型接线。正式内部统计仍为上表的 400 局。

## 外部对手门禁

| 对手与版本 | 权重与上游设置 | 门禁结果 |
| --- | --- | --- |
| [paytonjjones/splendorust @ 1828507](https://github.com/paytonjjones/splendorust/tree/1828507b8d2f0e02bc03d102b9c6d29a54fa8d57) | Entity Transformer `entity-onehot-generation-one-puct6400`，上游为 PUCT 6400。公开 Rust/WASM 权重 SHA-256 为 `57f6e227f8ac0382b7fa67dba6b58ec6663d1f635c7b9f583937867cd6692deb`。 | 原生规则可在拿宝石后领取此前已满足条件的贵族。测试从空桌合法走到种子 3、第 56 回合，P2 拿白／蓝／绿后由 9 分升至 12 分。Splendor-Ref 仅在 BUY 调用贵族结算，双方后继状态分叉。CLI 的 `strong` 是 `StrongHeuristicAgent`，直接使用会换掉指定神经对手。 |
| [cestpasphoto/alpha-zero-general @ c027a37](https://github.com/cestpasphoto/alpha-zero-general/tree/c027a37f33a69d78c84c956e78b1bd962294b288) | `splendor/pretrained_2players.pt`，SHA-256 为 `15e2b28ecdfd3757b9cdc39d79d1fecf5060c227186cda7fa092ca556e78e048`。在加载推理前做规则检查，实际评测模拟数和推理后端均无。 | 实测原生开局掩码允许只拿一颗白宝石，Splendor-Ref 在同样五色各 4 颗的银行状态拒绝此命令。满手时，前者把还宝石做成单独回合，后者要求将退还与拿取合并；只过滤根节点掩码无法同步这两种回合推进。 |

两项规则反例均触发 #40 的止损条件。外部胜负、延迟与置信区间留空。历史私有 Splendor-Zero 仅用于已有 V1 回归，附加 L2 排位未纳入本轮。

## 复现

交付分支通过 `cargo test --locked --manifest-path rust/Cargo.toml` 的 9 项测试和 `pytest` 的 200 项测试。Python 全量运行包含 Splendor-Ref、历史 V1、ONNX 和 CUDA 编译路径。

汇总见 [phase1-benchmark.json](phase1-benchmark.json)。逐局种子、座次、比分和回合数由下列命令写到本地 `results/phase1/internal.json`。命令从 Arkenstone 根目录运行，内部赛使用已安装当前项目 Rust 扩展的 CUDA Python 环境。

```powershell
python -m eval.phase1_benchmark --amp `
  --checkpoint results/az-200k-v2-finetune/wave-0050.pt `
  --previous results/az-200k-v2/wave-0100.pt `
  --cards local-data/cards.json --nobles local-data/nobles.json `
  --output results/phase1/internal.json
```

同步验收从独立的 Splendor-Ref checkout 构建。以下两条 `cl` 命令在 x64 Native Tools 命令环境运行；GNU 编译器使用 `-std=c++11 -O2 -I.` 加相同源文件，生成 `referee` 和 `ref_legal`。

```powershell
$project = (Get-Location).Path
$env:SPLENDOR_REF = (Resolve-Path ../Splendor-Ref).Path
$env:SPLENDOR_CARDS = (Resolve-Path local-data/cards.json).Path
$env:SPLENDOR_NOBLES = (Resolve-Path local-data/nobles.json).Path
Push-Location $env:SPLENDOR_REF
cl /nologo /EHsc /utf-8 /O2 /Fe:referee.exe referee_main.cpp game_logic.cpp
cl /nologo /EHsc /utf-8 /O2 /I. /Fe:ref_legal.exe "$project/tests/splendor_ref_legal.cpp" game_logic.cpp
Pop-Location
python -m pytest -q tests/test_splendor_ref_arena.py
python -m eval.splendor_ref_arena --ref-data $env:SPLENDOR_REF `
  --referee "$env:SPLENDOR_REF/referee.exe" --cards $env:SPLENDOR_CARDS --nobles $env:SPLENDOR_NOBLES `
  --checkpoint results/az-200k-v2-finetune/wave-0050.pt --device cuda --pairs 1 --seed 40100 `
  --output results/phase1/ref-model-smoke.json
```

SplendoRust 复现时，将 [测试探针](../tests/splendorust_noble_probe.rs) 复制到上游 checkout 的 `crates/splendor-core/examples/arkenstone_noble_probe.rs`，执行 `cargo run --locked --release -p splendor-core --example arkenstone_noble_probe`。本次使用 Rust 1.100.1。

alpha-zero-general 复现在其固定版本 checkout 中运行，Python 环境需包含 NumPy 和 Numba。

```python
from splendor.SplendorGame import SplendorGame
from splendor.SplendorLogic import np_different_gems_up_to_3

game = SplendorGame()
board = game.getInitBoard()
assert board[0, :6].tolist() == [4, 4, 4, 4, 4, 5]
assert np_different_gems_up_to_3[0, :5].tolist() == [1, 0, 0, 0, 0]
assert game.getValidMoves(board, 0)[30]
```

在 Splendor-Ref checkout 中执行 `'TAKE white' | ./referee.exe 40090`，裁判返回「Must take 3 gems when taking different colors」。

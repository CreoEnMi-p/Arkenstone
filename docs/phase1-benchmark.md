# Phase 1 Benchmark

内部 400 局和 Splendor-Ref 同步验收保留。修正后完成 **600 局同模拟预算外部对战**，涵盖 AlphaZero 客场和 SplendoRust 标准双人规则的两档对照。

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

## 外部换座赛

按 [#40 最新修复指令](https://github.com/CreoEnMi-p/Arkenstone/issues/40#issuecomment-7551958107)，共三档正式外部赛。每档 100 个独立初盘、换座共 200 局。我方均使用冻结终版 `wave-0050.pt`、世界池 K=4 和 PyTorch CUDA BF16。SplendoRust 两档共用同一组初盘。

| 场次 | 胜–负–和–死锁 | 胜率 | 得分率 | 95% 配对区间 | 平均净胜分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlphaZero 客场，双方 256 sims | 144–53–3–0 | 72.00% | 72.75% | 66.50%–78.50% | +2.265 |
| SplendoRust Tier A，双方 64 sims | 127–69–4–0 | 63.50% | 64.50% | 58.00%–70.75% | +1.165 |
| SplendoRust Tier B，双方 256 sims | 122–76–2–0 | 61.00% | 61.50% | 54.50%–68.25% | +0.715 |

| 场次 | 我方回合均值（最小／中位／最大） | 对手回合均值（最小／中位／最大） | 我方平均秒／回合 | 对手平均秒／回合 |
| --- | ---: | ---: | ---: | ---: |
| AlphaZero 客场，双方 256 sims | 27.68（23／28／62） | 27.68（23／28／62） | 11.009 | 0.256 |
| SplendoRust Tier A，双方 64 sims | 27.89（24／28／34） | 27.89（24／28／34） | 0.198 | 1.356 |
| SplendoRust Tier B，双方 256 sims | 27.79（22／28／33） | 27.79（22／28／33） | 0.293 | 1.434 |

胜率、得分率和配对区间沿用内部赛的计算口径。时间按角色累计到每个完整回合，Arkenstone 计同批搜索请求的响应时间，外部对手计其工作进程的决策时间。

### AlphaZero 原生规则客场

- 对手为 [cestpasphoto/alpha-zero-general @ c027a37](https://github.com/cestpasphoto/alpha-zero-general/tree/c027a37f33a69d78c84c956e78b1bd962294b288) 的 `splendor/pretrained_2players.pt`。每次搜索 256 sims，使用 3 个 chance universes、`cpuct=0.8` 和评测温度 0。8 个 ONNX Runtime CPU 常驻进程保留每局跨回合 MCTS 树。ONNX 模型在原生开局与原 PyTorch 模型对照通过。
- 原生 `SplendorGame` 分配初盘、推进和裁定胜负。我方在手牌至多 9 颗且存在其他合法动作时将 RETURN 移出搜索。满手或只有 RETURN 合法时，使用弃宝石头原始 logits，组合取各颜色均值。正式赛使用对方 `getValidMoves` 全程核验落子。
- 20 局冒烟为 13 胜 7 负，得分率 65.0%。我方 544 回合中 RETURN 0 次。正式赛核验 11,074 个回合，我方 RETURN 7 次（0.13%），低于手牌上限的 RETURN 为 0 次。 [20 局冒烟回报](https://github.com/CreoEnMi-p/Arkenstone/issues/40#issuecomment-7552304085)
- 早期 64 对 800 档因 RETURN 先验被抬升而撤销。

### SplendoRust 标准双人规则

- 对手为 [paytonjjones/splendorust @ 1828507](https://github.com/paytonjjones/splendorust/tree/1828507b8d2f0e02bc03d102b9c6d29a54fa8d57) 的真实冠军模型 `entity-onehot-generation-one-puct6400`。两档使用同一个公开 CUDA FP32 checkpoint，SHA-256 为 `ef8a4521cd6c03c7075f15efee23f4cde6ec94d1b5398765cf0c24a09ad745cb`。双方分别采用 64 和 256 sims。对手用 PUCT、深度 64 和 3 个确定化世界。
- 由 SplendoRust 的 `GameState` 裁判，Arkenstone 从相同洗牌状态独立重放。先过 6 局和 483 个决策的同步门禁。正式 Tier A 核验 16,303 个决策，Tier B 核验 16,144 个决策。两档均核对双视角、库存、市场、牌堆数量、贵族、得分、合法主动作及复合支付和退宝石。
- Tier A 使用 PyTorch CUDA FP32 eager，Tier B 使用同权重的固定批次 CUDA Graph，启动时以实际输入通过 eager 输出对照。平均单回合耗时对应各档的实测运行配置。

原版 Splendor-Ref 的 10 局同步验证仍适用于其规则。开局单颗拿取与非购买回合贵族结算的历史反例保留在汇总 JSON。

## 复现

交付分支通过 `cargo test --locked --manifest-path rust/Cargo.toml` 的 9 项测试和 `pytest` 的 204 项测试。Python 全量运行包含 Splendor-Ref、历史 V1、ONNX 和 CUDA 编译路径。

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
## 外部赛复现

外部源码和权重放在独立目录。AlphaZero 的固定版为 `c027a37f33a69d78c84c956e78b1bd962294b288`，SplendoRust 的固定版为 `1828507b8d2f0e02bc03d102b9c6d29a54fa8d57`。以下命令在 Arkenstone 根目录运行，使用有 NumPy、Numba、ONNX、ONNX Runtime、PyTorch CUDA 和本项目 Rust 扩展的 Python 环境。先将本地路径替换为实际值。

```powershell
$common = @(
  '--checkpoint', 'results/az-200k-v2-finetune/wave-0050.pt',
  '--cards', 'local-data/cards.json', '--nobles', 'local-data/nobles.json',
  '--amp', '--audit'
)
python -m eval.alpha_zero_arena @common --repo $alphaRepo --pairs 10 --batch-pairs 10 `
  --simulations 256 --opponent-simulations 256 --seed 40122300 --output results/phase1/alpha-256-smoke.json
python -m eval.alpha_zero_arena @common --repo $alphaRepo --pairs 100 --batch-pairs 20 `
  --opponent-workers 8 --seed 40122301 --simulations 256 --opponent-simulations 256 `
  --output results/phase1/alpha-256-final.json
```

SplendoRust 的桥接程序由独立 Cargo 包编译。将 [worker](../eval/splendorust_worker.rs) 复制为临时包的 `src/main.rs`，并复制固定版 SplendoRust 的 `Cargo.lock`。包使用 Rust 2024 edition 和以下依赖。用 `RUSTFLAGS="-C target-cpu=native"` 构建 release 版，本次 Windows 运行使用 Rust 1.100.1。权重原件和压缩 checkpoint 的位置见 [上游权重指南](https://github.com/paytonjjones/splendorust/blob/1828507b8d2f0e02bc03d102b9c6d29a54fa8d57/docs/CHAMPION.md)。

```toml
[package]
name = "arkenstone-splendorust-worker"
version = "0.1.0"
edition = "2024"

[dependencies]
splendor-core = { path = "../splendorust/crates/splendor-core", features = ["benchmark-compat"] }
splendor-agents = { path = "../splendorust/crates/splendor-agents" }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
rayon = "1"
```

```powershell
$rustOpponent = @(
  '--worker', $worker, '--weights', $rustWeights,
  '--cuda-service', $rustRepo, '--torch-weights', $decompressedRuntimeCheckpoint
)
python -m eval.splendorust_arena @common @rustOpponent --pairs 3 --batch-pairs 3 `
  --threads 12 --seed 40122100 --opponent-simulations 64 --output results/phase1/splendorust-cuda-gate.json
python -m eval.splendorust_arena @common @rustOpponent --pairs 100 --batch-pairs 16 `
  --threads 12 --seed 40122101 --simulations 64 --opponent-simulations 64 --output results/phase1/splendorust-final.json
python -m eval.splendorust_arena @common @rustOpponent --pairs 100 --batch-pairs 16 --cuda-graph --service-delay-ms 0 `
  --threads 16 --seed 40122101 --simulations 256 --opponent-simulations 256 --output results/phase1/splendorust-256-final.json
```

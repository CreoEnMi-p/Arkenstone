# Arkenstone

Arkenstone 是配置驱动的资源市场研究环境，提供微步模拟、观测特征和种子配对评测。仓库附带 35 张合成发展卡和 5 张合成贵族，仅用于规则测试、Fuzz 和评测烟雾验证。

## 运行

需要 Python 3.11 或更新版本。以下命令在仓库根目录运行。

```powershell
python -m pip install -e '.[test]'
python -m pytest -q
python -m eval.quick_eval --games 200 --seed 42 --feature-samples 300 --output results/quick-eval.json
```

每对对局复用市场种子和策略种子，并交换双方座次。默认评测 Greedy 对 Random。JSON 报告包含胜负、先后手战绩、平均得分、平均行动回合数、引擎微步吞吐、策略延迟和可选特征延迟。单局超过诊断上限会报告种子和座次并退出。耗时随机器变化，固定种子和设备可复现棋局结果。

## 外部卡表

```powershell
python -m eval.quick_eval --cards local-data/cards.json --nobles local-data/nobles.json --standard-counts --output results/external-eval.json
```

`Catalog.load(cards_path, nobles_path)` 读取维护者传入的本地 JSON。两张表采用 Splendor-Ref 的数组格式，资源字段允许省略计数为零的颜色，同表 ID 必须唯一。`--standard-counts` 另外要求三个等级分别有 40、30、20 张发展卡和 10 张贵族。 [发展卡 Schema](schemas/cards.schema.json) · [贵族 Schema](schemas/nobles.schema.json)

## 观测、动作与数学特征

- `WorldState.new(catalog, seed=...)` 默认两人局。`Rules(player_count=3)` 和 `Rules(player_count=4)` 可配置库存、贵族数量和轮次顺序。
- `WorldState.step(action)` 在 `MainAction` 接收购牌、留牌或取筹码动作。超限时通过 `DiscardGems` 逐枚归还，多个贵族符合条件时通过 `ChooseNoble` 选一个。购牌存在可选黄金替代时，通过 `ChoosePayment` 选择替代颜色并确认。无主行动时允许被动跳过，整桌连续跳过会按分数及已购牌数结算，便于处理耗尽的自定义卡表。
- `get_observation(player_id)` 只公开自己能看到的信息，购入意图锁定后公开将买的暗留牌。`clone()` 复制完整模拟状态。`WorldState.sample(obs, rng)` 按等级在未见牌中无放回采样，填充对手暗留位置及牌堆。采样分布使用当前观测中的公开约束。
- `extract_features(obs)` 输出卡、贵族、玩家和银行实体。实体保留动作槽位索引，集合顺序可置换。单卡回合数在主行动快照上精确计算，包含取筹码、通过留牌获取黄金、还筹码和最后一次购牌。计算固定其他玩家和目标卡，也固定已有折扣。微步期间使用当时已生效的筹码和折扣。`None` 表示在该模型中不可达，或该玩家看不到、买不到这张卡。
- 双时钟同时包含到目标分数的乐观下界和基于一至两张卡路线的进度估计。两卡路线结算第一张的支付和折扣后，用放宽的第二步筹码约束估计所需回合，并计入贵族协同。阻断值由移除包含该市场卡的路线后重新选出替代路线得到。无可用路线时返回 `None`。可通过 `extract_features(obs, planner=...)` 替换路线生成器。
- Agent 统一实现 `select_action(obs, legal_mask) -> int`。本地 78 个动作 ID 定义在 `engine/actions.py`。未来 JSON-over-STDIN/STDOUT 适配器可从裁判消息生成本地观测，将 `TAKE` 或 `RESERVE` 及后续归还、购牌及黄金支付、贵族选择微步合并为裁判的整回合回复。裁判协议转换由后续对接任务实现。

## 两人局神经策略训练

```powershell
python -m pip install -e '.[test,train]'
python -m train.smoke --arch color_attention --output-dir results/color-smoke
python -m train.smoke --arch entity_attention --output-dir results/entity-smoke
python -m train.smoke --arch mlp --output-dir results/mlp-smoke
python -m train.benchmark --device cpu --output-dir results/model-bench
```

烟雾验证在 CPU 上运行 BC → PPO → 配对对战，输出 `bc.pt`、`best.pt`、`last.pt` 及 JSON 日志。`train.benchmark` 对同一组观测比较两层资源求解缓存的效果并检查输出一致性，也记录默认架构的单样本前向延迟和参数量。

```powershell
python -m train.bc --output-dir results/run
python -m train.ppo --checkpoint results/run/bc.pt --output-dir results/run
python -m eval.quick_eval --agent-a entity_attention --checkpoint-a results/run/best.pt --agent-b greedy --temperature 1 --games 20 --output results/run/eval.json
```

BC 由带探索噪声的 Greedy 行走，由干净 Greedy 标注，按整局划分训练集和验证集。PPO 轮换训练座次，对手从当前策略镜像、历史快照和 Greedy 中采样，评测曲线记录对 Greedy 和历史快照的结果。训练内评测和 `best.pt` 默认按温度 `0` 选模，可用 `--eval-temperature` 调整。`NeuralAgent.decide()` 可返回动作概率、熵、价值、双方期限概率及终局分差估计。

从头训练默认使用 Entity-Attention。用 `--arch color_attention` 或 `--preset compact` 启用宽度 128、4 层的 Color-Attention 紧凑档，用 `--preset expanded` 选择宽度 192、5 层的扩容档。加载 checkpoint 时沿用里面的模型结构和观测布局。Color-Attention 共 31 个实体。银行行和 5 个颜色实体携带按等级统计的公开未见牌分布，颜色实体也负责分解拿珠、弃珠和黄金支付动作。标准 ONNX 导出与自博弈复现见 [Issue #26 实验记录](docs/issue26-color-backbone.md)。

期限以双方各自完成的玩家回合计算，支付、弃置和贵族选择沿用当前回合。已观察到首次达标时，五个期限的标签均已知。玩家在终局时仍未达标，超出其已观察回合的期限标为截尾，从 BCE 损失中屏蔽。

用 `--no-domain-physics` 关闭实体数学特征。PPO 可用 `--from-scratch --arch mlp` 或 `--from-scratch --arch entity_attention` 跳过 BC。`--device cuda --amp` 启用支持 BF16 的 CUDA 环境。所有训练和评测入口都接受 `--cards` 和 `--nobles`。

## System 2 与搜索蒸馏

```powershell
python -m train.system2_smoke --output-dir results/system2-smoke
python -m train.ppo --checkpoint results/mid-ea/bc.pt --num-workers 4 --critic-warmup-updates 2 --lr-schedule cosine --target-kl 0.02 --output-dir results/parallel-ppo
python -m train.distill --checkpoint results/mid-ea/best.pt --num-workers 4 --simulations 16 --output-dir results/distill
python -m eval.quick_eval --agent-a hybrid --checkpoint-a results/mid-ea/best.pt --agent-b greedy --hybrid-mode gated --simulations 16 --games 8 --output results/hybrid-eval.json
```

混合代理的消融模式为 `system1`、`endgame`、`gated` 和 `always`。用 `--no-endgame` 单独关闭残局判定，`--gate-*` 参数配置触发阈值。先手算杀会检查对方最后一回合的合法得分上界，覆盖所有可能的市场补牌与暗留身份。后手准备通过保留牌在下一回合获胜时，弃置和贵族选择会重新验证剩余走法。预留和取宝石拦截考虑可见得分威胁与当前资源，取宝石只影响需要先拿筹码再购买的路线。

Gumbel 搜索默认从当前行动者观测为每次模拟独立采样，按实际行动者回传价值。根部用 Completed-Q 和访问相关缩放做等访问次数的顺序减半，默认在预算允许时覆盖全部合法根动作。树默认展开到新叶或终局。评测可用 `--turn-depth` 限制完整玩家回合，或用 `--search-depth` 限制微步。评测支持 `--c-visit` 和 `--q-norm minmax`。`--gumbel-scale` 在评测默认 `0`，蒸馏默认 `1`。蒸馏损失中的价值权重用 `--value-loss-weight` 设置，默认 `0.5`。

自博弈、蒸馏和评测可用 `--auto-candidates` 按预算限制根搜索宽度，16 次模拟最多 6 个候选，128 次最多 12 个。`--candidates N` 优先于自动上限，候选仍受合法动作数和顺序减半预算约束。`--c-scale 0.2` 将同样访问次数下的 Q 缩放降为默认值 `1.0` 的五分之一。`--determinization-pool K` 在每次搜索内从行动者观测采样最多 K 个世界，根动作按相同顺序使用这些世界，每次模拟从副本开始。默认 `K=0`。三项可分别与原配置对局，见 [Issue #25 消融记录](docs/issue25-search-ablation.md)。

评测报告记录两方的单步平均和 P95 决策耗时。对混合代理，`system2_trigger_rate` 统计执行残局判定或 Gumbel 搜索的微步比例，`endgame_trigger_rate`、`endgame_override_rate` 和 `gumbel_trigger_rate` 分别记录残局判定、残局改着和实际搜索。`game_telemetry` 保留逐局计数。

`--num-workers 1` 保留 PPO 的串行采样，多个环境可并行编码并由主进程按策略归组批量推理。预热期间冻结骨干与策略头，校准终局价值、期限概率和分差。KL 超过 `--target-kl` 后提前结束本次 PPO 更新。蒸馏加载 Entity-Attention 权重，拟合搜索分布与混合价值目标，并沿用终局和截尾标签，输出 `distilled.pt`。

## Rust 后端

原生扩展需要 Rust 1.88 或更新版本。Windows 使用 MSVC 工具链及 Visual Studio C++ Build Tools，安装后在同一 Python 环境执行以下命令。

```powershell
python -m pip install -e '.[test,train]'
python -m pip install --upgrade ./rust
python -m pytest -q
cargo test --manifest-path rust/Cargo.toml
```

`train.gumbel_az` 和 `eval.quick_eval` 默认使用 `--backend auto`。扩展的 API 版本匹配时启用 Rust，缺少扩展或版本较旧时使用 Python。API 3 的 `0.3.2` 扩展新增 Color-Attention 的根与叶编码，已有安装可按上面的命令升级。任一评测方需要颜色编码时，旧扩展会使 `--backend auto` 将整场评测切换到 Python，并在 JSON 中记录 `backend=python`。显式指定 Rust 时会在开局前报告升级要求。`--backend rust` 要求安装匹配版本，`--backend python` 固定使用参考实现。Rust 推进微步和搜索树，依观测进行决定化，通过 Rayon 批量编码，返回连续 NumPy 张量给 PyTorch。自博弈在 Greedy 或证胜求解需要时才解包 Python 观测。

冻结权重期间，样本独立的 CUDA BF16 eval 模型复用根和叶的 CUDA Graph 及固定页缓冲。BatchNorm 等模型使用 eager 推理。启用 `--double-buffer` 时，单个 GPU 调用方通过独立的 A/B 缓冲运行推理，Rust 在传输和前向期间准备另一组搜索。每局保留独立随机流、逐波回传和回放顺序。`--rust-threads` 配置 Rayon 工作线程，`--num-workers` 控制自博弈并发。`--profile` 在自博弈日志记录准备、编码、传输、前向和 Python 接口的阶段耗时，CPU 工作线程时间与墙钟时间采用不同字段。

常规 CUDA 自博弈默认单缓冲、16 局并发和 8 个 Rayon 线程，沿用每波 16 局的训练节奏。需要加大采集批次时，可同时提高 `--games-per-wave` 和 `--num-workers`。

```powershell
python -m train.gumbel_az --backend rust --device cuda --amp --checkpoint results/run/best.pt --cards local-data/cards.json --nobles local-data/nobles.json --standard-counts --output-dir results/az
python -m eval.quick_eval --backend rust --parallel-games 4 --device cuda --amp --agent-a hybrid --checkpoint-a results/az/best.pt --agent-b greedy --hybrid-mode always --simulations 128 --games 8 --output results/az-eval.json
```

配对评测对每个盘面交换座次，两种后端均默认单局推进。`mean_step_ms`、`p95_step_ms` 和总体 `policy_ms_per_step` 记录从提交决策请求到收到动作的耗时。显式开启并行后，同批位置会等到整批动作一起返回；独立的 `amortized_policy_ms_per_step` 用策略总用时除以位置数，衡量并行吞吐成本。自博弈报告区分有效叶节点批次和 GPU 实际推理批次，后者包含 CUDA Graph 的填充行。存在本地标准卡表时，原生对照测试同时使用合成和标准卡表。

## Gumbel AlphaZero 自博弈

```powershell
python -m train.gumbel_az --smoke --output-dir results/az-smoke
python -m train.gumbel_az --checkpoint results/run/best.pt --cards local-data/cards.json --nobles local-data/nobles.json --standard-counts --device cuda --amp --output-dir results/az
python -m train.gumbel_az --resume results/az/last.pt --cards local-data/cards.json --nobles local-data/nobles.json --standard-counts --device cuda --amp --waves 150 --output-dir results/az
```

双方共享当前网络，多局联合批处理搜索叶节点。每个位置默认有 25% 概率使用 128 次模拟并学习改进策略，其余位置使用 16 次模拟。所有位置都学习完赛价值、期限和分差。只有证明必胜的残局会直接改着，普通阻断由搜索比较。训练保留原始颜色。标准卡表包含贵族时的精确颜色自同构验证见 [Splendor-Zero M0](https://github.com/teddyli18000/splendor-zero/blob/main/docs/M0.md)。

Replay Ring 默认在内存中保留最近 50 万个位置。`--replay-mmap DIR` 将同样的数据结构放入磁盘上的临时映射，由正常退出清理。每新增一个位置默认获得 2 个回放采样额度，未凑满一个 batch 的额度延续到下一波。达到 `--warmup-games` 的完赛局数后开始累计额度。续训从 `last.pt` 恢复模型、优化器、学习率进度、随机状态和剩余额度，重建 replay 并重新等待完赛预热。可通过增加 `--waves` 延长运行。

固定的 `--eval-seed` 用于配对评测和选择 `best.pt`。对手为 Greedy 和由 `--eval-opponent` 指定的冻结快照，省略时冻结初始化权重。终评使用独立的 `--final-eval-seed` 并写入 `final_eval.json`。逐波报告 `gumbel_az.json` 记录回放大小、训练损失、自博弈吞吐、根和叶批次大小及实际深搜比例。`--smoke` 使用较小预算跑完 8 局和两波更新。

`--training-signals` 启用 Issue #27 的 WDL、HL-Gauss、终局归属、动态回放窗口和 EMA。价值仍完全使用真实终局胜平负。套件、独立开关、从零训练 50,000 局和 ONNX 校验的命令见 [Issue #27 训练说明](docs/issue27-training-signals.md)。

训练用 `last.pt` 续训，另按波次原子保存 `wave-XXXX.pt` 供离线竞技场对比。`--keep-last` 默认保留最近 3 份编号快照，设为 0 时关闭编号留档。`best.pt` 按固定配对种子的选模成绩独立保存，分数严格提高才更新。`--reference-weight` 指定冻结快照对手的权重，默认 0.5。已能稳定击败 Greedy 时，可用 `--reference-weight 0.8` 增加冻结快照在选模中的影响。续训沿用原权重，编号快照保留数量可调整。 新训练使用没有 Gumbel-AZ 产物的输出目录。继续写入原目录时，使用该目录的 `last.pt`，且目录中的编号快照和日志须与该断点同步或更早。

CUDA 训练可通过 `--backend rust --pipeline --compile` 启用双池自博弈、紧凑回放和异步更新。配置、同步对照和硬件实测见 [Issue #36 流水线说明](docs/issue36-pipeline.md)。

## 多卡规划与计划引导搜索

```powershell
python -m train.gumbel_az --backend python --checkpoint results/az/best.pt --cards local-data/cards.json --nobles local-data/nobles.json --standard-counts --plan-mode attention --plan-cards 4 --plan-beam 6 --output-dir results/plan-az
python -m eval.quick_eval --backend python --cards local-data/cards.json --nobles local-data/nobles.json --standard-counts --agent-a hybrid --checkpoint-a results/plan-az/best.pt --agent-b hybrid --checkpoint-b results/az/best.pt --hybrid-mode always --plan-prior-weight-a 0.75 --simulations 16 --games 8 --output results/plan-arena.json
python -m train.plan_ablation --checkpoint results/az/best.pt --cards local-data/cards.json --nobles local-data/nobles.json --output-dir results/plan-ablation
```

- `--plan-mode` 支持 `off`、`features` 和 `attention`。从原 Entity-Attention 权重初始化时，新增残差分支从零起步，起始动作与价值输出一致。Plan-Attention 按购买顺序读取卡牌实体，并与玩家和其他场面实体联合做注意力。自博弈用与实际首步匹配的行训练计划价值，用 Gumbel 改进后的策略训练动作头。
- 规划分别估计双方在静态已见牌面上的购牌序列，保留时间–得分 Pareto 前沿，并向网络提供至多六条代表路线。收集步骤按当前库存推进，购牌退还支付、累加折扣并结算贵族。规划用公开的牌堆计数推演盲留和所获黄金，并可购入行动者已知的暗留牌。每条路线有首步见证和资源需求。支付期间，对手规划排除已被绑定购买的市场牌。依赖公共牌的路线还计算移除关键牌后的有界重规划结果。重规划时间按同一得分目标比较，找不到同等收益时标为未知。
- `--plan-prior-weight` 是已废弃的静态搜索先验实验项，默认是 `0`。显式启用后，规划在根和内部节点调整先验，合法动作仍可参与候选竞争。翻牌、对手行动和终局回传由信息集搜索处理。带计划的自博弈使用 Python 搜索。配对评测使用 Rust 推进棋局时，带计划的策略组使用 Python 编码和搜索。
- 恢复自博弈时，模型规划配置由 checkpoint 恢复。计划先验权重沿用原运行的 CLI 值。规划行随经验一起写入 Replay Ring。固定预算的四组对照通过 `train.plan_ablation` 运行，输出独立评测种子、换座逐局成绩和搜索深度。参见 [Issue #14 实验记录](docs/issue14-plan-ablation.md)。

## 推理搜索开关

`--determinization-pool K` 启用根内世界池。各根动作的第 n 次模拟从同一池槽采样，根统计汇总各世界的回传。可同时启用 `--progressive-widening`，按动作访问次数的平方根逐步扩展新的翻牌结果。超额结果仍作为叶节点估值和回传。

`--tree-reuse` 用于 `eval.quick_eval --backend rust`。每局每方单独缓存从真实动作序列可达、且与当前行动者观测匹配的己方统计。翻开未知牌和揭示对手暗留牌会终止该分支的缓存。复用访问次数与当前模拟预算分开计数。

`--endgame-solver` 在任一方距离目标三分以内时检查收官。它按分数与已购卡数判定胜负，为先手检查对手末回合，能证明胜利时直接走，在能阻止可见的下一回合得分威胁时优先防守。该开关启用时使用此根求解器。原搜索门控未触发且求解器无战术时，直接沿用神经策略。原有的 `--endgame` 仍控制默认的 Hybrid 战术路径。

以上开关默认关闭，`--c-scale` 默认是 1.0。Splendor-Zero 适配器使用 Python V1 搜索，支持世界池、Q 缩放、翻牌拓宽和残局解算。Rust 推理可用 `python -m pip install --upgrade ./rust` 更新。 终版权重测试见 [Issue #38 配对消融](docs/issue38-search-ablation.md)。

## Splendor-Zero 配对竞技场

在 Python 3.12+ 环境构建本地 `splendor-zero` checkout，提供正式卡表和 Arkenstone 权重即可运行。默认使用 200 个盘面种子，每个盘面交换座次，共 400 局。小规模验证可指定 `--pairs 2`。

```powershell
$sz = 'C:/path/to/splendor-zero'
python -m pip install -e "$sz"
python -m eval.splendor_zero_adapter --splendor-zero "$sz" --cards local-data/cards.json --nobles local-data/nobles.json --checkpoint results/az/best.pt --opponent l1 --output results/splendor-zero-arena.json
```

使用 `--opponent l2` 对战原生搜索基线，或用 `--opponent neural --opponent-checkpoint PATH` 对战 Splendor-Zero 模型。`--simulations` 和 `--opponent-simulations` 分别控制两方预算，Arkenstone 在 `--simulations 0` 时直接用网络选着。Arkenstone 在适配器内使用 Python 信息集搜索。

对局复用 Splendor-Zero 的 Arena、独立决策随机流和按换座配对抽样的 95% bootstrap 置信区间。适配器按发展卡和贵族的签名匹配卡表，输入来自行动者观测。Arena 和 Arkenstone 内部搜索均采用 V1 结算，优先支付同色筹码，再用黄金补缺口。多枚弃珠由 Arkenstone 逐枚选择，汇总成 V1 动作。换座比分、未完赛数量和置信区间保存在 Arena 报告。验证使用的是 [Splendor-Zero M1 接口](https://github.com/teddyli18000/splendor-zero/blob/f48ce74531acde06b7cdefc4f7dd3683e4cc6304/docs/M1.md)。

## 参考资料

规则行为依据 Space Cowboys 的英文规则。外部卡表字段及裁判通信方向与 Splendor-Ref 对照，仓库的 Python 状态机、特征和基线为独立实现。 [官方英文规则](https://images-cdn.asmodee.us/filer_public/bb/99/bb99c065-fb11-4cad-a918-e02099fd1a36/spl01_rules.pdf) · [Splendor-Ref 参考版本](https://github.com/inhabae/Splendor-Ref/tree/118f894e80b62a65f42b4b20d7a16d8a96a37fec)

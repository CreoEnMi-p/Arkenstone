# Issue #36 原生训练流水线

使用与代码匹配的 Rust 扩展和 CUDA。训练通过 `--pipeline` 启用 A/B 池和紧凑回放，`--compile` 编译特征展开和模型，再由固定形状的 CUDA Graph 重放。常规训练默认总槽位 2048，拆成两个 1024 槽池。单批上限默认等于每个池的槽数，至多 2048。流水线模式每波默认运行与总槽位相同的局数，训练 batch 默认 512，可显式调到 1024。

两个池轮流把来自同一行动者视图的请求写进各自的页锁定内存。GPU 读取 A 时，CPU 可以推进 B 的搜索和规则状态。推理只传输有效输入行，尾批在设备上填充。结果通过 CUDA Event 交接，Rust 在等待后读出有效行。每局独立持有开局和搜索 RNG。提交按局分组并行执行，局内保留原回传顺序。

每个紧凑观测占 475 字节。它存储可见卡和贵族索引、行动者相对座位数据、银行与回合状态、原始物理估计和公开未知牌堆统计。在 GPU 上由同一牌表展开成原来的实体张量。ASP2 的观测字段标志区分紧凑与 FP32 行，原 ASP1 和 ASP2 记录仍可读取。回放为已完成局写入原有标签，采样后在 GPU 上展开观测。紧凑模式适用于至多 254 张卡和 254 张贵族，分值、费用与贵族需求范围为 0–15。

Learner 使用独立线程和 CUDA stream，局结束后按原回放额度触发优化器更新。演员在整波使用同一份冻结参数，下一波在沿用原模型存储地址的情况下更新权重。波尾等待剩余更新结束再评估和保存 checkpoint，因此快照最多落后一波。恢复从保存的波边界开始，继续恢复优化器、额度、RNG 和 EMA，回放与原训练入口一样重新积累。并发模式下每次采样可见的最新完赛局随时序变化。`--pipeline --sync-train` 把更新集中到波尾，便于对照异步调度。`--pool-slots 0` 使用原始收集器。

## 复现

在 Windows 上使用仓库已有的 MSVC 和 Triton 设置。环境还有较高的 Inductor 编译并行度时，把 `TORCHINDUCTOR_COMPILE_THREADS` 设为 1。标准卡表和训练 checkpoint 由运行者提供。

    python -m pip install --force-reinstall --no-deps ./rust
    $cards = @('--cards','local-data/cards.json','--nobles','local-data/nobles.json','--standard-counts')
    $run = @('--backend','rust','--device','cuda','--amp','--checkpoint','results/az-50k-v1/best.pt','--training-signals','--c-scale','0.2','--determinization-pool','8','--compile','--waves','2','--eval-every','2','--eval-games','2','--eval-simulations','4','--no-final-eval','--keep-last','0','--replay-capacity','16000')
    python -m train.benchmark_pipeline --output-dir results/issue36/baseline -- @cards @run --pool-slots 256 --inference-batch 256 --games-per-wave 256 --batch-size 128
    python -m train.benchmark_pipeline --output-dir results/issue36/pipeline -- @cards @run --pipeline --pool-slots 2048 --inference-batch 1024 --games-per-wave 2048 --batch-size 512
    python -m train.benchmark_continuous @cards --checkpoint results/az-50k-v1/best.pt --pipeline --device cuda --amp --compile --seed 369905 --c-scale 0.2 --determinization-pool 8 --pool-slots 2048 --inference-batch 1024 --games 10000 --warmup-games 256 --report-every 1000 --output-dir results/issue36/stress

基准脚本将每波的分段计时、预热后的吞吐统计及 `nvidia-smi dmon` 原始数据存到独立目录。加 `--trace` 可另跑一次短 torch.profiler CPU/CUDA 轨迹。CUDA Event 的流内时间与 CPU 段时间存在重叠，因此各段耗时不应相加作为端到端墙钟时间。训练吞吐包含采集、学习及波尾等待，评估与 checkpoint 写入单独执行。

## 7940HX + RTX 4070 Laptop 实测

使用同一份 50K best checkpoint、标准牌表、开局种子、BF16、混合 16/128 次搜索和原训练信号。取编译预热后的第二波。同步对照为 256 槽、256 推理 batch、128 学习 batch、8 Rayon 线程。流水线配置为 2048 槽、每池 1024 推理 batch、512 学习 batch、16 Rayon 线程。下表的训练吞吐包含波尾等待。两组的采集吞吐分别为 952 和 2430 positions/s。相对 Issue #23 历史采集基线 1181 positions/s，本次流水线采集吞吐为 2.06 倍。

| 指标 | 256 槽同步 | 2048 槽流水线 |
| --- | ---: | ---: |
| 本波完赛局数 | 256 | 2048 |
| positions/s | 493 | 2065 |
| simulations/s | 20,612 | 86,666 |
| games/min | 440 | 1831 |
| pclk 中位数 / 峰值，MHz | 1125 / 2415 | 2580 / 2580 |
| 功耗中位数 / 峰值，W | 15 / 32 | 83 / 104 |
| SM 中位数 / 峰值，% | 36 / 52 | 76 / 98 |
| 显存带宽占用中位数 / 峰值，% | 8 / 38 | 77 / 100 |
| CUDA 预留峰值，MiB | 226 | 892 |

时钟、功耗及利用率来自 dmon 秒级采样，按波次墙钟窗口对齐。流水线同机训练吞吐提高 **4.18 倍**，低于工单预期的 8–12 倍。当前批次中，GPU 推理和 CPU 搜索仍占主要时间。实测第二波采集 57.03 秒，Learner 剩余更新等待 10.07 秒。

| 计时段 | 同步 ms/波 | 流水线 ms/波 | 同步 ms/千位置 | 流水线 ms/千位置 |
| --- | ---: | ---: | ---: | ---: |
| Rust MCTS + Encode | 6522.13 | 40548.21 | 378.27 | 292.58 |
| H2D PCIe | 682.19 | 1348.89 | 39.57 | 9.73 |
| GPU Forward | 8768.53 | 43406.47 | 508.56 | 313.21 |
| D2H PCIe | 243.17 | 931.69 | 14.10 | 6.72 |
| AdamW Backward | 9590.79 | 21065.83 | 556.25 | 152.00 |

卡表、贵族和 50K checkpoint 的 SHA-256 分别为 `23cd7b9672cb63ab91b02e56076e1e0e01afe69880ecc1e47b09773cefb8e49c`、`1f45d60e0da8dbdb53e27151b2e7897e49d229eabc21fe5fa72f88827cf1f558` 和 `acdfc5b983349e3280c5f0e09b01073f72cd028a5020d6252ff02cf3f0c26207`。

## 连续万局压测

冻结 50K checkpoint，使用 2048 个总槽位、1024 推理 batch、16 个 Rayon 线程、混合 16/128 次搜索、8192 行回放和种子 369905。先预热 256 局，再连续完成 **10,000 局**。0 截断，全部通过 Rust 的逐步库存校验，进程正常退出。正式采集耗时 182.61 秒，产生 670,666 个位置和 28,047,568 次模拟，对应 3672.64 positions/s、153,591 simulations/s、3285.66 games/min。有效叶批平均 933 行。

CUDA 预留峰值 194 MiB，进程工作集峰值 1.55 GiB，按千局采样的整机内存占用峰值为 14.24 GB。第 1000 局和第 8000 局的进程工作集分别是 1.55 GB 和 1.53 GB，期间 CUDA 预留量保持 194 MiB。

## 回归验证

- Rust 通过 `cargo fmt --check`、`cargo clippy --all-targets -- -D warnings` 和 8 项 `cargo test`。
- 全部 163 项 pytest 用例通过。CUDA 环境使用 Python 3.11 执行了 161 项。外部 Splendor-Zero 原生扩展依赖 Python 3.12，两项真实 Arena 用例在该版本单独通过。
- 1,000 个标准牌表的可达盘面上，GPU 展开与 Rust 和 Python FP32 编码的最大绝对差均为 0。经过 A/B CUDA Graph 的模型合法 argmax 与原编码模型一致 1,000/1,000。紧凑字节和回放标签测试覆盖对手暗保留牌隔离。
- CUDA 回归覆盖原路径和流水线路径的两波训练、续训、EMA 选模和 ONNX 校验。`--pipeline --sync-train` 用 1024 学习 batch 运行 32 局并完成 4 次更新，CUDA 预留峰值约 1.17 GiB。导出的 torch.profiler 轨迹含 CPU 标注和 CUDA kernel、memcpy 事件。

## 逐波监控

`fresh_value_loss` 是用该波采集时的冻结 WDL 模型，对完赛样本真实负／和／胜标签计算的交叉熵。每波从回放保留的本波位置中等距取至多 128 个，只额外跑一次无梯度前向。取样独立于训练的回放窗口和随机流。标量 value head 或空样本时记为 `null`。

`mean_rounds` 是该波完赛局的平均完整回合数。双方都结束一个玩家回合才计一个完整回合。支付、弃筹码和选贵族等微步仍属于所在的玩家回合。

### 256 局一波的连续十波验证

同一台 7940HX + RTX 4070 Laptop，沿用上面的 50K 权重、标准卡表、BF16 和 16/128 搜索预算。总槽位 256，每池推理 batch 128，学习 batch 512，16 个 Rayon 线程。使用上面的复现参数，将训练选项覆盖为下列配置。

    python -m train.benchmark_pipeline --output-dir results/issue36/ten-wave -- @cards @run --pipeline --pool-slots 256 --inference-batch 128 --batch-size 512 --games-per-wave 256 --waves 10 --eval-every 10 --replay-capacity 500000

十波共完成 2,560 局，0 截断，全部通过库存校验。156.20 秒内采集 167,219 个位置、执行 7,031,632 次模拟和 646 次优化器更新，训练吞吐为 **1,071 positions/s**。第 2–10 波的稳态吞吐为 **1,082 positions/s、45,515 simulations/s、997 games/min**。计时含自博弈、监控前向和优化器更新。评估及 checkpoint 写入单独计时。

| 波次 | 训练 positions/s | Fresh CE | 平均完整回合 |
| --- | ---: | ---: | ---: |
| 1 | 980 | 0.9793 | 29.68 |
| 2 | 1063 | 0.9621 | 29.34 |
| 3 | 1090 | 1.1348 | 29.66 |
| 4 | 1125 | 1.2007 | 29.48 |
| 5 | 1120 | 1.1002 | 30.12 |
| 6 | 992 | 1.6323 | 29.72 |
| 7 | 1147 | 1.2303 | 29.77 |
| 8 | 985 | 1.1214 | 30.00 |
| 9 | 1132 | 1.2831 | 29.74 |
| 10 | 1108 | 1.0622 | 30.11 |

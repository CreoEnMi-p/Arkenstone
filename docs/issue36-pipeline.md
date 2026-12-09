# Issue #36 原生训练流水线

使用与代码匹配的 Rust 扩展和 CUDA。训练通过 `--pipeline` 启用 A/B 池和紧凑回放，`--compile` 编译特征展开和模型，再由固定形状的 CUDA Graph 重放。常规训练默认总槽位 2048，拆成两个 1024 槽池。单批上限默认等于每个池的槽数，至多 2048。流水线模式每波默认运行与总槽位相同的局数，训练 batch 默认 512，可显式调到 1024。

两个池轮流把来自同一行动者视图的请求写进各自的页锁定内存。GPU 读取 A 时，CPU 可以推进 B 的搜索和规则状态。推理只传输有效输入行，尾批在设备上填充。结果通过 CUDA Event 交接，Rust 在等待后读出有效行。每局独立持有开局和搜索 RNG。提交按局分组并行执行，局内保留原回传顺序。

每个紧凑观测占 475 字节。它存储可见卡和贵族索引、行动者相对座位数据、银行与回合状态、原始物理估计和公开未知牌堆统计。在 GPU 上由同一牌表展开成原来的实体张量。ASP2 的观测字段标志区分紧凑与 FP32 行，原 ASP1 和 ASP2 记录仍可读取。回放为已完成局写入原有标签，采样后在 GPU 上展开观测。紧凑模式适用于至多 254 张卡和 254 张贵族，分值、费用与贵族需求范围为 0–15。

Learner 使用独立线程和 CUDA stream，局结束后按原回放额度触发优化器更新。演员在整波使用同一份冻结参数，下一波在沿用原模型存储地址的情况下更新权重。波尾等待剩余更新结束再评估和保存 checkpoint，因此快照最多落后一波。恢复从保存的波边界开始，继续恢复优化器、额度、RNG 和 EMA，回放与原训练入口一样重新积累。并发模式下每次采样可见的最新完赛局随时序变化。`--pipeline --sync-train` 把更新集中到波尾，便于对照异步调度。`--pool-slots 0` 使用原始收集器。

## 复现

在 Windows 上使用仓库已有的 MSVC 和 Triton 设置。环境还有较高的 Inductor 编译并行度时，把 `TORCHINDUCTOR_COMPILE_THREADS` 设为 1。标准卡表和训练 checkpoint 由运行者提供。

    python -m pip install --upgrade ./rust
    $cards = @('--cards','local-data/cards.json','--nobles','local-data/nobles.json','--standard-counts')
    $run = @('--backend','rust','--device','cuda','--amp','--checkpoint','results/az-50k-v1/best.pt','--training-signals','--c-scale','0.2','--determinization-pool','8','--compile','--waves','2','--eval-every','2','--eval-games','2','--eval-simulations','4','--no-final-eval','--keep-last','0','--replay-capacity','16000')
    python -m train.benchmark_pipeline --output-dir results/issue36/baseline -- @cards @run --pool-slots 256 --inference-batch 256 --games-per-wave 256 --batch-size 128
    python -m train.benchmark_pipeline --output-dir results/issue36/pipeline -- @cards @run --pipeline --pool-slots 2048 --inference-batch 1024 --games-per-wave 2048 --batch-size 512
    python -m train.benchmark_continuous @cards --checkpoint results/az-50k-v1/best.pt --pipeline --device cuda --amp --compile --seed 369905 --c-scale 0.2 --determinization-pool 8 --pool-slots 2048 --inference-batch 1024 --games 10000 --warmup-games 256 --report-every 1000 --output-dir results/issue36/stress

基准脚本将每波的分段计时、预热后的吞吐统计及 `nvidia-smi dmon` 原始数据存到独立目录。加 `--trace` 可另跑一次短 torch.profiler CPU/CUDA 轨迹。CUDA Event 的流内时间与 CPU 段时间存在重叠，因此各段耗时不应相加作为端到端墙钟时间。训练吞吐包含采集、学习及波尾等待，评估与 checkpoint 写入单独执行。

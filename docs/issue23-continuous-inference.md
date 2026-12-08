# Issue #23 连续自博弈与推理后端

`--pool-slots 0` 继续使用原同步采集器。正数启用 Rust 连续池。每局开局种子和两个座位的随机流在进池前分配。槽位完赛或到达微步上限后补进下一个种子。只有完赛局产生训练目标。Rust 每步检查真实世界的牌和筹码库存。每局以一个版本化字节块返回，Python 按列解码并写入固定容量回放，训练仍使用同一个原始 PyTorch 模型和 checkpoint 格式。

`--wave-samples K` 在当前根动作的同一淘汰轮内发出至多 K 次模拟，未回传访问计入选边。K=1 是原调度。纯推理可在无 Gumbel 扰动时启用 `--dominant-stop`。搜索按未来价值的上下界证明选着固定后停止。证明以同一盘面、根随机状态、波次策略和预算为参照。提前结束会改变 MT19937 消耗的随机数数量。需要在整局评测中固定每次搜索的随机种子时，双方同时使用 `--search-rng xoshiro`。

Rust 编码直接写入调用方缓冲。重复子节点按每个座位的完整物理特征依赖复用结果，单张牌购入回合数使用有界缓存。GPU 用固定页缓冲和一次合并回传。开启 `--compile` 时，尾批用真实首行填满固定宽度，搜索与回放只读取有效行。`--unpadding` 适用于无需多卡计划的 Color-Attention，在投影和注意力块阶段跳过空槽。当前定长编译和变长实体打包通过独立开关运行。

## 启用方式

重新安装与仓库匹配的 Rust 扩展。下列命令假设已准备标准 40/30/20 卡表、10 张贵族和 Color-Attention checkpoint。

```powershell
python -m pip install --upgrade ./rust
$cards = @('--cards','local-data/cards.json','--nobles','local-data/nobles.json','--standard-counts')
python -m train.gumbel_az @cards --backend rust --device cuda --amp `
  --checkpoint results/run/best.pt --pool-slots 256 --games-per-wave 512 `
  --wave-samples 8 --compile --output-dir results/issue23/train
python -m nn.export_onnx results/run/best.pt results/model.onnx @cards --verify `
  --int8 results/model-int8.onnx
python -m eval.quick_eval @cards --backend rust --device cpu --agent-a onnx `
  --checkpoint-a results/model.onnx --agent-b greedy --wave-samples 8 --simulations 128
```

ONNX 直接读取 #26 的策略和价值双输出图。带搜索时根和叶都由 ONNX Runtime CPU 计算。设置 `--simulations 0` 可单独使用策略头。旧导出默认启用物理特征，可以用 `--no-onnx-physics` 覆盖。FP32 图和静态 INT8 图分别保存，INT8 需用代表性局面校准。

Windows 编译测试使用 Triton Windows 3.7.1.post27、MSVC Developer PowerShell 和对应的 CUDA 开发文件。隔离安装时把 `CUDA_HOME` 指向 Triton 自带的 `triton/backends/nvidia`。该 Triton 版本的 MSVC 构建通过会话环境变量 `CL=/Dalloca=_alloca` 修复已知的 JIT 链接错误。[Triton Windows #50](https://github.com/triton-lang/triton-windows/issues/50)

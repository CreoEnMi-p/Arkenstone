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

## 正确性和数值

标准盘面使用 Ryzen 9 7940HX、RTX 4070 Laptop 8 GB、PyTorch 2.12.0+cu126、8 个 Rayon 线程和紧凑模型。卡表和贵族的 SHA-256 分别为 `23cd7b9672cb63ab91b02e56076e1e0e01afe69880ecc1e47b09773cefb8e49c`、`1f45d60e0da8dbdb53e27151b2e7897e49d229eabc21fe5fa72f88827cf1f558`。紧凑权重的 SHA-256 为 `f5377d36e7e32d6a1b845c70021cd1716fcc355a96e7882c5be117c087766163`。

| 检查 | 结果 |
| --- | --- |
| 32 模拟，早停与完整搜索 | 1,000/1,000 选着一致，共 32,000 → 31,509 次模拟 |
| FP32 Unpadding | 1,000 盘面，logits 最大误差 3.16e-6，value 最大误差 9.54e-7，合法 argmax 一致 |
| FP32 ONNX Runtime CPU | 同 1,000 盘面，logits 最大误差 2.98e-6，value 最大误差 9.84e-7，合法 argmax 1,000/1,000 |
| 静态 INT8 ONNX Runtime CPU | 同 1,000 盘面，合法 argmax 902/1,000，logits 最大误差 0.684，value 最大误差 0.379 |
| CUDA FP32 编译，更新原模型前后 | 32 盘面，两次均 32/32 argmax 一致，logits 最大误差均 9.54e-7 |
| CUDA BF16 编译，更新原模型前后 | 8 盘面，两次均 8/8 argmax 一致，logits 最大误差分别为 0.03125、0.046875 |
| 128 模拟，单波 1 → 8 次，自动根宽度 | 32 盘面，有效叶波次中位数 38 → 7，29/32 在 7 波内。后期单个合法动作的压力样例由 128 → 16 波 |
| 原生回放与槽位独立性 | 槽位和推理批量变化后，同种子逐局字节一致。观测、合法动作、结算、期限标签逐行与 Python 对照 |

## 采集吞吐

各组先预热 16 局，再以相同权重和测量种子 `23026` 采集 256 局。搜索预算为浅搜 16、深搜 128，深搜概率 25%。同步组使用 16 个游戏工作槽。连续组的推理容量为 256，叶批次只统计有效叶行。填充占比以根和叶合计的推理行数为分母。显存为 PyTorch 预留峰值，内存为进程工作集峰值。

| 模式 | positions/s | simulations/s | games/min | 有效叶行/批 | 填充比 | 显存 MiB | 内存 GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 同步，单波 1 次，CUDA Graph | 237.2 | 10145 | 242.3 | 15.9 | 25.8% | 492 | 1.43 |
| 128 槽，单波 8 次，eager | 338.3 | 14406 | 345.7 | 237.7 | 0.0% | 70 | 1.31 |
| 256 槽，单波 8 次，eager | 317.6 | 13521 | 324.4 | 239.0 | 0.0% | 70 | 1.35 |
| 128 槽，单波 8 次，compile | 1525.8 | 64990 | 1565.3 | 236.7 | 5.6% | 90 | 1.22 |
| 256 槽，单波 8 次，compile | 1581.6 | 67370 | 1622.6 | 243.5 | 2.5% | 66 | 1.16 |

256 槽编译组是同步组的约 6.7 倍位置吞吐。该对照同时改变调度、回放和推理实现。编译与 eager 的同槽对照保持对应的游戏种子、预算和网络权重。

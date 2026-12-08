# Issue #26 公开算牌与 Color-Attention

观测由原 26 个实体加 5 个颜色实体组成，共 31 个 token。公开未见集合等于卡表减去市场牌、双方购入牌和公开留牌。Python 与 Rust 均按卡表预计算统计，再减去当前公开牌。银行行补充各等级高分牌（至少 3 分）占比，颜色行补充该色在每级未见牌中的折扣占比和平均费用（除以 10）。隐藏留牌仍属于公开未见候选，实际牌堆为空时对应等级统计归零。颜色行同时编码各色银行库存、双方筹码和折扣、市场平均费用及双方缺口、贵族需求。

五个颜色行与原实体共同参与注意力。颜色头分别投影同色拿双、弃珠和黄金替代，颜色集合动作汇聚成员表征、无序两两交互及全局偏置。弃金仍由全局上下文输出。新主干采用 Pre-LN RMSNorm、SwiGLU 和逐头 QK 归一化。旧 checkpoint 由原 `architecture` 区分，加载时使用原权重形状和观测布局。

| 新主干 | 宽度 | 层数 | 参数量 |
| --- | ---: | ---: | ---: |
| compact（显式启用） | 128 | 4 | 852,123 |
| expanded | 192 | 5 | 2,423,579 |

## ONNX

```powershell
python -m pip install -e '.[train,onnx]'
python -m nn.export_onnx results/run/best.pt results/run/model.onnx --verify --cards local-data/cards.json --nobles local-data/nobles.json --standard-counts
```

输入为 FP32 实体张量与布尔合法掩码，输出为合法掩码后的策略 logits 与标量价值。标准 ONNX opset 17 使用动态批量大小。导出时暂时关闭 MHA fastpath 并在结束后恢复。`--verify` 在 ONNX Runtime CPU 上用 1、3、8 个可达局面组成的批次对照 PyTorch，检查误差小于 `1e-4`，并逐项比较合法掩码和 argmax。

## 实测结果

训练吞吐按采集阶段的累计位置数或模拟数除以采集阶段总耗时计算。端到端运行时间包含更新和写盘。

| 预算 | 主干 | 局数 | 末波用时（秒） | 位置/秒 | 模拟/秒 |
| --- | --- | ---: | ---: | ---: | ---: |
| 5,000 局 | 旧主干 | 5,000 | 1,018.9 | 410.25 | 17,423 |
| 5,000 局 | 31-token 紧凑档 | 5,000 | 1,299.4 | 376.79 | 15,920 |
| 600 秒 | 旧主干 | 2,800 | 595.9 | 391.23 | 16,584 |
| 600 秒 | 31-token 紧凑档 | 2,200 | 582.3 | 409.63 | 17,175 |

配对成绩从紧凑档视角计算。Elo 由对局得分换算，95% 区间按盘面对进行 20,000 次重采样。

| 预算 | 胜–负–和 | 胜率 | 平均分差 | 估计 Elo［95% 区间］ |
| --- | ---: | ---: | ---: | ---: |
| 5,000 局 | 234–22–0 | 91.41% | +6.50 | +411［+338, +509］ |
| 600 秒 | 91–165–0 | 35.55% | −2.38 | −103［−150, −60］ |

固定时间取紧凑档第 22 波与旧主干第 28 波。该窗口内紧凑档采集阶段的模拟吞吐高 3.6%，端到端在时限内完成 2,200 局，旧主干完成 2,800 局。固定 5,000 局时紧凑档采集阶段的模拟吞吐低 8.6%，端到端用时长 27.5%。双消融的验收门槛未通过。从头训练默认使用旧主干，Color-Attention 通过 `--arch color_attention` 或 `--preset compact|expanded` 显式启用。两个训练臂各使用一个相同的训练种子，配对区间描述评测盘面的变异。

标准 ONNX 构图通过 checker。对导出图的矩阵权重逐张量进行对称 INT8 打包后，紧凑档为 965,285 字节，第 22 波的训练快照为 969,045 字节。这是权重打包后的文件大小。

| 正确性检查 | 结果 |
| --- | --- |
| Python / Rust 编码 | 500 个标准盘面逐位对齐，覆盖打开和关闭物理特征 |
| 信息隔离 | 替换对手暗留身份并调整未见牌堆后，编码和模型输出完全一致 |
| ONNX Runtime WebAssembly CPU | 1、3、8 行动态批量，紧凑档、扩容档和第 22 波训练快照的最大误差为 1.79e-6，非法掩码及 argmax 完全一致 |
| Windows 原生 ONNX Runtime 1.22.1 CPU | 第 22 波训练快照的 logits 最大误差为 1.31e-6，value 为 5.82e-7，非法掩码及 argmax 完全一致。两档模型的原生 ONNX 回归均通过 |
| 回归测试 | cargo test 通过 7 项，pytest 通过 128 项，分 CPU、ONNX、CUDA 环境执行 |

## 自博弈对照

在 RTX 4070 Laptop GPU 的 CUDA BF16 环境下，使用标准 40/30/20 发展卡、10 张贵族和相同训练种子 `26719`。两档都是随机初始化，各运行 50 波，每波 100 局，16/128 次模拟的预算比例沿用默认设置。固定样本对照评估第 5,000 局的权重。固定时间对照的上限为 600 秒，双方各使用该时限内完成的最后一波权重。时间从训练循环启动起计，包含自博弈、样本收集、更新与之前波次的写盘。

通过 128 个盘面做两次换座评测，每次用不同于训练的独立种子。评测双方固定 16 次模拟，关闭残局改着和 Gumbel 扰动。

```powershell
$train = @('--seed', '26719', '--backend', 'rust', '--device', 'cuda', '--amp',
           '--cards', 'local-data/cards.json', '--nobles', 'local-data/nobles.json', '--standard-counts',
           '--num-workers', '64', '--rust-threads', '8', '--games-per-wave', '100',
           '--waves', '50', '--keep-last', '50', '--replay-capacity', '100000',
           '--eval-every', '50', '--eval-games', '8', '--no-final-eval')
python -m train.gumbel_az @train --arch entity_attention --output-dir results/issue26/legacy
python -m train.gumbel_az @train --preset compact --output-dir results/issue26/compact-31

$eval = @('--backend', 'rust', '--device', 'cuda', '--amp',
          '--cards', 'local-data/cards.json', '--nobles', 'local-data/nobles.json', '--standard-counts',
          '--parallel-games', '64', '--rust-threads', '8', '--agent-a', 'hybrid', '--agent-b', 'hybrid',
          '--hybrid-mode', 'always', '--simulations', '16', '--no-endgame', '--games', '256')
foreach ($condition in @('games', 'time')) {
    $seed = if ($condition -eq 'games') { 262025 } else { 262026 }
    $paths = foreach ($model in @('compact-31', 'legacy')) {
        $waves = (Get-Content "results/issue26/$model/gumbel_az.json" -Raw | ConvertFrom-Json).waves
        $wave = if ($condition -eq 'games') { $waves[-1] } else {
            $waves | Where-Object run_seconds -LE 600 | Select-Object -Last 1
        }
        'results/issue26/{0}/wave-{1:0000}.pt' -f $model, $wave.wave
    }
    python -m eval.quick_eval @eval --checkpoint-a $paths[0] --checkpoint-b $paths[1] --seed $seed --output "results/issue26/eval-$condition.json"
}
```

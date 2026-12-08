# Issue #26 公开算牌与 Color-Attention

等级行统计卡表减去市场牌、双方购入牌和公开留牌后的集合。每级编码五色折扣比例、0–5 分牌张数（除以 40）、五色平均费用（除以 10）和未见总张数（除以 40）。隐藏留牌仍属于公开未见集合，牌堆大小单独保留在银行行。颜色行编码各色银行库存、双方筹码和折扣、市场平均费用、双方缺口、贵族需求及各等级的未见供给。市场和贵族特征在对应集合为空时为零。

五个颜色行与原实体共同参与注意力。颜色头分别投影同色拿双、弃珠和黄金替代，颜色集合动作汇聚成员表征、无序两两交互及全局偏置。弃金仍由全局上下文输出。新主干采用 Pre-LN RMSNorm、SwiGLU 和逐头 QK 归一化。旧 checkpoint 由原 `architecture` 区分，加载时使用原权重形状和观测布局。

| 新主干 | 宽度 | 层数 | 参数量 | ONNX Runtime 动态 INT8 文件 |
| --- | ---: | ---: | ---: | ---: |
| compact（从头训练默认） | 128 | 4 | 852,251 | 1,019,501 字节 |
| expanded | 192 | 5 | 2,423,771 | 2,637,129 字节 |

INT8 文件大小包含权重、算子图和量化元数据。紧凑档文件小于 1 MiB。这里测量的是模型文件大小。

## ONNX

```powershell
python -m pip install -e '.[train,onnx]'
python -m nn.export_onnx results/run/best.pt results/run/model.onnx
```

输入为 FP32 实体张量与布尔合法掩码，输出为合法掩码后的策略 logits、局面价值、双方期限 logits 和分差。导出使用标准 ONNX opset 17 和动态批量大小。两档模型通过 ONNX checker，并在 ONNX Runtime CPU 上用 1 行和 3 行批次对照 PyTorch，合法输出的绝对误差小于 `1e-5`。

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
python -m train.gumbel_az @train --preset compact --output-dir results/issue26/compact

$eval = @('--backend', 'rust', '--device', 'cuda', '--amp',
          '--cards', 'local-data/cards.json', '--nobles', 'local-data/nobles.json', '--standard-counts',
          '--parallel-games', '64', '--rust-threads', '8', '--agent-a', 'hybrid', '--agent-b', 'hybrid',
          '--hybrid-mode', 'always', '--simulations', '16', '--no-endgame', '--games', '256')
foreach ($condition in @('games', 'time')) {
    $seed = if ($condition -eq 'games') { 262025 } else { 262026 }
    $paths = foreach ($model in @('compact', 'legacy')) {
        $waves = (Get-Content "results/issue26/$model/gumbel_az.json" -Raw | ConvertFrom-Json).waves
        $wave = if ($condition -eq 'games') { $waves[-1] } else {
            $waves | Where-Object run_seconds -LE 600 | Select-Object -Last 1
        }
        'results/issue26/{0}/wave-{1:0000}.pt' -f $model, $wave.wave
    }
    python -m eval.quick_eval @eval --checkpoint-a $paths[0] --checkpoint-b $paths[1] --seed $seed --output "results/issue26/eval-$condition.json"
}
```

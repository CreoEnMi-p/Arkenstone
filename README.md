# Arkenstone

Arkenstone 是配置驱动的资源市场研究环境，提供微步模拟、观测特征和种子配对评测。仓库附带 35 张合成发展卡和 5 张合成贵族，仅用于规则测试、Fuzz 和评测烟雾验证。

## 运行

需要 Python 3.11 或更新版本。以下命令在仓库根目录运行。

```powershell
python -m pip install -e '.[test]'
python -m pytest -q
python -m eval.quick_eval --games 200 --seed 42 --feature-samples 300 --output results/quick-eval.json
```

每对对局复用市场种子和 RandomAgent 种子，交换 GreedyAgent 的座次。JSON 报告包含胜负、先后手战绩、平均得分、平均行动回合数、引擎微步吞吐、策略延迟和可选特征延迟。单局超过诊断上限会报告种子和座次并退出。耗时随机器变化，固定种子可复现棋局结果。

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

## 参考资料

规则行为依据 Space Cowboys 的英文规则。外部卡表字段及裁判通信方向与 Splendor-Ref 对照，仓库的 Python 状态机、特征和基线为独立实现。 [官方英文规则](https://images-cdn.asmodee.us/filer_public/bb/99/bb99c065-fb11-4cad-a918-e02099fd1a36/spl01_rules.pdf) · [Splendor-Ref 参考版本](https://github.com/inhabae/Splendor-Ref/tree/118f894e80b62a65f42b4b20d7a16d8a96a37fec)

# 交通标识实验交接

> 2026-12-05，首轮因跨集合图片重复暂停。以下为原实验交接，当前任务和恢复条件见 [RESEARCH.md](RESEARCH.md)。

首轮执行方式见 [TRAFFIC_SIGNS.md](TRAFFIC_SIGNS.md)。原计划是收齐首轮结果后再决定新增组合。

## 已确定的约束

- 使用原 ZIP 和 `split_v1.json`，做 58 类整图分类。不裁标注框，不增加人工筛图、近重复审计或重新划分。
- 先跑两个 baseline。每项单因素实验从同一 baseline 出发；首轮主要用 ResNet-50 筛选，GoogLeNet 只复查入选配置。Adam 小学习率以 Adam `0.001` 为对照；固定学习率 20/40 轮和早停按同一条 40 轮日志回放。
- 调参看验证集 Macro-F1，同分比较 Top-1。Macro-Precision 和 Macro-Recall 只展示。确定最终方案前不看测试分数。

## 暂缓项及恢复条件

| 项目 | 何时再考虑 | 保留配置 |
| --- | --- | --- |
| Batch `16/64` | 模型表现稳定后，需要在显存、吞吐和效果之间取舍时 | `*_batch_16`、`*_batch_64` |
| 全局最大池化 | 当分类头或小目标表征值得单独比较时 | `*_pool_max` |
| Dropout、增大 L2 | 看到训练和验证差距明显，或多个种子都出现过拟合时 | `*_head_dropout_0_2`、`*_decay_0_001`；分开试 |
| ResNet-101 | ResNet-50 疑似受模型容量限制且有预算时 | `resnet_depth_101` |
| ResNet 宽度 | 有预算做单独的架构实验时 | `resnet_scratch_width_64` 对 `resnet_scratch_width_128`，两组都从零训练 |
| GoogLeNet 去辅助损失 | 需要分析 GoogLeNet 自身训练行为时 | `googlenet_no_aux` |
| 预训练主干激活、ResNeXt、更大输入分辨率 | 首轮和组合实验之后，且结果支持继续做架构或分辨率实验时 | 未注册；不预先混入组合 |

`*` 代表 `resnet` 或 `googlenet`。已注册的暂缓配置仍可通过 `traffic_signs.training.run()` 单独运行，只从首轮 Notebook 移出。默认继续不做翻转、强裁剪或复杂增强。

## 收到首轮结果后

1. 收齐 `comparison.csv`、`epoch_budget.csv` 和有用的逐轮／逐类结果；检查候选是否来自同一划分、Paddle 版本与训练预算。
2. 选最有希望的 1–2 个单项，与 baseline 用配对种子 `42`、`43`、`44` 比较。已有 `42` 的结果直接复用；其余用 `run(name, seed=43)` 等入口。种子只影响训练，不改变数据划分。记录 Macro-F1 的平均值和每个种子相对基线的差值。
3. 在 GoogLeNet 复查有收益的单项。再按结果给组合建预设，例如对比 baseline、只加 A、只加 B、A+B；不预设某个组合一定更好。
4. 最终冻结配置后评估测试集。若要验证对新拍摄来源的泛化，可另用独立来源单标识照片，不改本轮划分。

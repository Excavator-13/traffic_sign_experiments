# P05 结项后的 DenseNet-121 探索

- 更新时间：2026-12-11
- 阶段状态：`completed`
- 目标：在最终训练配置下比较 DenseNet-121 与 ResNet-50 的验证表现和训练代价。
- 依据：[D019](../../decisions.md#d019-准备结项后的-densenet-121-探索)
- 完成条件：回收种子 42 的配对结果，记录条件可比性及局限。

| ID | 任务 | 状态 | 依赖 | 验收 | 证据或入口 |
| --- | --- | --- | --- | --- | --- |
| P05-T001 | 准备训练入口 | `done` | D019 | 注册模型和实验配置，验证固定预算及独立输出入口 | [模型实现](../../../traffic_signs/training.py)、[Notebook](../../../traffic_sign_experiments.ipynb) |
| P05-T002 | 执行种子 42 验证对照 | `done` | P05-T001、启动授权 | 回收最佳验证 Macro-F1、同轮 Top-1、逐类结果及训练与验证耗时，记录与既有跑次的可比性 | [DenseNet-121 跑次](../../runs/20261211T005107958572Z-t24uzt47/summary.md)、[ResNet-50 参照](../../runs/2026-12-08-p03-cells2-6/summary.md) |

P05-T001 已通过 Python 与 Notebook 语法检查，并模拟核对分类头替换、预训练参数传递、固定训练预算、批次目录和默认不启动的行为。P05-T002 已实机验证官方预训练权重加载与 GPU 训练。

## 运行与回传

以 `resnet_no_aug` 种子 42（`20261208T012446907306Z-9dzqs4sf`）为参照。DenseNet-121 使用相同划分与 [D010](../../decisions.md#d010-首轮采用训练图限长与验证缓存) 输入口径，关闭增强，ImageNet 预训练后全量微调，固定 20 轮。按验证 Macro-F1 选最佳轮，同分比较 Top-1，再取最早轮次。耗时对照需核对设备、软件环境和数据加载方式。结论适用于该验证划分和种子。

运行时记录实际源码提交和工作区差异。批次输出位于 `outputs/zodiac_cap448/densenet-exploration/` 下的新目录。回收 `preflight.json`、`batch_status.json` 和跑次中的 `summary.json`、`history.csv`、`validation_per_class.csv`，记录权重位置，并用实际 Run ID 建立摘要。

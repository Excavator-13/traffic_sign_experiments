# 中国交通标识整图分类

> 2026-12-05，首轮因跨集合图片重复暂停。以下保留原协议与配置，当前任务和审计见 [RESEARCH.md](RESEARCH.md)。

## 环境与依赖

`requirements.txt` 用于主实验（`traffic_sign_experiments.ipynb` 和 `traffic_signs/`），按 AI Studio 导出的 `pip` 清单固定 PaddlePaddle、NumPy、Pillow 和 Paddle 的 Protobuf 兼容版本。`conda` 清单记录的是 `/opt/conda` 的 Python 3.6.3 基础环境，不能据此认定 Notebook 内核版本。在 Notebook 内运行 `import sys; print(sys.executable, sys.version)` 可确认实际环境。

## 在 AI Studio 运行

1. 使用 PaddlePaddle 2.4.0 的 GPU 环境，将 `traffic_sign_experiments.ipynb` 和 `traffic_signs/` 放在 Notebook 的工作目录。无需上传参考项目的 `.py`、`.ipynb` 或单独的 `annotations.csv`。
2. 打开 `traffic_sign_experiments.ipynb`，先跑 `prepare()` 和 `smoke(check_ablations=True)`。后者检查两个模型、新对照的训练路径，以及 Paddle 是否真的给主干应用 `0.1×` 学习率，不产生正式指标。首次下载权重需 AI Studio 能访问 Paddle 的模型仓库。
3. 先跑两个 baseline，再用 ResNet-50 做单因素筛选。GoogLeNet 的对照单元格留给入选候选，不需要首轮全部做一遍。每个实验可独立运行，不用改参数，也不要点击“运行全部”。
4. 汇集不同实例的 `runs/<实验名>/<运行编号>/summary.json`，保留目录层级，运行 `summarize()` 生成 `comparison.csv`。运行 `replay_epoch_budget()` 能生成 `epoch_budget.csv`，但必须同时保留固定学习率 40 轮实验的 `history.csv`。后续换对话从 [NEXT_ROUND.md](NEXT_ROUND.md) 接着做。

默认数据路径为 `/home/aistudio/data/data107275/archive(5).zip`，脚本直接读取其中的 `annotations.csv` 与同级 `images/`，无需解压。默认输出到 `/home/aistudio/work/traffic_signs`。每次运行保存独立的 `config.json`、`history.csv`、`validation_per_class.csv`、`summary.json` 和最佳 `best.pdparams`，重跑不会覆盖以前的结果。汇总按数据划分、Paddle 版本和训练种子分组，每组取各实验最近一次完整的运行。

`run()` 默认显示当前轮次、已完成批次、平均训练损失和本轮训练预计剩余时间，并提示何时开始验证。在首尾批次及间隔约 10 秒后的批次更新，不需要安装额外依赖。传入 `progress=False` 可关闭这些中途提示，每轮指标仍会照常输出。

## 数据与指标

- 当前 CSV 有 6,164 条标注、5,998 个唯一文件名、58 个类别。同文件名的重复标注只有一个类别，合并为一个整图样本；若以后遇到一图多类，会报错而不是随意取一个标签。框不参与训练、验证或推理。
- 沿用现有 `split_v1.json`：固定种子按类别分层，比例接近 80/10/10。类别 `9` 只有两张，分给训练和验证，不进入测试。不加人工筛图、近重复审计或新的划分策略，所有跑次共用原划分。
- 基线将整图等比缩放并补边到 `224×224`，只在训练时扰动亮度和对比度。保整图增强对照在此基础上缩小到原适配尺寸的 `85%–100%`，在画布内偏移至多画布边长的 `5%`，始终保留整张图。不做翻转、裁剪或旋转，验证和推理不使用随机增强。
- 在验证集按 Macro-F1 选最佳 epoch，同分时比较 Top-1。Macro-Precision 和 Macro-Recall 只展示，不用于选模或早停。三个宏平均指标均只计入有真实样本的类别；有真实样本但无预测的类别，Precision 记为 0。验证和最终测试都输出逐类 Precision、Recall、F1 和样本计数。旧跑次只要保留 `validation_per_class.csv`，汇总时就能补算 Macro-Precision 和 Macro-Recall；只有旧版 `summary.json` 时这两列留空。
- 少数类别只有 1 张验证图，小幅分差不宜直接当作改进；用额外训练种子复查最有希望的设置。调参只用验证集，测试集留到配置定下来再跑。

## 第一轮配置

两个 baseline 分别是 ResNet-50（宽度 64）和 GoogLeNet：从 ImageNet 权重全量微调，使用全局平均池化、SGD + Momentum `0.9`、固定学习率 `0.001`、L2 `1e-4`、batch `32`、`20` 个 epoch。GoogLeNet 的两个辅助损失各乘 `0.3`，验证和推理只使用主输出。

| 实验项          | 对照配置                                                                                                                                                                   |
| --------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Momentum 学习率 | `0.0003`、`0.003`，对照基线的 `0.001`                                                                                                                                      |
| 学习率调度      | 初始学习率仍为 `0.001`，从固定学习率改为逐 epoch 余弦退火；实际学习率写入 `history.csv`                                                                                    |
| Adam            | `0.001` 与 Momentum baseline 作同学习率对照；`0.0001`、`0.0003` 各自与 Adam `0.001` 比较。比较优化器族时用相同训练预算下各自最好的配置                                     |
| 微调策略        | 分别跑主干学习率为分类头的 `0.1×`、冻结主干只训练分类头两项。冻结时固定 BatchNorm 运行统计。GoogLeNet 将三个最终 Linear 层定义为分类头，辅助分支里已预训练的投影层仍算主干 |
| 图像增强        | 分别跑关闭 baseline 的亮度／对比度增强、在 baseline 上增加轻微整图缩放和位置增强                                                                                           |
| 类别权重        | 按训练集类别数量的平方根倒数给交叉熵加权；验证指标不加权                                                                                                                   |
| Epoch 与早停    | 跑一次固定学习率 `40` 轮，回放得到前 `20` 轮最佳、全 `40` 轮最佳、连续 `6` 轮未改进会停在哪里。不为早停另开训练                                                            |
| 轻量参照        | ResNet-18，使用对应的 ImageNet 预训练权重                                                                                                                                  |

预算有限时，优先用 ResNet-50 跑类别加权、保整图增强和微调策略。若已经计划运行某模型固定学习率的 40 轮，可以不另跑其 20 轮单元格：缺少独立 20 轮结果时，`comparison.csv` 将该跑次前 20 轮的最佳标记为推导的 baseline（`derived_from`）。40 轮余弦的前 20 轮不能代替 20 轮余弦，因为调度周期不同。40 轮运行只保留全程最佳权重，回放或前 20 轮的最佳轮次如果不同，得到的是比较分数，不是可直接推理的模型。

## 最终测试和整图推理

确定最终配置后，可把下面的 `run_dir` 换成该次训练实际返回的目录。不要把汇总里推导的 baseline 运行目录当成 20 轮 checkpoint。`predict_image` 的 `category` 是 CSV 里的数字类别；`score` 是主分类头的 softmax 分数，不等于准确率，也不能判断图中有没有标识或能否归入训练过的 58 类。

```python
from traffic_signs.training import evaluate_test, predict_image

evaluate_test(run_dir)
predict_image(run_dir, "single_sign.jpg")
```

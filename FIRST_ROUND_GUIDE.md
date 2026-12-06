# 十二生肖首批实验本机指南

各自在自己的电脑上训练。**每个正式跑次都用 PaddlePaddle 的 `traffic_signs/training.py` 入口。为保证可比性，请勿用 PyTorch 版跑分工实验。** 先向组长领取同一版代码和已清理的 `zodiac_300.zip`。下面的代码从项目根目录运行。

首轮分工实验统一启用训练图长边 448 和原验证图的预处理缓存。模型输入为 224×224。数据输入的对照证据见 [T003](research/runs/20261206T122906040412Z-ixorcsoh/summary.md)。

## 1. 准备环境和数据

- 使用全组约定的 **PaddlePaddle 2.4.0**。原项目的 [依赖说明](requirements.txt)对应 Python 3.9、Linux x86_64 和 NVIDIA CUDA 11.7 环境。CPU 环境使用对应的 Paddle CPU 包。无法安装该版本时，先把系统、芯片和报错发给组长统一处理。
- 将数据包放在 `outputs/zodiac/zodiac_300.zip`，先按[数据报告](research/analyses/2026-12-06-zodiac-dataset/report.md)核对 SHA-256。包内带固定划分，所有人直接使用这份包。
- `DEVICE = None` 时，Paddle 入口自动选择可用 GPU 或 CPU。配对的全量微调和冻结主干应在同一机器、设备与 Paddle 环境运行。首次预检需要加载 ImageNet 权重。

## 2. 预检并运行分配到的实验

把下面代码放进一个 Python 脚本或 Notebook 单元，从仓库根目录执行。[研究侧回传要求](research/phases/P02/baselines-guide.md)

```python
import json
from pathlib import Path

import paddle

from traffic_signs.cached_images import prepare_training_images
from traffic_signs.data import load_index
from traffic_signs.training import run, select_device, smoke

OUTPUT = Path("outputs/zodiac_cap448")
ARCHIVE = Path("outputs/zodiac/zodiac_300.zip")
DEVICE = None
EXPERIMENTS = ("resnet_backbone_lr_0_1",)  # 按组长的分工替换

assert paddle.__version__ == "2.4.0", paddle.__version__
index = load_index(ARCHIVE, OUTPUT)
counts = {split: len(samples) for split, samples in index.samples.items()}
assert len(index.labels) == 12
assert counts == {"train": 3600, "val": 650, "test": 660}, counts
assert index.split_id == "b1e1326f54b34bc686ab21d4a0d350b763afd12976ab34c1b928931e3c5f4ccf", index.split_id
_, train_inputs = prepare_training_images(index, OUTPUT, 448)
assert train_inputs["images"] == 3600 and train_inputs["resized"] == 3135
device = select_device(DEVICE)
smoke(ARCHIVE, OUTPUT, device, check_ablations=True)
print("Split ID:", index.split_id)
(OUTPUT / "preflight.json").write_text(json.dumps({
    "status": "pass", "split_id": index.split_id, "counts": counts,
    "paddle": paddle.__version__, "device": device, "train_inputs": train_inputs,
}, indent=2), encoding="utf-8")

for experiment in EXPERIMENTS:
    run(experiment, ARCHIVE, OUTPUT, device, seed=42, adaptive_budget=True,
        train_max_side=448, cache_validation=True)
```

首次预检生成本地衍生训练包，后续自动复用。按分工填写实验名和种子。预检失败时把完整错误发给组长。

## 3. 训练轮数和选模

**每个实验都传 `adaptive_budget=True`。** 先跑到第 20 轮。第 16–20 轮的平均验证 Macro-F1 比第 11–15 轮高出 **超过 0.01**，自动续训到第 40 轮。第 40 轮同理，比较第 36–40 轮和第 31–35 轮，改善过门就继续到第 60 轮。程序保留当前训练状态并自动续训。每组既报告前 20 轮内的最佳成绩，也报告全程最佳成绩和实际完成轮数。最佳权重按验证 Macro-F1 选，同分比较 Top-1。测试集留到配置冻结后。

## 4. 回传结果

跑次在 `outputs/zodiac_cap448/runs/<实验名>/<运行编号>/`，生成 `summary.json` 表示训练完成。交回 `preflight.json` 和完整跑次目录，包含配置、逐轮日志、`budget_checks.json`、逐类报告、摘要及 `best.pdparams`。附上代码版本、设备与 Paddle 版本、运行时长和退出状态。保留原目录层级，便于组长核对配对。

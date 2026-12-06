# 训练图限长与验证缓存对照

P02-T003 根据 [D009](../../decisions.md#d009-先对照训练图限长与验证缓存)执行。参照组是 [T002 全量微调](../../runs/20261206T100030999864Z-xr666un6/summary.md)。沿用同一份 `zodiac_300.zip`、划分、种子 42、Paddle 2.4.0 和 `resnet_baseline` 的固定 20 轮配置。记录设备、驱动、Pillow 版本及预训练权重身份，尽量使用同型号 GPU。机器不同则在比较耗时注明差异。

训练图衍生包只含训练样本。长边大于 448 的图先按 EXIF 方向转成 RGB，再用 Lanczos 等比缩放，存成无损 PNG，保留原 ZIP 成员名用于查找。其余样本保留原始字节。随机亮度、对比度与模型的 224×224 输入维持现有配置。验证侧从原包按原流程生成 float32 输入并缓存于本次进程内，650 张图约占 373 MiB。最终测试继续使用原包。

## 执行入口

从项目根目录运行下列脚本。实际实例目录不同时，修改 `archive` 指向原始数据包。原包通过 [数据报告](../../analyses/2026-12-06-zodiac-dataset/report.md)的 SHA-256 与划分 ID 核对。

```python
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import paddle

from traffic_signs.cached_images import prepare_training_images, sha256
from traffic_signs.data import load_index, write_json
from traffic_signs.training import WholeImageDataset, run, select_device

archive = Path("outputs/zodiac/zodiac_300.zip")
output = Path("outputs/zodiac_cap448")
assert sha256(archive) == "d2af50994583ba5261fe48b3e7daa3ccc66d6e281d996d7fa5fc2b720d83685c"
assert paddle.__version__ == "2.4.0", paddle.__version__
device = select_device("gpu:0")
assert (paddle.ones([1]) + 1).numpy().item() == 2
index = load_index(archive, output)
assert index.split_id == "b1e1326f54b34bc686ab21d4a0d350b763afd12976ab34c1b928931e3c5f4ccf"
_, train_inputs = prepare_training_images(index, output, 448)
assert train_inputs["images"] == 3600 and train_inputs["resized"] == 3135

with ZipFile(archive) as zipped:
    samples = index.samples["val"]
    subset = [samples[0], samples[325], samples[-1]]
    dataset = WholeImageDataset(zipped, subset, 224)
    expected = [dataset[i] for i in range(len(subset))]
    dataset.cache_pixels()
    for i, (image, label) in enumerate(expected):
        actual, actual_label = dataset[i]
        assert np.array_equal(image, actual) and label == actual_label

write_json(output / "preflight.json", {
    "status": "pass", "split_id": index.split_id, "paddle": paddle.__version__,
    "device": device, "train_inputs": train_inputs, "validation_parity_samples": len(subset),
})
run("resnet_baseline", archive, output, device, seed=42, adaptive_budget=False,
    train_max_side=448, cache_validation=True)
```

记录衍生包首次生成用时和实际训练起止时间。保留 `preflight.json`、跑次目录、完整执行日志与实际源码版本。用训练及验证的逐轮计时和端到端耗时判断提速，用同一验证集的最佳 Macro-F1、Top-1 和逐类召回判断效果。原基线只有端到端耗时，单独报告新跑次分段时长。跑满 20 轮后回报结果。

本地由 Pillow 12.3.0 生成衍生包，共 3,600 张，3,135 张缩图，465 张保留原始字节。检查全部成员的 ZIP CRC 与尺寸，并逐一核对 650 份缓存张量及标签与在线预处理逐字节一致。实例侧生成并记录其实际 Pillow 版本对应的衍生包。GPU 和正式跑次待执行。

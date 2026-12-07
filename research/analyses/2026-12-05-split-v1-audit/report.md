# 首轮数据划分泄露审计

日期：2026-12-05  
类型：数据检查与首轮结果核对  
任务：P01-T002  
问题：为什么多种模型在首轮接近满分，现有划分能否衡量对新图片的泛化。

## 数据与代码身份

- 数据为 [AI Studio 中国交通标志](https://aistudio.baidu.com/dataset/detail/107275/file) 的 `archive(5).zip`，ZIP 的 SHA-256 为 `e29812dcad5782bafeb64ba36da561d7b770432a1f505e9630c7ca7a0fe088f8`。
- 划分为 `split_v1`，种子 42，完整 ID 为 `2ad1a6ce6eed5cff9b873c8cc71690b44020912458bdf9b1e3b645b0583e3991`。本地 Paddle、PyTorch 划分实现重建的条目一致，且与现存 manifest 和回传 ID 一致。
- 审计代码基准是 `db0e5e47967086d8678aed4bc0ad445cb0748f6d`，划分源码与基准无差异。各回传跑次未记录源码 commit，能由划分 ID 核对数据与拆分，无法独立确认远端完整代码身份。

## 已回传跑次

这四个跑次均使用预训练和训练种子 42。表中指标取各自按验证 Macro-F1 选出的最佳轮次，逐类有效样本量与重建验证集一致。

| 实验 | 运行 ID | 框架 | 最佳 epoch | 验证正确数 | 验证 Macro-F1 |
| --- | --- | --- | ---: | ---: | ---: |
| `resnet_baseline` | `20261205T094402886645Z-_8rc5mk1` | Paddle 2.4.0 | 10 | 602/602 | 1.0000 |
| `googlenet_baseline` | `20261205T095252309277Z-ueatwo43` | Paddle 2.4.0 | 13 | 602/602 | 1.0000 |
| `resnet_depth_18` | `20261205T100132713886Z-bn_7a8js` | Paddle 2.4.0 | 5 | 601/602 | 0.9992 |
| `resnet_epochs_40` | `20261205T111044601322Z-owjuff8d` | PyTorch 2.8.0+cu128，torchvision 0.23.0+cu128 | 18 | 602/602 | 1.0000 |

框架与预算不同的跑次不用于配对消融。对全部四个跑次而言，训练与评估的样本重叠使分数无法支持泛化结论。审计仅检查测试集成员，未计算模型测试分数。

## 重叠与来源

| 集合 | 文件数 | 训练集已含相同字节的文件数 |
| --- | ---: | ---: |
| 训练 | 4,795 | |
| 验证 | 602 | 503（83.6%） |
| 测试 | 601 | 528（87.9%） |

文件名互斥。5,998 个文件按 SHA-256 归为 2,398 种内容，相同内容的类别标签一致。全部文件按命名规律可配成 2,999 对，例如验证集的 `000_0019.png` 和训练集的 `000_1_0019.png`。每对的图片字节和标注均相同。验证和测试还有 110 个共同的内容哈希，部分也出现在训练集。

[Kaggle 发布版](https://www.kaggle.com/datasets/dmitryyemelyanov/chinese-traffic-signs)自述为原始 TSRD 的转换版。直接下载的 v2 前 149,995,545 字节与本地 ZIP 一致，已覆盖 2,371 对完整副本。下载超时，未核验剩余字节。原始站点当时未能访问，副本最初在哪一步产生仍未知。

后续通过无 `www` 的官网入口找到了原始发布包，并确认原版已经存在副本和跨集合重复。详见[原始 TSRD 预检](../2026-12-05-original-tsrd-check/report.md)。

## 去重后支持量

58 类的逐类样本量中位数为 25.5，最少 1 张，最多 191 张。按 PNG 字节去重后，以下 5 类即使每个集合只放 1 张也无法覆盖训练、验证、测试。

| 类别 | 9 | 53 | 19 | 25 | 33 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 不同内容数 | 1 | 1 | 2 | 2 | 2 |

| 每类最少不同内容数 | 达标类别 | 这些类的图片数 |
| --- | ---: | ---: |
| 10 | 45/58 | 2,346 |
| 20 | 36/58 | 2,228 |
| 30 | 26/58 | 1,992 |

近重复和拍摄来源尚未审计。这些数字是按内容计数的上限，同来源分组后可用于划分的独立组数可能更少。20 张一类在约 10% 的验证配额下通常只有两张，一张就会改变该类召回 50 个百分点。表中阈值用于观察规模，尚未选作纳入条件。

## 复核

从项目根目录运行。复核只在临时目录生成 manifest。

```bash
shasum -a 256 'archive(5).zip'
python3 -B - <<'PY'
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from traffic_signs.data import ARCHIVE, load_index

with TemporaryDirectory() as output:
    index = load_index(ARCHIVE, output)
    print("split ID:", index.split_id)

groups = defaultdict(list)
with ZipFile(index.archive) as archive:
    for split, samples in index.samples.items():
        for name, label in samples:
            content_hash = sha256(archive.read(name)).digest()
            groups[content_hash].append((split, name, index.labels[label]))

print("files and unique contents:", sum(map(len, groups.values())), len(groups))
for left, right in combinations(index.samples, 2):
    shared = [
        group for group in groups.values()
        if {left, right} <= {split for split, _, _ in group}
    ]
    print(left, right, len(shared), Counter(
        split for group in shared for split, _, _ in group if split in (left, right)
    ))

assert all(len({label for _, _, label in group}) == 1 for group in groups.values())
counts = Counter(group[0][2] for group in groups.values())
print("unique contents by category:", sorted(counts.items()))
for minimum in (10, 20, 30):
    eligible = [count for count in counts.values() if count >= minimum]
    print(minimum, len(eligible), sum(eligible))
PY
```

三个 Paddle 跑次的回传指标可按上表的实验名和运行 ID，在 `outputs/runs/` 下核对 `summary.json` 与 `validation_per_class.csv`。第四个跑次的原始回传文件已随旧实现清理，其指标保留于审计表。

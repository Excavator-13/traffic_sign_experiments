# 十二生肖数据审计与固定划分

- 类型：audit
- 任务：P02-T001
- 输入：本地 `signs/`，按 `train/valid/test` 和 12 个类别目录组织。原数据下载页由用户提供，页面所供文件与本地输入的逐张一致性未独立核验。原始文件的路径和 SHA-256 见导出的 `selection.csv`。[AI Studio 原数据下载页](https://aistudio.baidu.com/datasetdetail/68755)
- 执行环境：Python 3.11、NumPy 2.4.6、Pillow 12.3.0。源码基准为 `4797d02`，执行的是随本报告保存的 [prepare.py](prepare.py)。

脚本按解码后的 RGB 像素检查完全相同的图，对 32×32 灰度缩略图以相关系数 ≥ 0.99 找高相似候选，合并成连通组。同标签组保留一张，优先保留测试、验证、训练。每类用固定的 `42 + 类别编号` 从筛后的训练图中抽取 300 张。

原始训练、验证、测试各有 7,197、650、660 个有图片扩展名的文件。排除 3 个无法解码的训练文件和 1 个 HTML 文件。跨集合有 2 对像素相同的图，另有 9 对高相似候选。抽看候选确认存在同图加水印和不同压缩，没有发现跨类连通组。导出保留全部 650 张验证图和 660 张测试图，训练固定为 3,600 张。缩略图筛查可能漏掉重裁剪、视角变化或同一拍摄序列，未逐张核验来源。

## 复现与核对

组员从原图重建固定训练包时，按[本机指南](../../../FIRST_ROUND_GUIDE.md)，使用 [repack.py](repack.py) 和[固定样本清单](selected_images.csv)。脚本验证选中原图及最终 ZIP 的 SHA-256。使用现有本地 `signs/` 重建后，ZIP 已与固定训练包逐字节核对通过。下方命令用于复跑最初的数据筛选与审计。

```sh
OPENBLAS_NUM_THREADS=4 python -B research/analyses/2026-12-06-zodiac-dataset/prepare.py signs outputs/zodiac
shasum -a 256 outputs/zodiac/zodiac_300.zip
```

| 产物 | 路径或身份 |
| --- | --- |
| 固定数据包 | `outputs/zodiac/zodiac_300.zip` |
| 数据包 SHA-256 | `d2af50994583ba5261fe48b3e7daa3ccc66d6e281d996d7fa5fc2b720d83685c` |
| 划分 ID | `b1e1326f54b34bc686ab21d4a0d350b763afd12976ab34c1b928931e3c5f4ccf` |
| 样本映射与审计 | `outputs/zodiac/selection.csv`、`outputs/zodiac/audit.json` |

数据包通过 ZIP CRC 检查。所有已登记的跨集合候选对最多保留一侧。两个数据索引实现得到同一划分 ID 与样本列表，且无 `splits.json` 的测试包继续使用原分层算法。正式训练统一使用 Paddle。

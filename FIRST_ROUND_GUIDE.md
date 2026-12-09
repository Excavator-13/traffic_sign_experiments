# 十二生肖配对多种子复查执行指南

本轮任务为 P03-T002。用种子 `43`、`44` 各跑三组，核验关闭增强和构图增强在不同训练种子下的表现。先跑两个种子的 ResNet-50 全量微调基线，再跑四组增强候选。种子 `42` 沿用已有跑次。六组完成后回传产物。[本轮决定 D011](research/decisions.md#d011-优先复查构图增强与关闭增强)

六组统一使用固定数据划分、训练图长边 448、模型输入 224×224，以及原验证图的预处理缓存。同一种子的三组尽量在同一台机器、同一环境执行。[T003 基线记录](research/runs/20261206T122906040412Z-ixorcsoh/summary.md)

## 1. 准备数据和环境

沿用首轮 AutoDL 实例时，工作目录为 `/root/autodl-tmp/ai-exp-p03-t001-cell1`。其中已核对的 `outputs/zodiac/zodiac_300.zip` 和 `traffic_signs/` 可直接复用。将本地包含提交 `3ef0bce` 的配对复查 Notebook 同步到该目录，保留首轮 Notebook 副本。沿用首轮的 `/root/miniconda3/bin/python`，启动时设置 `OMP_NUM_THREADS=1`，将 `/root/miniconda3/lib` 前置到 `LD_LIBRARY_PATH`。[首轮实例执行记录](research/runs/2026-12-08-p03-cells2-6/summary.md)

从发布页下载并解压原始数据，让项目根目录下的 `signs/` 直接包含 `train/`、`valid/` 和 `test/`。如果解压到别的位置，把命令中的 `signs` 换成包含这三个目录的路径。[AI Studio 原数据下载页](https://aistudio.baidu.com/datasetdetail/68755)

在项目根目录运行以下命令。脚本只用 Python 标准库，按固定清单复制样本、校验每张原图并生成 `outputs/zodiac/zodiac_300.zip`。如果遇到缺文件或哈希不一致，把报错发给组长。已领取组长提供的固定 ZIP 时，直接把它放在同一输出路径即可。

```sh
python research/analyses/2026-12-06-zodiac-dataset/repack.py signs outputs/zodiac
```

- 使用组长提供的代码版本和 **PaddlePaddle 2.4.0** GPU 环境。优先沿用首轮的 AutoDL RTX 3080 环境，首轮制包使用 Pillow 9.3.0。需要新建环境时，Paddle 安装命令见 [依赖说明](requirements.txt)。
- 首次训练需要加载 ResNet-50 的 ImageNet 预训练权重。预检生成限长训练图包，同一批次内复用，制包需要几分钟。

## 2. 在 Notebook 一键启动

从项目根目录打开 [实验 Notebook](traffic_sign_experiments.ipynb)，选择准备好的 PaddlePaddle 2.4.0 内核。直接运行「配对多种子复查」下的一个代码单元格。它会先核对数据包、划分和 GPU，再依次跑完六组。

单元格会显示进度和批次目录，路径为 `outputs/zodiac_cap448/p03-t002/batch.*/`。若预检失败或训练中断，保留原批次。修正问题后把 `traffic_signs/batches.py` 中的 `PAIRED_SEEDS` 改成剩余跑次，再运行同一格。每次启动都会创建独立目录，跑次目录中有 `summary.json` 即表示训练完成。

## 3. 训练停止条件

六组均按 D007 执行。先跑到第 20 轮，用第 16–20 轮的平均验证 Macro-F1 减去第 11–15 轮均值，差值严格大于 0.01 时继续到第 40 轮。第 40 轮同样比较第 36–40 轮和第 31–35 轮，超过阈值则继续到第 60 轮。程序自动记录预算判定和逐轮验证结果。测试集留到配置冻结后。[续训决定 D007](research/decisions.md#d007-统一训练预算并按末段改善续训)

## 4. 回传结果

把本批次的 `preflight.json`、`batch_status.json` 和完整的 `runs/` 目录交给组长，保留 `runs/<实验名>/<运行编号>/` 层级。每个完成的跑次目录包含 `config.json`、`history.csv`、`budget_checks.json`、`validation_per_class.csv`、`summary.json` 和 `best.pdparams`。`input_cache/` 可在本地重建。

回传消息附上执行人、代码提交及本地改动、机器和 GPU。失败或中断时，回传已有文件和 Notebook 的完整报错。

Notebook 入口的六组调用顺序和中断处理已做模拟核验。2026-12-08 在首轮实例上核对了数据包、训练模块、Paddle 2.4.0、Pillow 9.3.0 和 GPU 基本运算，已检查的条件与首轮一致。整批 Notebook 预检和正式训练待执行，跑次条件可比性以实际回传为准。

2026-12-08 实例执行补记。使用 `screen` 和 Python 运行独立 Notebook 副本中的配对复查单元格。实际入口、预检与回传验收见 [P03-T002 跑次记录](research/runs/2026-12-08-p03-t002-batch-ubsizg7o/summary.md)。

# 十二生肖首轮实验本机指南

课程要求使用 PaddlePaddle，本项目统一使用 **PaddlePaddle 2.4.0**。首轮实验从项目根目录的 [首轮 Notebook](traffic_sign_experiments.ipynb) 开跑。先向组长确认代码版本和分工编号。

首轮分工实验统一启用训练图长边 448 和原验证图的预处理缓存。模型输入为 224×224。数据输入的对照证据见 [T003](research/runs/20261206T122906040412Z-ixorcsoh/summary.md)。

## 1. 准备数据和环境

从发布页下载并解压原始数据，让项目根目录下的 `signs/` 直接包含 `train/`、`valid/` 和 `test/`。如果解压到别的位置，把命令中的 `signs` 换成包含这三个目录的路径。[AI Studio 原数据下载页](https://aistudio.baidu.com/datasetdetail/68755)

在项目根目录运行以下命令。脚本只用 Python 标准库，按固定清单复制样本、校验每张原图并生成 `outputs/zodiac/zodiac_300.zip`。如果遇到缺文件或哈希不一致，把报错发给组长。已领取组长提供的固定 ZIP 时，直接把它放在同一输出路径即可。

```sh
python research/analyses/2026-12-06-zodiac-dataset/repack.py signs outputs/zodiac
```

- 使用全组约定的 **PaddlePaddle 2.4.0**。原项目的 [依赖说明](requirements.txt)对应 Python 3.9、Linux x86_64 和 NVIDIA CUDA 11.7 环境。CPU 环境使用对应的 Paddle CPU 包。无法安装该版本时，先把系统、芯片和报错发给组长统一处理。
- 从项目根目录，用装有 PaddlePaddle 的同一 Python 环境启动 Jupyter。需要安装 Jupyter 时，执行下面的命令。首次训练需要加载 ImageNet 权重。

```sh
python -m pip install notebook ipykernel
python -m notebook
```

## 2. 预检并运行分配到的实验

打开 [traffic_sign_experiments.ipynb](traffic_sign_experiments.ipynb)，选择装有 PaddlePaddle 2.4.0 的内核，运行「公共预检」。预检核对数据包身份和可用设备，并生成或复用本地衍生训练包。首次制包需要几分钟。

看到「预检通过」后，运行你编号对应的一个训练格，同一格内的实验会依次开跑。保持 Notebook 里的实验参数，种子统一为 42。预检或训练失败时把完整报错发给组长。

## 3. 训练轮数和选模

Notebook 对首轮每个新跑次统一启用续训规则。先跑到第 20 轮，用第 16–20 轮的平均验证 Macro-F1 减去第 11–15 轮均值，差值严格大于 0.01 就续训到第 40 轮。第 40 轮比较第 36–40 轮和第 31–35 轮，超过同一个阈值就继续到第 60 轮。余弦退火从开跑起按 60 轮定义日程。

先按前 20 轮内的最佳验证 Macro-F1 比较，同时记录全程最佳成绩和实际轮数。选模同分时比较 Top-1，再取较早轮次。两档 Adam 小学习率与本轮 `resnet_adam` 比，其余与已完成的 [T003 基线](research/runs/20261206T122906040412Z-ixorcsoh/summary.md) 比。测试集留到配置冻结后。

## 4. 回传结果

跑次在 `outputs/zodiac_cap448/runs/<实验名>/<运行编号>/`，生成 `summary.json` 表示训练完成。交回 `outputs/zodiac_cap448/preflight.json` 和完整跑次目录，包含配置、逐轮日志、`budget_checks.json`、逐类报告、摘要及 `best.pdparams`。保留原目录层级，附上执行人、实际代码提交、机器与设备、运行时长和运行状态。中断或失败时交回已有文件及完整报错。

发布前已用实际数据包核对预检的数据输入，并用模拟训练检查六个分工格的调用。组员本机的 Paddle 环境由各自的 Notebook 预检确认。

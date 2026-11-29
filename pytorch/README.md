# 交通标识整图分类（PyTorch）

本目录是可单独运行的 PyTorch 项目。不导入 Paddle 版文件，不读取 `.pdparams`，不需要单独的 `annotations.csv`。直接提供原始数据 ZIP；默认只在本目录的 `outputs/` 下生成数据划分、模型权重和报告。自定义 `--output` 时也请使用 PyTorch 专用目录。

## 环境与运行

在本目录运行以下命令，用原始 ZIP 的绝对路径替换示例路径。默认设备按 CUDA、Apple MPS、CPU 的顺序选择，也可通过 `--device` 指定。用 NVIDIA 机器正式训练时，请确认所装 PyTorch wheel 与驱动兼容。

```bash
cd pytorch
conda create -n traffic-signs-torch python=3.11 pip
conda activate traffic-signs-torch
python -m pip install -r requirements.txt

ARCHIVE='/path/to/archive(5).zip'
python -m traffic_signs_torch prepare --archive "$ARCHIVE"
python -m traffic_signs_torch smoke --archive "$ARCHIVE" --check-ablations
python -m traffic_signs_torch run resnet_baseline --archive "$ARCHIVE"
python -m traffic_signs_torch run googlenet_baseline --archive "$ARCHIVE"
python -m traffic_signs_torch summarize
```

`smoke` 默认不下载权重；加 `--pretrained` 可顺便检查 ImageNet 权重下载和加载。正式 baseline 会加载 torchvision 的 `IMAGENET1K_V1`。也可以用同一 Conda 环境打开 `traffic_sign_experiments_torch.ipynb`，从本目录运行，并先填写 ZIP 路径。

## 实验与输出

- 使用与 Paddle 版一致的 `split_v1.json` 算法、类别顺序、整图缩放补边、增强和指标。可以把旧的 `split_v1.json` 复制到 `outputs/` 进行核对；数据内容或划分不一致会直接报错。
- `python -m traffic_signs_torch list` 列出实验名。按验证集 Macro-F1 选最佳轮次，同分时比较 Top-1；先跑本项目自己的 baseline，再跑单因素对照。不要将 Paddle 指标混入实验差值。
- torchvision 的 GoogLeNet 没有可用的预训练辅助分类头。训练时保留两个辅助损失（各乘 `0.3`），评估时只用主输出。两个完整辅助头都放进分类头参数组，因此冻结主干或降低主干学习率时，辅助头仍能正常学习；这与 Paddle 版只把三个最终线性层作为分类头的定义不同。
- 在 MPS 上，GoogLeNet 辅助头遇到 `14×14 → 4×4` 这类不能整除的池化时，使用等价的分块平均。前向和反向仍在 GPU 上运行，不需要调整输入尺寸或关闭辅助头。
- 每次运行保存到 `outputs/runs/<实验名>/<运行编号>/`，包含 `config.json`、`history.csv`、`validation_per_class.csv`、`summary.json` 和 `best.pt`。`best.pt` 仅保存最佳模型权重，不用于中断续训。
- `python -m traffic_signs_torch replay` 根据完整的固定学习率 40 轮记录回放前 20 轮成绩和早停；回放选出的轮次只有恰好是全程最佳时才有对应的 `best.pt`。

确定最终配置后，再使用实际运行目录评估测试集或预测：

```bash
RUN_DIR='outputs/runs/resnet_baseline/实际运行编号'
python -m traffic_signs_torch test "$RUN_DIR" --archive "$ARCHIVE"
python -m traffic_signs_torch predict "$RUN_DIR" single_sign.jpg
```

预测返回 CSV 的原始类别编号和主分类头的 softmax 分数，不判断图片里是否存在交通标识。清理本项目环境可运行 `conda deactivate`，再运行 `conda env remove -n traffic-signs-torch`。

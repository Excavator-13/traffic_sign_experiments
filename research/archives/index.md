# 产物索引

截至 2026-12-05，首轮回传材料和审计均在本地项目，未封存。原始训练材料位于 Git 忽略的输出目录。

| 对象 | 内容和位置 | 保存状态 | 备份 |
| --- | --- | --- | --- |
| `split_v1` 输入 | 根目录的 `archive(5).zip`，本地 manifest 为 `pytorch/outputs/split_v1.json`。身份与复核命令见[审计报告](../analyses/2026-12-05-split-v1-audit/report.md) | 本地存在 | 未核验 |
| 首轮已回传跑次 | `outputs/runs/`，具体 ID 见[跑次表](../analyses/2026-12-05-split-v1-audit/report.md#已回传跑次)。每个跑次有 `config.json`、`summary.json`、`history.csv` 和 `validation_per_class.csv` | 本地存在，四个跑次的权重未见于回传目录 | 组员端权重、其他跑次与备份未核验 |
| 数据泄露审计 | [审计报告](../analyses/2026-12-05-split-v1-audit/report.md)及其中的复核命令 | 本地文档 | 未核验 |
| 原始 TSRD 预检 | [预检报告](../analyses/2026-12-05-original-tsrd-check/report.md)，归档片段可按文档从发布源获取 | 本地报告，输入片段位于临时目录 | 未核验 |
| 近重复初筛 | [初筛报告](../analyses/2026-12-05-near-duplicate-screen/report.md)与复核脚本 | 本地文件 | 未核验 |
| 清洗版数据 | `outputs/tsrd_clean/` 下的 ZIP、划分和分类统计，见[清洗版记录](../analyses/2026-12-05-near-duplicate-screen/report.md#清洗版数据) | 本地生成，可由原包重建 | 未核验 |
| 清洗版 ResNet-50 基线 | 本地 `outputs/tsrd_clean/runs/resnet_baseline/20261205T130122133737Z-_1vqy3j0/` 中的 `summary.json`、`config.json`、`history.csv`、`validation_per_class.csv`、`best.pdparams`。见[跑次记录](../runs/20261205T130122133737Z-_1vqy3j0/summary.md) | 已从原实例提取，2026-12-05 五个文件的 SHA-256 均与原实例一致 | 保有本地与原实例副本 |
| 冻结主干 20 轮 | 本地 `outputs/tsrd_clean/runs/resnet_freeze_backbone/20261206T083010690893Z-iwxpq2va/`，见[跑次记录](../runs/20261206T083010690893Z-iwxpq2va/summary.md) | 已从 RTX 3080 实例提取，2026-12-06 五个文件的 SHA-256 均与实例一致 | 保有本地与实例副本 |
| 冻结主干 40 轮 | 本地 `outputs/tsrd_clean/runs/resnet_freeze_backbone_epochs_40/20261206T083756881089Z-jpr2yu7g/`，见[跑次记录](../runs/20261206T083756881089Z-jpr2yu7g/summary.md) | 已从 RTX 3080 实例提取，2026-12-06 五个文件的 SHA-256 均与实例一致 | 保有本地与实例副本 |
| 十二生肖固定划分 | 本地 `signs/` 输入及 `outputs/zodiac/` 派生产物，身份与重建命令见[数据报告](../analyses/2026-12-06-zodiac-dataset/report.md) | 本地可用，未封存 | 未核验 |

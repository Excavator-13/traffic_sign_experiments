# 产物索引

截至 2026-12-05，首轮回传材料和审计均在本地项目，未封存。原始训练材料位于 Git 忽略的输出目录。

| 对象 | 内容和位置 | 保存状态 | 备份 |
| --- | --- | --- | --- |
| `split_v1` 输入 | [审计报告](../analyses/2026-12-05-split-v1-audit/report.md)记录发布源、SHA-256 和复核命令。本地 manifest 为 `outputs/tsrd_split_v1/split_v1.json` | 2026-12-06 回收并校验后删除 RTX 3080 实例副本。项目换题后删除本地 ZIP | 其他副本未核验 |
| 旧交通标志首轮回传 | `outputs/runs/` 保留三个 Paddle 跑次的配置、摘要、逐轮日志和逐类结果。原四个跑次见[跑次表](../analyses/2026-12-05-split-v1-audit/report.md#已回传跑次) | 其他框架跑次的本地回传已随旧实现清理。三个 Paddle 跑次的权重未见于回传目录 | 组员端权重、其他跑次与备份未核验 |
| 数据泄露审计 | [审计报告](../analyses/2026-12-05-split-v1-audit/report.md)及其中的复核命令 | 本地文档 | 未核验 |
| 原始 TSRD 预检 | [预检报告](../analyses/2026-12-05-original-tsrd-check/report.md)，归档片段可按文档从发布源获取 | 本地报告，输入片段位于临时目录 | 未核验 |
| 近重复初筛 | [初筛报告](../analyses/2026-12-05-near-duplicate-screen/report.md)与复核脚本 | 本地文件 | 未核验 |
| 清洗版数据 | 可从原 ZIP 重建，见[清洗版记录](../analyses/2026-12-05-near-duplicate-screen/report.md#清洗版数据) | 2026-12-06 回收并校验后删除 RTX 3080 实例副本。项目换题后删除本地 ZIP | 其他副本未核验 |
| 清洗版 ResNet-50 基线 | 本地 `outputs/tsrd_clean/runs/resnet_baseline/20261205T130122133737Z-_1vqy3j0/` 中的 `summary.json`、`config.json`、`history.csv`、`validation_per_class.csv`、`best.pdparams`。见[跑次记录](../runs/20261205T130122133737Z-_1vqy3j0/summary.md) | 已从原实例提取，2026-12-05 五个文件的 SHA-256 均与原实例一致 | 保有本地与原实例副本 |
| 冻结主干 20 轮 | 本地 `outputs/tsrd_clean/runs/resnet_freeze_backbone/20261206T083010690893Z-iwxpq2va/`，见[跑次记录](../runs/20261206T083010690893Z-iwxpq2va/summary.md) | 已从 RTX 3080 实例提取，2026-12-06 五个文件的 SHA-256 均与实例一致 | 保有本地与实例副本 |
| 冻结主干 40 轮 | 本地 `outputs/tsrd_clean/runs/resnet_freeze_backbone_epochs_40/20261206T083756881089Z-jpr2yu7g/`，见[跑次记录](../runs/20261206T083756881089Z-jpr2yu7g/summary.md) | 已从 RTX 3080 实例提取，2026-12-06 五个文件的 SHA-256 均与实例一致 | 保有本地与实例副本 |
| 十二生肖固定划分 | 本地 `signs/` 输入及 `outputs/zodiac/` 派生产物，身份与重建命令见[数据报告](../analyses/2026-12-06-zodiac-dataset/report.md) | 本地可用，未封存 | 未核验 |
| 十二生肖中止跑次 `20261206T095201018782Z-43zcs30w` | 本地 `outputs/zodiac/t002-interrupted/`，见[跑次记录](../runs/20261206T095201018782Z-43zcs30w/summary.md) | 配置、历史、日志及当时最佳权重已回收，原件仍在实例 | 其他副本未核验 |
| 十二生肖全量微调 `20261206T100030999864Z-xr666un6` | 本地 `outputs/zodiac/runs/resnet_baseline/20261206T100030999864Z-xr666un6/`，见[跑次记录](../runs/20261206T100030999864Z-xr666un6/summary.md) | 配置、历史、逐类指标、摘要、预算判定和最佳权重已回收，六项 SHA-256 与实例一致 | 保有本地和实例副本 |
| 十二生肖冻结主干 `20261206T105455071217Z-4aflbp_6` | 本地 `outputs/zodiac/runs/resnet_freeze_backbone/20261206T105455071217Z-4aflbp_6/`，见[跑次记录](../runs/20261206T105455071217Z-4aflbp_6/summary.md) | 六项跑次文件及 `outputs/zodiac/t002/` 中的共享执行状态与日志已回收，SHA-256 与实例一致 | 回收时有本地和实例副本 |
| 十二生肖限长与缓存 `20261206T122906040412Z-ixorcsoh` | 本地 `outputs/zodiac_cap448/runs/resnet_baseline/20261206T122906040412Z-ixorcsoh/` 和 `outputs/zodiac_cap448/t003/`，见[跑次记录](../runs/20261206T122906040412Z-ixorcsoh/summary.md) | 跑次目录、预检、执行脚本、日志和状态共 11 项已回收，SHA-256 与实例一致。实例衍生训练包可按指引重建 | 回收时有本地和实例副本 |
| 十二生肖首轮第一格 `20261207T123526642742Z-glkmo61t` | 本地 `outputs/zodiac_cap448/p03-t001-cell1/`，实例 `/root/autodl-tmp/ai-exp-p03-t001-cell1/`，见[跑次记录](../runs/20261207T123526642742Z-glkmo61t/summary.md) | 六项跑次文件、预检、两份日志和两份退出码共 11 项已回收，SHA-256 与实例一致 | 回收时有本地和实例副本，其他备份未核验 |
| 十二生肖首轮第 2–6 格 | 本地 `outputs/zodiac_cap448/p03-t001-cells2-6/`，实例 `/root/autodl-tmp/ai-exp-p03-t001-cell1/`，见[跑次记录](../runs/2026-12-08-p03-cells2-6/summary.md) | 9 个跑次的权重及结果、整批日志和预检共 56 项已回收，SHA-256 与实例清单一致 | 回收时有本地和实例副本，其他备份未核验 |
| 十二生肖配对复查 `batch.ubsizg7o` | 本地 `outputs/zodiac_cap448/p03-t002/`，实例 `/root/autodl-tmp/ai-exp-p03-t001-cell1/` 下同名批次目录，见[跑次记录](../runs/2026-12-08-p03-t002-batch-ubsizg7o/summary.md) | 六组权重及结果、Notebook、日志、退出码和批次元数据共 42 项已回收，SHA-256 与实例清单一致。`SHA256SUMS` 保留实例工作目录相对路径，本地的 Notebook、日志和退出码在批次目录的上一层 | 回收时有本地和实例副本，未封存，其他备份未核验 |
| 十二生肖 GoogLeNet 复查 `batch.wtaswccz` | 本地 `outputs/zodiac_cap448/p03-t003/`，实例 `/root/autodl-tmp/ai-exp-p03-t001-cell1/` 下同一相对路径，见[跑次记录](../runs/2026-12-09-p03-t003-batch-wtaswccz/summary.md) | 三组权重及结果、Notebook、启动器、日志、退出码和批次元数据已回收，SHA-256 与实例清单一致。清单采用实例工作目录相对路径，本地 Notebook 副本在 `outputs/zodiac_cap448/p03-t003/`。训练图缓存可重建 | 回收时有本地和实例副本，未封存，其他备份未核验 |
| 十二生肖只开构图配对 `batch.uljjf05f` | 本地 `outputs/zodiac_cap448/p03-t004/`，实例 `/root/autodl-tmp/ai-exp-p03-t001-cell1/` 下同一相对路径，见[跑次记录](../runs/2026-12-09-p03-t004-batch-uljjf05f/summary.md) | 两组权重及结果、Notebook 副本、启动器、日志、退出码和批次元数据共 22 项已回收，SHA-256 与实例清单一致；`input_cache/` 为可重建训练图包，未回收 | 回收时有本地和实例副本，未封存，其他备份未核验 |
| 十二生肖冻结主干复查 `batch.8g_vn0ki` | 本地 `outputs/zodiac_cap448/p03-t005/`，实例 `/root/autodl-tmp/ai-exp-p03-t001-cell1/` 下同一相对路径，见[跑次记录](../runs/2026-12-09-p03-t005-batch-8g_vn0ki/summary.md) | 权重及结果、Notebook 副本、启动器、日志、退出码和批次元数据共 15 项已回收，SHA-256 与实例清单一致；`input_cache/` 为可重建训练图包，未回收 | 回收时有本地和实例副本，未封存，其他备份未核验 |
| 十二生肖最终测试评估（三种子） | 本地 `outputs/zodiac_cap448/p04-t001/` 保留评估 JSON、三份逐类 CSV 和脚本副本；结果副本与说明见[评估报告](../analyses/2026-12-09-final-test-evaluation/report.md) | 评估 JSON、三份逐类 CSV 和脚本共 5 项，SHA-256 与实例一致 | 回收时有本地和实例副本，未封存，其他备份未核验 |
| 十二生肖基线测试对照（三种子） | 本地 `outputs/zodiac_cap448/p04-t002/` 保留评估 JSON、逐类 CSV 和脚本副本；结果副本与说明见[对照报告](../analyses/2026-12-09-baseline-test-comparison/report.md) | 评估 JSON 与三份逐类 CSV，SHA-256 与实例一致；种子 42 基线权重由本地副本上传实例后校验一致 | 回收时有本地和实例副本，未封存，其他备份未核验 |
| DenseNet-121 种子 42 `20261211T005107958572Z-t24uzt47` | 本地 `outputs/zodiac_cap448/densenet-exploration/batch.1ht5cquh/`，实例 `/root/autodl-tmp/ai-exp-p05.5uPI9C0e/` 下同一相对路径。见[跑次摘要](../runs/20261211T005107958572Z-t24uzt47/summary.md) | 最佳权重、逐轮和逐类结果、配置、预检、批次状态、退出码及两份日志共 10 项已回收，SHA-256 与实例一致。在本地批次目录执行 `shasum -a 256 -c SHA256SUMS` 可复核 | 回收时有本地和实例副本，未封存，其他备份未核验 |

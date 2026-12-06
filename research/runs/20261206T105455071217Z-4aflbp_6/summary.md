# 十二生肖 ResNet-50 冻结主干 20 轮

- 任务：P02-T002
- 状态：succeeded，退出码 0
- 时间：北京时间 2026-12-06 18:54:53 至 19:48:11，约 53 分 18 秒
- 条件：RTX 3080、Paddle 2.4.0、种子 42、源码 `c92f53b15057b8d9aca171c50087bd93fa8c1a0b`
- 证据：[执行脚本](../../analyses/2026-12-06-zodiac-baselines/worker_fixed20.py)、[GPU 预检](../../analyses/2026-12-06-zodiac-baselines/preflight_fixed20.json)、[数据身份](../../analyses/2026-12-06-zodiac-dataset/report.md)

依 [D008](../../decisions.md#d008-t002-首批只运行-20-轮)跑满 20 轮。预检中只有分类头的两个张量变化。第 13 轮验证 Macro-F1 最佳，为 0.9279，Top-1 为 92.77%（603/650）。第 20 轮验证 Macro-F1 为 0.9235，Top-1 为 92.31%（600/650）。

第 11–15 轮平均 Macro-F1 为 0.92573，第 16–20 轮为 0.92381，差值为 −0.00192，低于原续训阈值 0.01。正式训练停在第 20 轮，测试集未评估。

回传的六项文件均与实例 SHA-256 相同，见[产物索引](../../archives/index.md)。

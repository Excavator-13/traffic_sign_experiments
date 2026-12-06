# 十二生肖 ResNet-50 全量微调中止跑次

- 任务：P02-T002
- 状态：interrupted，SIGTERM，退出码 143
- 源码基准：`c92f53b15057b8d9aca171c50087bd93fa8c1a0b`
- 执行：本会话通过 SSH 在 RTX 3080 实例运行，Paddle 2.4.0，GPU `gpu:0`
- 证据：[实际启动脚本](../../analyses/2026-12-06-zodiac-baselines/worker.py)、[预检](../../analyses/2026-12-06-zodiac-baselines/preflight.json)和[数据身份](../../analyses/2026-12-06-zodiac-dataset/report.md)

按原自动续训设置启动。用户随后要求在第 20 轮停止并先回报。进程在第 2 轮完成后中止，随后按 [D008](../../decisions.md#d008-t002-首批只运行-20-轮)从相同初始条件重启两组。两轮的配置、历史和当时最佳权重保存在[产物索引](../../archives/index.md)所列位置。该跑次没有完成第 20 轮或写出正式摘要。

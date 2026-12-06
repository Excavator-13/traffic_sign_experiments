# 十二生肖整图分类

课程项目已换为十二生肖识别。组员各自在本机运行，正式结果统一用 `traffic_signs/` 的 PaddlePaddle 入口。全组使用同一版代码、同一份固定划分和相同的训练协议。

- [当前状态](research/state.md)和[阶段计划](research/phases/P02/plan.md)记录进度与验收。
- [实验协议](research/phases/P02/protocol.md)定义数据边界、基线参数、20→40→60 续训规则与选模方式。
- [组员本机指南](FIRST_ROUND_GUIDE.md)提供本机环境、预检、训练和回传步骤。
- [后续实验交接](NEXT_ROUND.md)记录首轮筛选到组合实验的顺序和暂缓候选。

首批先比较 ResNet-50 全量微调与冻结主干、只训练分类头。两组先跑 20 轮，再按验证 Macro-F1 的末段改善决定是否继续。验证集用于筛选和选模，测试集留到配置冻结之后。

交通标识阶段的记录见 [P01](research/phases/P01/plan.md)。历史协议可用 `git show 4797d02:TRAFFIC_SIGNS.md` 查阅。

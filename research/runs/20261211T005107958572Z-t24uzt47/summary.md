# DenseNet-121 种子 42 验证对照

- 所属任务：P05-T002，运行成功，退出码 0。2026-12-11 08:48:29 至 09:02:25（北京时间），本会话在 AutoDL RTX 3080 的后台 `screen` 执行。
- 源码：`62dc8ecd513b3b8de0639fb7944a46bac25f3bb8`，无本轮源码差异。预检记录的 10 个模块 SHA-256 均与该提交一致。
- 对照：[P03-T001 的 ResNet-50](../2026-12-08-p03-cells2-6/summary.md)，跑次 `20261208T012446907306Z-9dzqs4sf`。

## 执行与可比性

在实例目录 `/root/autodl-tmp/ai-exp-p05.5uPI9C0e`，设置 `OMP_NUM_THREADS=1`，将 `/root/miniconda3/lib` 前置到 `LD_LIBRARY_PATH`，通过 `/root/miniconda3/bin/python -u -c 'from traffic_signs.batches import run_densenet_exploration; run_densenet_exploration(seed=42, device="gpu:0")'` 调用 Notebook 的同一 runner。使用 [P05 固定预算](../../phases/P05/plan.md#运行与回传)，批次预检通过。官方 DenseNet-121 预训练权重 `DenseNet121_pretrained.pdparams` 的 SHA-256 为 `789411841af49d44acc446974ca4e6dc0a5b45a5d99e09555929a29c756d448c`。[预检](../../../outputs/zodiac_cap448/densenet-exploration/batch.1ht5cquh/preflight.json) · [批次状态](../../../outputs/zodiac_cap448/densenet-exploration/batch.1ht5cquh/batch_status.json) · [运行日志](../../../outputs/zodiac_cap448/densenet-exploration/batch.1ht5cquh/worker.log)

验证指标与历史 ResNet-50 跑次**可比**。划分和训练图缓存 SHA-256 均相同，使用同种子、同一配置的原验证图内存缓存、224 输入、批量 32、关闭增强、ImageNet 预训练后全量微调。配置中的轮数上限有差异，DenseNet 固定 20 轮，ResNet-50 采用改善门并实际训练 20 轮，两者均用同一规则选最佳轮。

耗时**有条件可比**。均为 RTX 3080、PaddlePaddle 2.4.0、CUDA 运行时 11.2、cuDNN 运行时 8.1 和 Pillow 9.3.0，数据加载均为单进程。跨日独立运行一次，未核对 GPU 时钟和历史负载，因此耗时只反映两次观测。表中耗时由逐轮 CSV 累加，排除预检、缓存准备和权重下载。

## 结果

| 模型 | 最佳轮 | 验证 Macro-F1 | 同轮 Top-1 | 正确数 | 训练秒 | 验证秒 | 合计秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DenseNet-121 | 18 | 93.21% | 93.23% | 606 / 650 | 646.22 | 14.80 | 661.02 |
| ResNet-50 | 20 | 95.54% | 95.54% | 621 / 650 | 633.21 | 12.57 | 645.79 |
| DenseNet-121 相对差值 | | −2.32 个百分点 | −2.31 个百分点 | −15 | +13.01 | +2.23 | +15.23（+2.36%） |

按逐轮日志重选最佳轮，并以 12 类逐类 F1 的均值和正确数重算两项主指标，均与摘要一致。DenseNet-121 的单类 F1 降幅最大的是龙（−8.12 个百分点）和羊（−6.42 个百分点），增幅最大的是猴（+2.84 个百分点）。结论限于种子 42 和当前验证划分。[逐轮 CSV](../../../outputs/zodiac_cap448/densenet-exploration/batch.1ht5cquh/runs/densenet_no_aug/20261211T005107958572Z-t24uzt47/history.csv) · [逐类 CSV](../../../outputs/zodiac_cap448/densenet-exploration/batch.1ht5cquh/runs/densenet_no_aug/20261211T005107958572Z-t24uzt47/validation_per_class.csv)

### 第 20 轮改善门

用原 `budget_decision` 对 20 轮历史事后核算。第 11–15 轮平均验证 Macro-F1 为 0.9297009745，第 16–20 轮为 0.9269090309，差值 −0.002791943597（−0.279 个百分点）。[D007](../../decisions.md#d007-统一训练预算并按末段改善续训) 要求差值严格大于 0.01 才续训至第 40 轮，判定为停止。

产物位置和校验见[产物索引](../../archives/index.md)。

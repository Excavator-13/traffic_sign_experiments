"""P04-T001 测试集一次性评估：resnet_no_aug 种子 42/43/44。

在项目根目录运行，例如：

  python evaluate_test.py --output outputs/zodiac_cap448/p04-t001 \
      --run 42=outputs/zodiac_cap448/runs/resnet_no_aug/20261208T012446907306Z-9dzqs4sf \
      --run 43=... --run 44=...

每个跑次取验证集最佳轮权重，测试集只前向一次；不参与选模。
"""

import argparse
from pathlib import Path
from zipfile import ZipFile

import paddle

from traffic_signs.cached_images import sha256
from traffic_signs.data import load_index, write_json
from traffic_signs.training import WholeImageDataset, evaluate, restore, select_device, write_csv


class CudaBatches:
    """CPU 数据加载，按批阻塞拷贝到 GPU，避免 pinned memory 分配失败。"""

    def __init__(self, batches):
        self.batches = batches

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        device_id = int(paddle.device.get_device().split(":")[-1])
        for images, labels in self.batches:
            yield images.cuda(device_id, blocking=True), labels.cuda(device_id, blocking=True)


def test_batches(zipped, samples, config):
    dataset = WholeImageDataset(zipped, samples, config.image_size)
    batches = paddle.io.DataLoader(
        dataset, batch_size=config.batch_size, shuffle=False, drop_last=False,
        num_workers=0, return_list=True, places=paddle.CPUPlace(),
        use_buffer_reader=False,
    )
    return CudaBatches(batches)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True, help="seed=run_dir")
    parser.add_argument("--output", required=True)
    parser.add_argument("--archive", default="outputs/zodiac/zodiac_300.zip")
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument("--allow-augmentation", action="store_true",
                        help="允许评估开启增强的跑次；默认只接受关闭增强的配置")
    args = parser.parse_args()
    jobs = [(int(seed), Path(path)) for seed, path in (item.split("=", 1) for item in args.run)]

    archive = Path(args.archive)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)
    paddle.fluid.reader.use_pinned_memory(False)

    index = load_index(archive, output)
    counts = {split: len(samples) for split, samples in index.samples.items()}
    assert counts == {"train": 3600, "val": 650, "test": 660}, counts
    assert index.split_id == "b1e1326f54b34bc686ab21d4a0d350b763afd12976ab34c1b928931e3c5f4ccf", index.split_id

    report = {
        "archive": str(archive),
        "archive_sha256": sha256(archive),
        "split_id": index.split_id,
        "counts": counts,
        "paddle": paddle.__version__,
        "device": device,
        "seeds": {},
    }
    for seed, run_dir in jobs:
        directory, metadata, config, model = restore(run_dir, device)
        assert metadata["split_id"] == index.split_id, (directory, metadata["split_id"])
        if not args.allow_augmentation:
            assert metadata["config"]["augmentation"] is False, metadata["config"]
        with ZipFile(index.archive) as zipped:
            scores, per_class = evaluate(model, test_batches(zipped, index.samples["test"], config), index.labels)
        csv_name = f"seed{seed}_per_class.csv"
        write_csv(output / csv_name, per_class)
        report["seeds"][str(seed)] = {
            "run_dir": str(run_dir),
            "weights_sha256": sha256(directory / "best.pdparams"),
            "best_epoch": metadata["best"]["epoch"],
            "validation_macro_f1": metadata["best"]["macro_f1"],
            "augmentation": metadata["config"]["augmentation"],
            "framing_augmentation": metadata["config"]["framing_augmentation"],
            "scores": scores,
            "per_class_csv": csv_name,
        }
        print(f"seed {seed} | run {directory.name} | macro_f1={scores['macro_f1']:.6f} "
              f"top1={scores['top1']:.6f} loss={scores['loss']:.6f}", flush=True)

    values = list(report["seeds"].values())
    report["aggregate"] = {
        "seeds": len(values),
        "macro_f1": {
            "mean": sum(row["scores"]["macro_f1"] for row in values) / len(values),
            "min": min(row["scores"]["macro_f1"] for row in values),
            "max": max(row["scores"]["macro_f1"] for row in values),
        },
        "top1": {
            "mean": sum(row["scores"]["top1"] for row in values) / len(values),
            "min": min(row["scores"]["top1"] for row in values),
            "max": max(row["scores"]["top1"] for row in values),
        },
    }
    write_json(output / "evaluation.json", report)
    print("aggregate macro_f1 mean=%.6f range=[%.6f, %.6f]" % (
        report["aggregate"]["macro_f1"]["mean"],
        report["aggregate"]["macro_f1"]["min"],
        report["aggregate"]["macro_f1"]["max"],
    ), flush=True)


if __name__ == "__main__":
    main()

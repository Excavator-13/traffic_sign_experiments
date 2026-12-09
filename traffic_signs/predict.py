"""One-click folder inference for the selected twelve-zodiac classifier."""

import argparse
import csv
import json
from pathlib import Path

import paddle
import paddle.nn.functional as functional
from PIL import Image

from .configs import Config, EXPERIMENTS
from .training import build_model, main_logits, preprocess, select_device

# Fixed category order from the twelve-zodiac split (audit.json).
ZODIAC = {
    0: ("dog", "狗"),
    1: ("dragon", "龙"),
    2: ("goat", "羊"),
    3: ("horse", "马"),
    4: ("monkey", "猴"),
    5: ("ox", "牛"),
    6: ("pig", "猪"),
    7: ("rabbit", "兔"),
    8: ("rat", "鼠"),
    9: ("rooster", "鸡"),
    10: ("snake", "蛇"),
    11: ("tiger", "虎"),
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_CONFIG = "resnet_no_aug"
DEFAULT_WEIGHTS = Path("weights/zodiac_resnet50_no_aug.pdparams")
DEFAULT_FOLDER = Path("images")
DEFAULT_OUTPUT = Path("outputs/inference/predictions.csv")


def load_model(weights=DEFAULT_WEIGHTS, config_name=DEFAULT_CONFIG, device=None):
    """Load a single checkpoint file or a completed run directory."""

    weights = Path(weights)
    if weights.is_dir():
        summary_path = weights / "summary.json"
        checkpoint = weights / "best.pdparams"
        if not summary_path.is_file() or not checkpoint.is_file():
            raise FileNotFoundError(
                f"{weights} 不是完整的跑次目录：需要 summary.json 和 best.pdparams。"
            )
        metadata = json.loads(summary_path.read_text(encoding="utf-8"))
        config = Config(**metadata["config"])
    else:
        checkpoint = weights
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"未找到权重 {checkpoint}。请按 Notebook 的说明把 best.pdparams "
                f"放到 {DEFAULT_WEIGHTS}，或修改传入的 weights 路径。"
            )
        config = EXPERIMENTS[config_name]

    selected = select_device(device)
    model = build_model(config, len(ZODIAC), load_pretrained=False)
    model.set_state_dict(paddle.load(str(checkpoint)))
    model.eval()
    return model, config, selected, checkpoint


def predict_folder(folder=DEFAULT_FOLDER, weights=DEFAULT_WEIGHTS, output=DEFAULT_OUTPUT,
                   config_name=DEFAULT_CONFIG, device=None, recursive=True):
    """Predict every image in a folder and write one CSV row per image."""

    folder = Path(folder)
    output = Path(output)
    if not folder.is_dir():
        raise FileNotFoundError(f"未找到图片目录 {folder}。请把图片放进该目录（默认 {DEFAULT_FOLDER}/）。")
    pattern = "**/*" if recursive else "*"
    images = sorted(
        path for path in folder.glob(pattern)
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise FileNotFoundError(f"{folder} 下没有支持的图片（{', '.join(sorted(IMAGE_SUFFIXES))}）。")

    model, config, selected, checkpoint = load_model(weights, config_name, device)
    print(f"权重 {checkpoint} | {selected} | 输入 {config.image_size}×{config.image_size}", flush=True)
    print(f"共 {len(images)} 张图片，开始推理", flush=True)

    rows = []
    for path in images:
        relative = str(path.relative_to(folder))
        try:
            with Image.open(path) as image:
                pixels = preprocess(image, config.image_size)
            with paddle.no_grad():
                logits = main_logits(model(paddle.to_tensor(pixels[None, ...])))
                probabilities = functional.softmax(logits, axis=1).numpy()[0]
        except Exception as error:
            print(f"[跳过] {relative}: {error}", flush=True)
            continue

        winner = int(probabilities.argmax())
        english, chinese = ZODIAC.get(winner, ("unknown", str(winner)))
        row = {
            "image": relative,
            "category_id": winner,
            "category": english,
            "class_name": chinese,
            "confidence": round(float(probabilities[winner]), 6),
        }
        rows.append(row)
        print(f"{relative} -> {chinese} ({english}) {row['confidence']:.4f}", flush=True)

    if not rows:
        raise RuntimeError(f"{folder} 中没有图片推理成功。")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"已写入 {output}（{len(rows)} 张）", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Predict all images in a folder")
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-recursive", action="store_true")
    args = parser.parse_args()
    predict_folder(
        args.folder, args.weights, args.output,
        config_name=args.config, device=args.device, recursive=not args.no_recursive,
    )


if __name__ == "__main__":
    main()

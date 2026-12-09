"""Generate the two figures used by the course report from saved run artifacts."""

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "figures"
SCALE = 2

HISTORIES = {
    42: ROOT / "outputs/zodiac_cap448/p03-t001-cells2-6/runs/resnet_no_aug/20261208T012446907306Z-9dzqs4sf/history.csv",
    43: ROOT / "outputs/zodiac_cap448/p03-t002/batch.ubsizg7o/runs/resnet_no_aug/20261208T125105323493Z-uitwh434/history.csv",
    44: ROOT / "outputs/zodiac_cap448/p03-t002/batch.ubsizg7o/runs/resnet_no_aug/20261208T131643881237Z-92p555z4/history.csv",
}
COLORS = {42: (37, 99, 235), 43: (234, 88, 12), 44: (5, 150, 105)}
FONT_PATH = "/System/Library/Fonts/STHeiti Medium.ttc"
INK = (31, 41, 55)
MUTED = (107, 114, 128)
GRID = (229, 231, 235)


def font(size):
    return ImageFont.truetype(FONT_PATH, size * SCALE)


def canvas(width, height):
    image = Image.new("RGB", (width * SCALE, height * SCALE), "white")
    return image, ImageDraw.Draw(image)


def save(image, name):
    image = image.resize((image.width // SCALE, image.height // SCALE), Image.LANCZOS)
    image.save(OUT / name)


def read_history(path):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    return [(int(r["epoch"]), float(r["macro_f1"])) for r in rows if r["macro_f1"]]


def figure_curves():
    width, height = 1000, 560
    W, H = width * SCALE, height * SCALE
    left, right, top, bottom = 96 * SCALE, 40 * SCALE, 78 * SCALE, 70 * SCALE
    image, draw = canvas(width, height)
    plot = (left, top, W - right, H - bottom)

    x_max = 20
    y_min, y_max = 0.89, 0.965

    def px(epoch):
        return left + (epoch - 1) / (x_max - 1) * (plot[2] - plot[0])

    def py(value):
        return plot[3] - (value - y_min) / (y_max - y_min) * (plot[3] - plot[1])

    for tick in [0.89, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96]:
        y = py(tick)
        draw.line([(left, y), (plot[2], y)], fill=GRID, width=2 * SCALE)
        draw.text((left - 12 * SCALE, y), f"{tick:.2f}", font=font(15), fill=MUTED, anchor="rm")

    for epoch in range(2, 21, 2):
        x = px(epoch)
        draw.text((x, plot[3] + 16 * SCALE), str(epoch), font=font(15), fill=MUTED, anchor="mt")

    draw.line([(left, plot[3]), (plot[2], plot[3])], fill=INK, width=2 * SCALE)
    draw.line([(left, plot[1]), (left, plot[3])], fill=INK, width=2 * SCALE)

    draw.text((left, 20 * SCALE), "三种子验证集 Macro-F1 曲线（最终配置）", font=font(23), fill=INK)
    draw.text((left, 52 * SCALE), "十二生肖 448，ResNet-50 全量微调，20 轮；圆点为各种子最佳轮",
              font=font(14), fill=MUTED)
    draw.text(((plot[0] + plot[2]) / 2, H - 24 * SCALE), "训练轮次", font=font(15), fill=INK, anchor="mm")

    for seed, path in sorted(HISTORIES.items()):
        points = [(px(epoch), py(value)) for epoch, value in read_history(path)]
        draw.line(points, fill=COLORS[seed], width=4 * SCALE, joint="curve")
        for x, y in points:
            draw.ellipse([x - 3 * SCALE, y - 3 * SCALE, x + 3 * SCALE, y + 3 * SCALE], fill=COLORS[seed])
        best_epoch, best_value = max(read_history(path), key=lambda item: item[1])
        x, y = px(best_epoch), py(best_value)
        draw.ellipse([x - 8 * SCALE, y - 8 * SCALE, x + 8 * SCALE, y + 8 * SCALE], outline=COLORS[seed], width=3 * SCALE)
        if x > plot[2] - 60 * SCALE:
            draw.text((x - 10 * SCALE, y - 16 * SCALE), f"{best_value:.4f}",
                      font=font(13), fill=COLORS[seed], anchor="rb")
        else:
            draw.text((x + 10 * SCALE, y - 14 * SCALE), f"{best_value:.4f}",
                      font=font(13), fill=COLORS[seed], anchor="lb")

    legend_x, legend_y = plot[2] - 150 * SCALE, plot[3] - 84 * SCALE
    for index, seed in enumerate(sorted(HISTORIES)):
        y = legend_y + index * 24 * SCALE
        draw.line([(legend_x, y), (legend_x + 26 * SCALE, y)], fill=COLORS[seed], width=4 * SCALE)
        draw.text((legend_x + 34 * SCALE, y), f"种子 {seed}", font=font(14), fill=INK, anchor="lm")

    save(image, "val_macro_f1.png")


def figure_per_class():
    base = ROOT / "outputs/zodiac_cap448/p04-t001"
    names = {0: "狗", 1: "龙", 2: "羊", 3: "马", 4: "猴", 5: "牛",
             6: "猪", 7: "兔", 8: "鼠", 9: "鸡", 10: "蛇", 11: "虎"}
    values = {}
    for seed in (42, 43, 44):
        with (base / f"seed{seed}_per_class.csv").open() as handle:
            for row in csv.DictReader(handle):
                values.setdefault(int(row["category"]), []).append(float(row["f1"]))

    stats = sorted(((names[c], sum(v) / len(v), min(v), max(v)) for c, v in values.items()),
                   key=lambda item: item[1])
    overall = sum(item[1] for item in stats) / len(stats)

    width, height = 900, 600
    W, H = width * SCALE, height * SCALE
    left, right, top, bottom = 92 * SCALE, 96 * SCALE, 78 * SCALE, 58 * SCALE
    image, draw = canvas(width, height)
    plot = (left, top, W - right, H - bottom)

    x_min, x_max = 0.85, 1.0

    def px(value):
        return left + (value - x_min) / (x_max - x_min) * (plot[2] - plot[0])

    for tick in [0.85, 0.875, 0.90, 0.925, 0.95, 0.975, 1.0]:
        x = px(tick)
        draw.line([(x, plot[1]), (x, plot[3])], fill=GRID, width=2 * SCALE)
        draw.text((x, plot[3] + 14 * SCALE), f"{tick:.3f}", font=font(13), fill=MUTED, anchor="mt")

    draw.text((left, 20 * SCALE), "测试集逐类 F1（三种子均值，短线为范围）", font=font(23), fill=INK)
    draw.text((left, 52 * SCALE), "虚线为 12 类平均 Macro-F1 = 0.9381；琥珀色为均值低于 0.92 的类别",
              font=font(13), fill=MUTED)

    slot = (plot[3] - plot[1]) / len(stats)
    bar_h = slot * 0.56
    for index, (name, mean, low, high) in enumerate(stats):
        center = plot[1] + slot * (index + 0.5)
        x0 = px(x_min)
        x1 = px(mean)
        color = (217, 119, 6) if mean < 0.92 else (37, 99, 235)
        draw.rectangle([x0, center - bar_h / 2, x1, center + bar_h / 2], fill=color)
        draw.line([(px(low), center), (px(high), center)], fill=INK, width=2 * SCALE)
        for edge in (px(low), px(high)):
            draw.line([(edge, center - 5 * SCALE), (edge, center + 5 * SCALE)], fill=INK, width=2 * SCALE)
        draw.text((left - 14 * SCALE, center), name, font=font(17), fill=INK, anchor="rm")
        draw.text((px(high) + 10 * SCALE, center), f"{mean:.3f}", font=font(13), fill=INK, anchor="lm")

    draw.line([(px(overall), plot[1]), (px(overall), plot[3])], fill=(220, 38, 38), width=2 * SCALE)
    draw.line([(px(x_min), plot[3]), (px(x_max), plot[3])], fill=INK, width=2 * SCALE)
    save(image, "per_class_f1.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    figure_curves()
    figure_per_class()
    print("wrote", OUT / "val_macro_f1.png", OUT / "per_class_f1.png")

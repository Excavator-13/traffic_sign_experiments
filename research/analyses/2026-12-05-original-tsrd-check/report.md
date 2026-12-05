# 原始 TSRD 发布包预检

日期：2026-12-05  
任务：P01-T003  
问题：原始发布版能否替代 AI Studio 转换包，保留交通标识题目和原标签。

## 来源与方法

[TSRD 官网](https://nlpr.ia.ac.cn/pal/trafficdata/recognition.html)列出 58 类、4,170 张训练图片和 1,994 张测试图片。HTTP Range 返回两个图片 ZIP 的最后 1 MiB，足够读取各自的完整 ZIP 中央目录。另获取完整的官方标注小包。对每个图片条目记录文件名及 `(未压缩字节数, CRC32)`，据此跨 ZIP 对比并预估不同内容数量。

## 结果

| 官方集合 | 图片文件 | 不同大小与 CRC32 组合 | 另一集合含相同组合的文件 |
| --- | ---: | ---: | ---: |
| 训练 | 4,170 | 1,672 | 364 |
| 测试 | 1,994 | 873 | 224 |

- 两边共有 80 个相同的大小与 CRC32 组合，测试文件涉及约 11.2%。抽取原始归档的文件数据，确认训练中的 `057_0001.png`、`057_1_0001.png` 和测试中的 `057_0001_j.png` 逐字节相同。SHA-256 均为 `938dda1d222727e72e48ead94dab892a854eec4531bcdcafbf814b1b9580784c`。其余匹配只按归档元数据核查。
- 训练包和测试包中按命名规则分别找到 2,085 对和 997 对图片，所有配对的大小和 CRC32 均相同。两包合并约有 2,465 种内容，其中 67 种大小与 CRC32 组合在 AI Studio ZIP 中未见。按该口径，类别 `9` 和 `53` 仍各只有一种内容，`19`、`25` 和 `33` 各只有两种。
- 官方两份标注的 6,164 行都能逐字段匹配 AI Studio 的 CSV。两包有 166 个同名文件，且每个同名文件在两包中的大小或 CRC32 均不同。AI Studio ZIP 的这些条目全部与官方测试侧的大小和 CRC32 一致，有 166 个训练侧版本无法由原文件名取回。

原始数据发布版已含重复，转换包又将原先分开的文件放入一个命名空间。官方测试划分也存在内容泄露。增加的原始样本有限，稀有类仍不足以支撑全部 58 类的独立评估。两版均尚未检查近重复和拍摄来源。

## 复核

在临时目录运行。四个下载请求中，两个图片 ZIP 应返回 HTTP 206 和 1,048,576 字节。两个标注包也可从官网直接下载。

```bash
base=https://nlpr.ia.ac.cn/pal/trafficdata
curl -fLsS --range -1048576 --max-filesize 2097152 "$base/tsrd-train.zip" -o train-tail.zip
curl -fLsS --range -1048576 --max-filesize 2097152 "$base/TSRD-Test.zip" -o test-tail.zip
curl -fLsS --range 153315-185712 --max-filesize 65536 "$base/tsrd-train.zip" -o train-057.bin
curl -fLsS --range 0-16199 --max-filesize 65536 "$base/TSRD-Test.zip" -o test-057.bin
python3 -B - <<'PY'
import hashlib
import struct
import zlib
from pathlib import Path
from zipfile import ZipFile

keys = {}
images = []
header = struct.Struct("<4s5H3I2H")
for split, archive_size, range_start, sample_names in (
    ("train", 153887532, 153315, ("057_0001.png", "057_1_0001.png")),
    ("test", 44605416, 0, ("057_0001_j.png",)),
):
    tail = Path(f"{split}-tail.zip")
    segment = Path(f"{split}-057.bin").read_bytes()
    with ZipFile(tail) as archive:
        keys[split] = {
            item.filename: (item.file_size, item.CRC)
            for item in archive.infolist() if not item.is_dir()
        }
        for name in sample_names:
            item = archive.getinfo(name)
            offset = item.header_offset + archive_size - tail.stat().st_size - range_start
            signature, _, _, method, _, _, _, _, _, name_size, extra_size = header.unpack_from(segment, offset)
            assert signature == bytes.fromhex("504b0304") and method == 8
            name_start = offset + header.size
            assert segment[name_start:name_start + name_size].decode() == name
            data_start = name_start + name_size + extra_size
            image = zlib.decompress(segment[data_start:data_start + item.compress_size], -15)
            assert (len(image), zlib.crc32(image)) == keys[split][name]
            images.append(image)

train, test = keys.values()
shared = set(train.values()) & set(test.values())
print("shared metadata keys:", len(shared))
for split, items in keys.items():
    print(split, len(items), len(set(items.values())), sum(key in shared for key in items.values()))
assert all(image == images[0] for image in images)
print("verified shared content:", hashlib.sha256(images[0]).hexdigest())
PY
```

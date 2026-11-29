import random

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import DataLoader, Dataset


MEAN = np.array([0.485, 0.456, 0.406], dtype="float32")
STD = np.array([0.229, 0.224, 0.225], dtype="float32")
PADDING = (124, 116, 104)


def frame_image(width, height, size, jitter):
    scale = size / max(width, height)
    if jitter:
        scale *= random.uniform(0.85, 1.0)
    width, height = (max(1, round(side * scale)) for side in (width, height))
    offsets = []
    for side in (width, height):
        slack = size - side
        center = slack // 2
        if jitter:
            shift = round(size * 0.05)
            center = random.randint(max(0, center - shift), min(slack, center + shift))
        offsets.append(center)
    return (width, height), tuple(offsets)


def preprocess(image, size, augment=False, framing=False):
    image = ImageOps.exif_transpose(image).convert("RGB")
    if augment:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
        image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))
    shape, offset = frame_image(*image.size, size, framing)
    if image.size != shape:
        image = image.resize(shape, Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), PADDING)
    canvas.paste(image, offset)
    array = np.asarray(canvas, dtype="float32") / 255.0
    return torch.from_numpy(np.ascontiguousarray(((array - MEAN) / STD).transpose(2, 0, 1)))


class WholeImageDataset(Dataset):
    def __init__(self, zipped, samples, size, augment=False, framing=False):
        self.zipped = zipped
        self.samples = samples
        self.size = size
        self.augment = augment
        self.framing = framing

    def __getitem__(self, index):
        member, label = self.samples[index]
        with self.zipped.open(member) as stream, Image.open(stream) as image:
            return preprocess(image, self.size, self.augment, self.framing), label

    def __len__(self):
        return len(self.samples)


def loader(zipped, samples, config, train=False):
    dataset = WholeImageDataset(
        zipped, samples, config.image_size,
        augment=train and config.augmentation, framing=train and config.framing_augmentation,
    )
    return DataLoader(dataset, batch_size=config.batch_size, shuffle=train, num_workers=0)

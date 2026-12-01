"""
Project datasets and loaders, read from the split manifest.

Images are 512 x 384 RGB photos. Training uses light augmentation; val and
test use a fixed resize and centre crop, so evaluation is deterministic.
Normalisation uses the ImageNet statistics, because the model starts from
ImageNet weights.
"""

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config import resolve

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(cfg, train):
    size, resize = cfg["data"]["image_size"], cfg["data"]["resize"]
    normalise = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            *normalise,
        ])
    return transforms.Compose([transforms.Resize(resize), transforms.CenterCrop(size), *normalise])


class ManifestDataset(Dataset):
    def __init__(self, rows, classes, transform):
        self.rows = rows
        self.class_to_index = {c: i for i, c in enumerate(classes)}
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(resolve(row["path"])) as img:
            image = self.transform(img.convert("RGB"))
        return image, self.class_to_index[row["label"]]

    def targets(self):
        return [self.class_to_index[r["label"]] for r in self.rows]


def make_loaders(cfg, manifest_rows):
    classes = cfg["data"]["classes"]
    batch = cfg["train"]["batch_size"]
    workers = cfg["data"]["num_workers"]
    parts = {name: [r for r in manifest_rows if r["split"] == name] for name in ["train", "val", "test"]}

    generator = torch.Generator().manual_seed(cfg["experiment"]["seed"])
    train = DataLoader(ManifestDataset(parts["train"], classes, build_transforms(cfg, True)),
                       batch_size=batch, shuffle=True, generator=generator, num_workers=workers,
                       persistent_workers=workers > 0)
    val = DataLoader(ManifestDataset(parts["val"], classes, build_transforms(cfg, False)), batch_size=64)
    test = DataLoader(ManifestDataset(parts["test"], classes, build_transforms(cfg, False)), batch_size=64)
    return train, val, test

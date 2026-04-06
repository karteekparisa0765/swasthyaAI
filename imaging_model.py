from pathlib import Path
from typing import Callable

import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import models, transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True


def build_backbone(backbone: str, num_classes: int, pretrained: bool):
    name = backbone.lower()

    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = torch.nn.Linear(in_features, num_classes)
        return model

    if name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = torch.nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Unsupported backbone: {backbone}")


def build_transforms(image_size: int = 224) -> tuple[Callable, Callable]:
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    return train_tf, eval_tf


class ImageClassificationDataset(Dataset):
    def __init__(
        self,
        samples: list[tuple[str, str]],
        class_to_idx: dict[str, int],
        transform,
    ):
        self.samples = samples
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        max_tries = min(10, len(self.samples))
        for offset in range(max_tries):
            idx = (index + offset) % len(self.samples)
            path_str, label = self.samples[idx]
            path = Path(path_str)
            try:
                image = Image.open(path).convert("RGB")
                image = self.transform(image)
                target = self.class_to_idx[label]
                return image, target
            except Exception:
                continue

        raise RuntimeError("Unable to load a valid image sample after multiple attempts.")
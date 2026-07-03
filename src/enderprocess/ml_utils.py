import random

import pandas as pd

import torch
from torch.utils.data import Dataset

import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.consts import PT_DI_NATURALIST
from src.image import load_image


def get_device() -> str:
    """Return best available device

    Returns:
        str: device
    """
    return (
        "mps"
        if torch.backends.mps.is_built() is True
        else "cuda" if torch.backends.cuda.is_built() else "cpu"
    )


def get_augmentation(
    kinds: list,
    size: int,
    mean: tuple = (0.485, 0.456, 0.406),
    std: tuple = (0.229, 0.224, 0.225),
) -> A.Compose:
    """Get augmentations

    Args:
        kinds (list): List of selected kinds of augmentations
        scale (int): Resizer scale factor, to be multiplied by 32
        mean (tuple, optional): Mean used for normalizer. Defaults to (0.485, 0.456, 0.406).
        std (tuple, optional): Standard deviation for normalization. Defaults to (0.229, 0.224, 0.225).

    Returns:
        A.Compose: Albumentations
    """
    aug_list = []
    for kind in kinds:
        match kind:
            case "resize":
                aug_list.extend([A.Resize(height=size, width=size)])
            case "train":
                aug_list.extend(
                    [
                        A.OneOf(
                            [A.HorizontalFlip(p=0.2), A.VerticalFlip(p=0.2)],
                            p=0.8,
                        ),
                        A.OneOf(
                            [
                                A.RandomBrightnessContrast(
                                    brightness_limit=0.2, contrast_limit=0.2, p=0.4
                                )
                            ],
                            p=0.6,
                        ),
                    ]
                )
            case "normalize":
                aug_list.extend([A.Normalize(mean=mean, std=std)])
            case "to_tensor":
                aug_list.extend([ToTensorV2()])
            case _:
                raise NotImplementedError(f"Unknown kind {kind}")
    return A.Compose(aug_list)


class MaeDataset(Dataset):
    def __init__(
        self, images: list, data: pd.DataFrame, transform=None, inat_ratio: float = 0
    ):
        self.transform = transform
        self.images = images
        self.data = data[data.file_name.isin([f.stem for f in images])]
        if inat_ratio > 0:
            nat_images = random.sample(
                population=list(PT_DI_NATURALIST.rglob("*.jpg")),
                k=int(len(self.images) * inat_ratio),
            )
            self.images.extend(nat_images)
            

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.open_images(idx)
        if self.transform is not None:
            image = self.transform(image=image)["image"]
        return image

    def open_images(self, idx):
        return load_image(image_path=self.images[idx])

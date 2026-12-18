import logging
from pathlib import Path
from collections import defaultdict

from tqdm import tqdm
from rich.console import Console
from rich.table import Table

import numpy as np
import pandas as pd

from sklearn.metrics import roc_curve

import albumentations as A

import torch
from torch import nn
from torch.utils.data import Dataset

from torchmetrics.segmentation import MeanIoU, DiceScore

import segmentation_models_pytorch as smp

from src.common.enums import AugKind, MorphOp
from src.enderprocess.utils_ml import get_augmentations, get_device
from src.common.image_base import to_uint8, match_size
from src.common.image_proc import (
    load_image as base_load_image,
    filter_contours,
    Morphologer,
    SmoothContour,
)
from src.common.image_draw import draw_mask, to_mask, concat_tile_resize

DEFAULT_MORPH_OPS = [
    Morphologer(op=MorphOp.OPEN, kernel_size=25, proc_count=1),
    Morphologer(op=MorphOp.ERODE, kernel_size=7, proc_count=1),
]
DEFAULT_SMOOTH_OP = SmoothContour(sigma=1.5, approx=None)


def load_image(image: Path | np.ndarray, is_mask: str | bool = False) -> np.ndarray:
    """Return an image or mask from an image or path.

    Args:
        image (Path | np.ndarray): An image path or an in-memory array.
        is_mask (str | bool, optional): Mask type to apply. Defaults to False.

    Returns:
        np.ndarray: The resulting mask array.
    """
    return to_mask(
        base_load_image(image_path=image) if isinstance(image, Path) else image,
        mask_type=is_mask,
    )


# MARK: Evaluator
LOSSES: dict = {
    "Dice": DiceScore(num_classes=2, include_background=True),
    "IoU": MeanIoU(include_background=True),
}


class SegmentationEvaluator:
    """Evaluate predicted segment masks against ground truth."""

    def __init__(self, model, transform=None) -> None:
        """Create the evaluator.

        Args:
            model: A segmenter exposing ``predict``.
            transform: Optional image transform. Defaults to None.
        """
        self.model = model
        self.transform = transform

    def evaluate_image(self, image: np.ndarray, mask: np.ndarray) -> dict:
        """Evaluate predicted masks

        Args:
            image (np.ndarray): Source image
            mask (np.ndarray): Ground truth

        Returns:
            dict: Evaluated losses
        """
        pred_mask = self.model.predict(load_image(image), binary_mode=True)
        gt_mask = load_image(mask, is_mask="binary") if isinstance(mask, Path) else mask
        pred_mask = torch.from_numpy(pred_mask.astype(int)).unsqueeze(0)
        gt_mask = torch.from_numpy(gt_mask.astype(int)).unsqueeze(0)
        return {k: v(pred_mask, gt_mask).item() for k, v in LOSSES.items()}

    def evaluate(
        self,
        image_paths: list,
        mask_paths: list,
        desc_root: str = "Evaluating",
        silent: bool = False,
    ) -> dict:
        """Evaluate list of image_paths's predicted masks

        Args:
            image_paths (list): List of images
            mask_paths (list): List of ground truth masks
            desc_root (str, optional): Progress bar description. Defaults to "Evaluating".
            silent (bool, optional): If true disables the progress bar. Defaults to False.

        Returns:
            dict: Dictionary containing evaluation data
        """
        data = defaultdict(list)
        with tqdm(
            total=min(len(image_paths), len(mask_paths)), desc=desc_root, disable=silent
        ) as pb:
            for image_path, mask_path in zip(image_paths, mask_paths):
                try:
                    loss_vals = self.evaluate_image(image=image_path, mask=mask_path)
                except Exception as e:
                    logging.error(str(e))
                    data["errors"].append(f"{image_path}: {str(e)}")
                    pb.set_description(f"{desc_root}, ERROR {Path(image_path).name}")
                else:
                    data["image_name"].append(image_path.name)
                    for k, v in loss_vals.items():
                        data[k].append(v)
                    desc = f"{desc_root}: "
                    for k in LOSSES.keys():
                        desc += f"[{k}={sum(data[k]) / len(data[k]):.3f}]"
                    pb.set_description(desc=desc)
                pb.update(1)

        for loss in LOSSES.keys():
            data[f"mean_{loss}"] = sum(data[loss]) / len(data[loss])
            data[f"min_{loss}"] = min(data[loss])
            data[f"max_{loss}"] = max(data[loss])
            logging.info(f"{loss}: {sum(data[loss]) / len(data[loss])}")
        return data


# MARK: Dataset
class DiscSegmentationDataset(Dataset):
    """Disc segmentation dataset of masked images.

    Pairs each masked crop with its source image, applying optional augmentations.
    """

    def __init__(
        self,
        images: list,
        masks: list | None = None,
        aug_kinds: list[AugKind] = [
            AugKind.RESIZE,
            AugKind.NORMALIZE,
            AugKind.TO_TENSOR,
        ],
        image_scale: int = 32,
    ):
        """Create a plant segmentation dataset

        Args:
            images (list): Images
            masks (list | None, optional): Ground truth. Defaults to None.
        """
        self.transform = get_augmentations(kinds=aug_kinds, size=image_scale * 32)
        self.images = images
        self.masks = masks

    def __len__(self) -> int:
        """Return the number of samples.

        Returns:
            int: The sample count.
        """
        return len(self.images)

    def __getitem__(self, idx) -> tuple:
        """Return the sample at an index.

        Args:
            idx (int): The sample index.

        Returns:
            tuple: The image, or image and mask when masks are present.
        """
        if self.masks is None:
            image = self.open_images(idx)
            if self.transform is not None:
                transformed = self.transform(image=image)
                image = transformed["image"]
            return image
        else:
            image, mask = self.open_images(idx)
            if self.transform is not None:
                mask = mask.astype(np.float32)
                transformed = self.transform(image=image, mask=mask)
                image = transformed["image"]
                mask = transformed["mask"]
                mask = mask.unsqueeze(0) if hasattr(mask, "unsqueeze") else mask
            return image, mask

    def open_images(self, idx: int) -> tuple:
        """Open image and ground truth

        Args:
            idx (int): Index

        Returns:
            tuple: Image and ground truth
        """
        image = load_image(self.images[idx])
        if self.masks is None:
            return image
        mask = load_image(self.masks[idx], is_mask="binary")
        return image, mask

    def raw_image(self, idx: int) -> np.ndarray:
        """Return the raw image at an index.

        Args:
            idx (int): The sample index.

        Returns:
            np.ndarray: The raw image array.
        """
        return load_image(self.images[idx])

    def to_dataframe(self) -> pd.DataFrame:
        """Build a dataframe of image and mask paths.

        Returns:
            pd.DataFrame: The dataframe with file, image, and mask columns.
        """
        return pd.DataFrame(
            data={
                "file_name": [f.name for f in self.images],
                "image": self.images,
                "mask": self.masks,
            }
        )

    def draw(
        self,
        index,
        foreground_type: str | tuple = "source",
        background_type: str | tuple = "source",
        contours_thickness=10,
    ):
        """Draw a sample overlaid with its mask.

        Args:
            index: The sample index.
            foreground_type (str | tuple, optional): Foreground colour.
                Defaults to "source".
            background_type (str | tuple, optional): Background colour.
                Defaults to "source".
            contours_thickness (int, optional): Contour thickness.
                Defaults to 10.

        Returns:
            np.ndarray: The overlay image.
        """
        image, mask = self[index]
        mask[mask != 0] = 255
        return draw_mask(
            image=image.astype(np.uint8),
            mask=mask.astype(np.uint8),
            foreground_type=foreground_type,
            background_type=background_type,
            contours_thickness=contours_thickness,
        )


# MARK: Model
class DiscSegmenterNet(nn.Module):
    """Trainable disc segmenter built on a segmentation-models architecture."""

    def __init__(
        self, architecture: str, encoder_name: str, transform: A.Compose | None = None
    ):
        """Create model

        Args:
            architecture (str): Base architecture, see https://github.com/qubvel/segmentation_models for list of architectures
            encoder_name (str): Encoder, see https://github.com/qubvel/segmentation_models for available encoders
        """
        super(DiscSegmenterNet, self).__init__()
        self.model = smp.create_model(
            arch=architecture, encoder_name=encoder_name, in_channels=3, classes=1
        )
        self.architecture = architecture
        self.encoder_name = encoder_name
        self.threshold = None
        self.transform = transform

    def forward(self, x):
        """Run the underlying segmentation model.

        Args:
            x: Input tensor batch.

        Returns:
            The model output logits tensor.
        """
        return self.model(x)

    def to_logger(self) -> dict:
        """Return the model's logger-relevant attributes.

        Returns:
            dict: The architecture, encoder name, and threshold.
        """
        return {
            k: getattr(self, k) for k in ["architecture", "encoder_name", "threshold"]
        }

    def hr_desc(self):
        """Print human readable model description"""
        table = Table(title=f"Segmenter params & values")
        table.add_column("Param", justify="right", style="bold", no_wrap=True)
        table.add_column("Value")

        for k, v in self.to_logger().items():
            table.add_row(k, str(v))

        Console().print(table)

    def set_threshold(self, dataset: DiscSegmentationDataset, silent: bool = False):
        """Calculate best thresholds

        Args:
            dataset (DiscSegmentationDataset): Dataset containing images and ground truth masks
            silent (bool, optional): Disable progress feedback. Defaults to False.
        """
        probs = []
        ys = []
        device = get_device()
        for sample_image, sample_mask in tqdm(
            dataset, desc="Setting threshold", disable=silent
        ):
            ys.append(sample_mask.squeeze(0).cpu().numpy().ravel())
            probs.append(
                torch.sigmoid(self(sample_image.unsqueeze(0).to(device)).squeeze(1))
                .squeeze(0)
                .squeeze(0)
                .detach()
                .cpu()
                .numpy()
                .ravel()
            )

        fpr, tpr, thresholds = roc_curve(np.concatenate(ys), np.concatenate(probs))

        self.threshold = (
            (
                pd.DataFrame()
                .assign(
                    fpr=fpr,
                    tpr=tpr,
                    threshold=thresholds,
                    geom_mean=np.sqrt(tpr * (1 - fpr)),
                )
                .sort_values("geom_mean", ascending=False)
            )
            .iloc[0]
            .threshold
        )

    def logits(self, image, device=None):
        """Compute raw logits for an image.

        Args:
            image: An image or path to an image.
            device (optional): Target device. Defaults to the auto-detected device.

        Returns:
            np.ndarray: The raw logit array.
        """
        return (
            self(
                self.transform(image=load_image(image))["image"]
                .unsqueeze(0)
                .to(device if device is not None else get_device())
            )
            .squeeze(0)
            .squeeze(0)
            .detach()
            .cpu()
            .numpy()
        )

    def probabilities(self, image, device=None):
        """Compute sigmoid probabilities for an image.

        Args:
            image: An image or path to an image.
            device (optional): Target device. Defaults to the auto-detected device.

        Returns:
            np.ndarray: The probability array.
        """
        return torch.sigmoid(
            torch.from_numpy(self.logits(image=image, device=device))
        ).numpy()

    def predict(self, image, binary_mode=True, device=None):
        """Predict a mask for an image.

        Args:
            image: An image or path to an image.
            binary_mode (bool, optional): Return 0/1 integers when True.
                Defaults to True.
            device (optional): Target device. Defaults to the auto-detected device.

        Returns:
            np.ndarray: The predicted mask.
        """
        result = np.where(
            self.probabilities(image=image, device=device) <= self.threshold,
            0,
            1 if binary_mode else 255,
        )
        result = match_size(result.astype(np.uint8), image)
        return result.astype(int) if binary_mode else result

    def predict_mask(
        self,
        image: Path | np.array,
        binary_mode=True,
        morph_ops: list[Morphologer] = DEFAULT_MORPH_OPS,
        smooth_op: SmoothContour | None = DEFAULT_SMOOTH_OP,
        device=None,
    ) -> np.ndarray:
        """Return the predicted, cleaned disc mask for an image.

        The raw prediction is reduced to a single disc contour, optionally
        morphologically cleaned, and -- when ``smooth_op`` is given -- smoothed as
        a final, area-preserving boundary refinement that removes jagged /
        pixelated contours without shifting the disc boundary.

        Args:
            image (Path | np.ndarray): Image or path to an image.
            binary_mode (bool, optional): Return 0/1 integers when True.
                Defaults to True.
            morph_ops (list[Morphologer], optional): List of morphology operators applied after
                contour filtering. Defaults to DEFAULT_MORPH_OPS.
            smooth_op (SmoothContour | None, optional): Contour smoother applied
                as the final step. Defaults to DEFAULT_SMOOTH_OP.
            device (optional): Target device. Defaults to the auto-detected
                device.

        Returns:
            np.ndarray: The cleaned disc mask.
        """
        mask = filter_contours(
            to_uint8(
                self.predict(load_image(image), binary_mode=binary_mode, device=device)
            )
        )
        for morph_op in morph_ops:
            mask = morph_op(mask)
        # Smooth the single disc boundary as a final, area-preserving refinement.
        if smooth_op is not None:
            mask = smooth_op(mask)
        return mask

    def draw_image(self, image: Path | np.ndarray, kind: str) -> np.ndarray | None:
        """Draws requested image

        Args:
            image (Path | np.ndarray): Image or path to image
            kind (str): Image kind

        Returns:
            np.ndarray | None: Drawn image
        """
        src_image = load_image(image)
        match kind:
            case "Source":
                return src_image
            case "Logits":
                return self.logits(image)
            case "Probs":
                return self.probabilities(image)
            case "Mask":
                return self.predict(image)
            case _:
                return None

    def demo_probabilities(self, images: list[np.ndarray]) -> np.ndarray:
        """Build prediction demo

        Args:
            images (np.ndarray): List of demo images

        Returns:
            OpnCV image
        """
        return concat_tile_resize(
            [
                [
                    image,
                    to_uint8(self.logits(image)),
                    to_uint8(self.probabilities(image)),
                ]
                for image in images
            ]
        )

    def demo_prediction(self, images: list[np.ndarray]) -> np.ndarray:
        """Build prediction demo

        Args:
            images (np.ndarray): List of demo images

        Returns:
            OpnCV image
        """
        return concat_tile_resize(
            [
                [
                    image,
                    to_uint8(self.logits(image)),
                    to_uint8(self.probabilities(image)),
                    to_uint8(self.predict(image)),
                ]
                for image in images
            ]
        )

    def demo_masks(
        self,
        images: list[Path | np.array],
        foreground_type: str | tuple = "source",
        background_type: str | tuple = "bw",
        contours_thickness=10,
        row_count: int = 4,
        morph_ops: list[Morphologer] = DEFAULT_MORPH_OPS,
        smooth_op: SmoothContour | None = DEFAULT_SMOOTH_OP,
    ) -> np.ndarray:
        return concat_tile_resize(
            im_list_2d=[
                draw_mask(
                    image=load_image(image),
                    mask=self.predict_mask(
                        image=image, morph_ops=morph_ops, smooth_op=smooth_op
                    ),
                    foreground_type=foreground_type,
                    background_type=background_type,
                    contours_thickness=contours_thickness,
                )
                for image in images
            ],
            row_count=row_count,
        )

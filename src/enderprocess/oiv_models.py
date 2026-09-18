from pathlib import Path

from tqdm import tqdm

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import timm

from coral_pytorch.dataset import corn_label_from_logits

from src.consts import PT_DI_SEGMENTED
from src.enums import PredictionMode, ModelBackbone, encoder_to_size
from src.image import load_row, load_image
from src.ml_utils import get_augmentation

torch.set_float32_matmul_precision("high")


def scale_var(data: pd.Series, col: str, expand: bool, as_int: bool) -> pd.Series:
    match col:
        case "oiv" | "densite_sporulation" | "taille_necrose" | "surface_necrosee":
            result = data * 2 + 1 if expand else (data - 1) // 2
        case "sporulation" | "necrose" | "dpi":
            result = data
        case _:
            raise NotImplementedError(f"Unknown column '{col}")
    return result.astype(int) if as_int is True else result


class OivDataset(Dataset):
    def __init__(
        self,
        data: pd.DataFrame | list[str | Path],
        transform_keys: list = ["resize", "normalize", "to_tensor"],
        image_size=224,
        predicted_vars: list = ["oiv"],
        prediction_mode: PredictionMode = PredictionMode.REGRESSION,
        image_type: str = PT_DI_SEGMENTED,
    ):
        # In order to exclude the black portions of the image from the augmentations
        # we need to separate resize and to tensor from the rest of the augmentations.
        self.transform_keys = [k for k in transform_keys]
        if "resize" in transform_keys:
            transform_keys.pop(transform_keys.index("resize"))
            self.resize = get_augmentation(kinds=["resize"], size=image_size)
        else:
            self.resize = None
        if "to_tensor" in transform_keys:
            transform_keys.pop(transform_keys.index("to_tensor"))
            self.to_tensor = get_augmentation(kinds=["to_tensor"], size=image_size)
        else:
            self.to_tensor = None
        self.transform = get_augmentation(kinds=transform_keys, size=image_size)

        self.data = data.copy()
        self.image_type = image_type
        self.predicted_vars = predicted_vars
        self.prediction_mode = prediction_mode
        if isinstance(data, pd.DataFrame) and self.predicted_vars:
            self.data = self.data.assign(
                **{
                    col: scale_var(
                        data=self.data[col], col=col, expand=False, as_int=True
                    )
                    for col in self.predicted_vars
                }
            )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image = self.open_image(idx)
        if self.resize is not None:
            image = self.resize(image=image)["image"]
        if self.transform is not None:
            if self.image_type == PT_DI_SEGMENTED:
                # Create mask from segmented image
                mask = np.zeros_like(image)
                mask[np.all(image == (0, 0, 0), axis=-1)] = (1, 1, 1)
                mask = 1 - mask
                mask = mask[:, :, 0]

                original = image.copy()

                # Transform
                augmented = self.transform(image=image, mask=mask)
                aug_img = augmented["image"]
                aug_mask = augmented["mask"]

                # Make sizes compatible (unsqueeze)
                mask_3d = np.expand_dims(aug_mask, axis=-1)

                # Blend
                image = (aug_img * mask_3d) + (original * (1 - mask_3d))
            else:
                image = self.transform(image=image)["image"]
        if self.to_tensor is not None:
            image = self.to_tensor(image=image)["image"]
        return (
            {
                "image": image,
                "label": (
                    torch.tensor(
                        self.data[self.predicted_vars].iloc[idx].values,
                        dtype=torch.float32,
                    )
                    if self.prediction_mode == PredictionMode.REGRESSION
                    else torch.tensor(
                        self.data.iloc[idx][self.predicted_vars[0]], dtype=torch.long
                    )
                ),
            }
            if isinstance(self.data, pd.DataFrame)
            else image
        )

    def open_image(self, idx):
        return (
            load_row(row=self.data.iloc[idx], root=self.image_type)
            if isinstance(self.data, pd.DataFrame)
            else load_image(image_path=self.data[idx])
        )

    def get_data(self, idx, as_dict: bool = True):
        result = self.data.iloc[idx]
        return result.to_dict() if as_dict is True else result


class OivModel(nn.Module):
    def __init__(
        self,
        backbone: ModelBackbone = ModelBackbone.SWIN_T_224,
        predicted_vars: list = ["oiv"],
        prediction_mode: PredictionMode = PredictionMode.REGRESSION,
        num_classes: int = 5,
    ):
        super().__init__()
        self.backbone = backbone
        self.predicted_vars = predicted_vars
        self.prediction_mode = prediction_mode
        self.num_classes = num_classes

        # Encoder
        self.encoder = timm.create_model(
            model_name=self.backbone, pretrained=True, num_classes=0
        )
        # Multi level perceptron
        in_features = (
            self.encoder.head_hidden_size
            if self.backbone
            in [ModelBackbone.MOBILNET_V4_CONV_LARGE, ModelBackbone.MOBILNET_V4_HYB_MED]
            else self.encoder.num_features
        )
        layers = []
        for out_features in [
            2**n
            for n in reversed(range((self.encoder.num_features.bit_length())))
            if 2**n > 16
        ]:
            layers.extend(
                [
                    nn.Linear(in_features, out_features),
                    nn.BatchNorm1d(out_features),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                ]
            )
            in_features = out_features
        self.mlp = nn.Sequential(*layers)
        match self.prediction_mode:
            case PredictionMode.REGRESSION:
                self.head = nn.Linear(in_features, len(self.predicted_vars))
            case PredictionMode.CLASSIFICATION:
                self.head = nn.Sequential(
                    nn.Linear(in_features, num_classes),
                    nn.Sigmoid(),
                )
            case PredictionMode.ORDINAL_REGRESSION:
                self.head = nn.Sequential(
                    nn.Linear(in_features, num_classes - 1),
                    # nn.Sigmoid(),
                )
            case _:
                raise NotImplementedError(
                    f"Unknown prediction mode: {self.prediction_mode}"
                )

    def forward(self, x, *args, **kwargs):
        x = self.encoder(x)
        x = self.mlp(x)
        x = self.head(x)
        return x

    def embed(self, x, *args, **kwargs):
        x = self.encoder(x)
        x = self.mlp(x)
        return x

    def embed_data(self, data: pd.DataFrame, device: str):
        self.eval()
        self.to(device)

        dataset = OivDataset(
            data=data,
            transform_keys=["resize", "normalize", "to_tensor"],
            image_size=self.image_size,
        )
        ret = pd.DataFrame()

        for i in tqdm(range(len(dataset))):
            emmbedding = (
                self.embed(dataset[i]["image"].unsqueeze(0).to(device))
                .squeeze(0)
                .to("cpu")
                .detach()
                .numpy()
            )
            ret = pd.concat(
                [
                    ret,
                    pd.DataFrame(
                        data=dataset.get_data(idx=i, as_dict=True)
                        | {f"Dim {i}": [enc] for i, enc in enumerate(emmbedding)}
                    ),
                ]
            )

        return ret

    def predict_data(self, data: pd.DataFrame, device: str, batch_size: int = 32):
        predictions = []
        self.eval()
        for batch in DataLoader(
            dataset=OivDataset(
                data=data,
                transform_keys=["resize", "normalize", "to_tensor"],
                image_size=self.image_size,
            ),
            batch_size=batch_size,
        ):
            predictions.extend(
                self.predict(batch["image"].to(device)).to("cpu").detach().numpy()
            )
        match self.prediction_mode:
            case PredictionMode.REGRESSION:
                predictions = np.asarray(predictions)
                return data.assign(
                    **{
                        f"{var}_pred": scale_var(
                            data=predictions[:, i], col=var, expand=True, as_int=False
                        )
                        for i, var in enumerate(self.predicted_vars)
                    }
                )
            case PredictionMode.CLASSIFICATION | PredictionMode.ORDINAL_REGRESSION:
                return data.assign(
                    **{
                        f"{self.predicted_vars}_pred": scale_var(
                            data=predictions, col=self.predicted_vars, expand=True
                        )
                    }
                )
            case _:
                raise NotImplementedError(
                    f"Unknown prediction mode: {self.prediction_mode}"
                )

    def predict(self, x, *args, **kwargs):
        x = self(x)
        match self.prediction_mode:
            case PredictionMode.REGRESSION:
                return x
            case PredictionMode.CLASSIFICATION:
                return torch.argmax(x, dim=1)
            case PredictionMode.ORDINAL_REGRESSION:
                return corn_label_from_logits(x)
            case _:
                raise NotImplementedError(
                    f"Unknown prediction mode: {self.prediction_mode}"
                )

    @property
    def image_size(self):
        return encoder_to_size(self.backbone)

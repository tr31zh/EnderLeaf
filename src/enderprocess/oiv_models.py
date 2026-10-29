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
from src.enums import (
    PredictionMode,
    ModelBackbone,
    AugKind,
    PredictedVariable,
    get_dst_mode,
    VarMode,
)
from src.image import load_row, load_image
from src.ml_utils import MaskedAugmentations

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


def normalize_var(data: pd.Series) -> pd.Series:
    data = data - data.min()
    return data / data.max()


class OivDataset(Dataset):
    def __init__(
        self,
        data: pd.DataFrame | list[str | Path],
        aug_kinds: list[AugKind] = [
            AugKind.RESIZE,
            AugKind.NORMALIZE,
            AugKind.TO_TENSOR,
        ],
        image_size=224,
        predicted_vars: list = [PredictedVariable.OIV],
        prediction_mode: PredictionMode = PredictionMode.REGRESSION,
        image_type: str = PT_DI_SEGMENTED,
    ):
        self.transform = MaskedAugmentations(
            kinds=aug_kinds, size=image_size, use_mask=image_type == PT_DI_SEGMENTED
        )

        self.data = data.copy()
        self.image_type = image_type
        self.predicted_vars = predicted_vars
        self.prediction_mode = prediction_mode
        for var in predicted_vars:
            self.data[var.value] = var.transform(
                self.data[var.value],
                src=VarMode.SOURCE,
                dst=get_dst_mode(
                    prediction_mode=self.prediction_mode,
                    predicted_vars=self.predicted_vars,
                ),
            )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image = self.transform(self.open_image(idx))
        return (
            {
                "image": image,
                "label": (
                    torch.tensor(
                        self.data[[p.value for p in self.predicted_vars]]
                        .iloc[idx]
                        .values,
                        dtype=torch.float32,
                    )
                    if self.prediction_mode
                    in [PredictionMode.REGRESSION, PredictionMode.FULL_RANGE_REGRESSION]
                    else torch.tensor(
                        self.data.iloc[idx][self.predicted_vars[0].value],
                        dtype=torch.long,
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

    def get_predicted_data(self, idx):
        return self.data[[p.value for p in self.predicted_vars]].iloc[idx]


class OivModel(nn.Module):
    def __init__(
        self,
        backbone: ModelBackbone = ModelBackbone.SWIN_T_224,
        predicted_vars: list = [PredictedVariable.OIV],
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
            case PredictionMode.REGRESSION | PredictionMode.FULL_RANGE_REGRESSION:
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
            aug_kinds=[AugKind.RESIZE, AugKind.NORMALIZE, AugKind.TO_TENSOR],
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

    def predict_data(
        self,
        data: pd.DataFrame,
        device: str,
        batch_size: int = 32,
        predicted_vars: list = [PredictedVariable.OIV],
    ):
        predictions = []
        self.eval()
        for batch in tqdm(
            DataLoader(
                dataset=OivDataset(
                    data=data,
                    aug_kinds=[AugKind.RESIZE, AugKind.NORMALIZE, AugKind.TO_TENSOR],
                    predicted_vars=predicted_vars,
                    image_size=self.image_size,
                    prediction_mode=self.prediction_mode,
                ),
                batch_size=batch_size,
            )
        ):
            predictions.append(self.predict(batch["image"].to(device)))
        predictions = np.concat(predictions, axis=1)
        return data.assign(
            **{var.pred: predictions[i, :] for i, var in enumerate(self.predicted_vars)}
        )

    def predict(self, x, *args, **kwargs):
        result = self(x)
        match self.prediction_mode:
            case PredictionMode.REGRESSION | PredictionMode.FULL_RANGE_REGRESSION:
                pass
            case PredictionMode.CLASSIFICATION:
                result = torch.argmax(result, dim=1).unsqueeze(1)
            case PredictionMode.ORDINAL_REGRESSION:
                result = corn_label_from_logits(result).unsqueeze(1)
            case _:
                raise NotImplementedError(
                    f"Unknown prediction mode: {self.prediction_mode}"
                )
        print("Predict", flush=True)
        return np.asarray(
            [
                var.transform(
                    result[:, i].to("cpu").detach().numpy(),
                    src=self.var_mode,
                    dst=(
                        VarMode.SOURCE
                        if self.prediction_mode
                        in [
                            PredictionMode.CLASSIFICATION,
                            PredictionMode.ORDINAL_REGRESSION,
                        ]
                        else VarMode.CONTINUOUS_AS_SOURCE
                    ),
                )
                for i, var in enumerate(self.predicted_vars)
            ]
        )

    @property
    def image_size(self):
        return self.backbone.image_size

    @property
    def var_mode(self) -> VarMode:
        return get_dst_mode(
            prediction_mode=self.prediction_mode, predicted_vars=self.predicted_vars
        )

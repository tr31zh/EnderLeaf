from pathlib import Path

from tqdm import tqdm

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import timm

from coral_pytorch.dataset import corn_label_from_logits

from src.common.consts import PT_DS_SEGMENTED
from src.common.enums import (
    PredictionMode,
    ModelBackbone,
    AugKind,
    PredictedVariable,
    get_dst_mode,
    VarMode,
)
from src.common.image_proc import load_row, load_image
from src.enderprocess.utils_ml import MaskedAugmentations

torch.set_float32_matmul_precision("high")


class OivDataset(Dataset):
    """PyTorch dataset yielding segmented images paired with target variables."""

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
        root_path: str | None = PT_DS_SEGMENTED,
    ):
        """Create the dataset.

        Args:
            data (pd.DataFrame | list[str | Path]): Row metadata or a list of
                image paths.
            aug_kinds (list[AugKind], optional): Augmentation kinds. Defaults to
                resize + normalize + to-tensor.
            image_size (int, optional): Image side length. Defaults to 224.
            predicted_vars (list, optional): Target variables. Defaults to
                ``[PredictedVariable.OIV]``.
            prediction_mode (PredictionMode, optional): Output mode. Defaults to
                REGRESSION.
            root_path (str | None, optional): Image root; when it equals
                PT_DS_SEGMENTED, mask augmentation is enabled. Defaults to
                PT_DS_SEGMENTED.
        """
        self.transform = MaskedAugmentations(
            kinds=aug_kinds, size=image_size, use_mask=root_path == PT_DS_SEGMENTED
        )

        self.data = data.copy()
        self.root_path = root_path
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
        """Return the number of samples.

        Returns:
            int: Number of rows/paths in the dataset.
        """
        return len(self.data)

    def __getitem__(self, idx):
        """Return the transformed image paired with its target label.

        Args:
            idx (int): Row/path index.

        Returns:
            dict | torch.Tensor: ``{"image", "label"}`` when the data is a
            dataframe, or just the image when it is a path list.
        """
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
        """Load the image referenced at ``idx``.

        Args:
            idx (int): Row/path index.

        Returns:
            np.ndarray: The loaded image.
        """
        return (
            load_image(image_path=self.data.iloc[idx].image_path)
            if "image_path" in self.data
            else (
                load_row(row=self.data.iloc[idx], root=self.root_path)
                if isinstance(self.data, pd.DataFrame)
                else load_image(image_path=self.data[idx])
            )
        )

    def get_data(self, idx, as_dict: bool = True):
        """Return the raw metadata for a sample.

        Args:
            idx (int): Row index.
            as_dict (bool, optional): Return a dict when True, else the series.
                Defaults to True.

        Returns:
            dict | pd.Series: The metadata row.
        """
        result = self.data.iloc[idx]
        return result.to_dict() if as_dict is True else result

    def get_predicted_data(self, idx):
        """Return the predicted-variable values for a sample.

        Args:
            idx (int): Row index.

        Returns:
            pd.Series: The target-variable values for the row.
        """
        return self.data[[p.value for p in self.predicted_vars]].iloc[idx]


class OivModel(nn.Module):
    """Encoder-MLP-head model that regresses or classifies OIV variables."""

    def __init__(
        self,
        backbone: ModelBackbone = ModelBackbone.SWIN_T_224,
        predicted_vars: list = [PredictedVariable.OIV],
        prediction_mode: PredictionMode = PredictionMode.REGRESSION,
        num_classes: int = 5,
    ):
        """Build the encoder, MLP, and prediction head.

        Args:
            backbone (ModelBackbone, optional): Feature backbone. Defaults to
                SWIN_T_224.
            predicted_vars (list, optional): Target variables. Defaults to
                ``[PredictedVariable.OIV]``.
            prediction_mode (PredictionMode, optional): Output mode. Defaults to
                REGRESSION.
            num_classes (int, optional): Class count for classification/ordinal
                modes. Defaults to 5.

        Raises:
            NotImplementedError: If ``prediction_mode`` is unsupported.
        """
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
        """Run the full encoder-MLP-head forward pass.

        Args:
            x (torch.Tensor): Input image batch.
            *args: Forwarded (unused).
            **kwargs: Forwarded (unused).

        Returns:
            torch.Tensor: The raw head output.
        """
        x = self.encoder(x)
        x = self.mlp(x)
        x = self.head(x)
        return x

    def embed(self, x, *args, **kwargs):
        """Return the encoder-MLP embedding (pre-head) for a batch.

        Args:
            x (torch.Tensor): Input image batch.
            *args: Forwarded (unused).
            **kwargs: Forwarded (unused).

        Returns:
            torch.Tensor: The embedding features.
        """
        x = self.encoder(x)
        x = self.mlp(x)
        return x

    async def embed_data(
        self,
        data: pd.DataFrame,
        device: str,
        root_path=PT_DS_SEGMENTED,
        predicted_vars: list = [PredictedVariable.OIV],
        progress_func=None,
    ):
        """Compute embeddings for every image in a dataframe.

        Args:
            data (pd.DataFrame): Row metadata, one image per row.
            device (str): Device to run inference on.
            root_path (str, optional): Image root. Defaults to
                PT_DS_SEGMENTED.
            predicted_vars (list, optional): Target variables. Defaults to
                ``[PredictedVariable.OIV]``.
            progress_func (Callable | None, optional): Called as
                ``func(i, n)`` per sample. Defaults to None.

        Returns:
            pd.DataFrame: The metadata with one embedding column per feature.
        """
        self.eval()
        self.to(device)

        dataset = OivDataset(
            data=data,
            aug_kinds=[AugKind.RESIZE, AugKind.NORMALIZE, AugKind.TO_TENSOR],
            image_size=self.image_size,
            root_path=root_path,
            predicted_vars=predicted_vars,
        )
        ret = pd.DataFrame()

        for i in range(len(dataset)):
            if progress_func is not None and await progress_func(i + 1, len(dataset)):
                return None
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
                        | {f"ESD{i+1}": [enc] for i, enc in enumerate(emmbedding)}
                    ),
                ]
            )

        return ret

    async def predict_data(
        self,
        data: pd.DataFrame,
        device: str,
        batch_size: int = 32,
        predicted_vars: list = [PredictedVariable.OIV],
        root_path=PT_DS_SEGMENTED,
        progress_func=None,
    ):
        """Predict target variables for every image in a dataframe.

        Args:
            data (pd.DataFrame): Row metadata, one image per row.
            device (str): Device to run inference on.
            batch_size (int, optional): Batch size. Defaults to 32.
            predicted_vars (list, optional): Target variables. Defaults to
                ``[PredictedVariable.OIV]``.
            root_path (str, optional): Image root. Defaults to
                PT_DS_SEGMENTED.
            progress_func (Callable | None, optional): Called as
                ``func(i, n)`` per batch. Defaults to None.

        Returns:
            pd.DataFrame: ``data`` with predicted-value columns added.
        """
        predictions = []
        self.eval()
        data_loader = DataLoader(
            dataset=OivDataset(
                data=data,
                aug_kinds=[AugKind.RESIZE, AugKind.NORMALIZE, AugKind.TO_TENSOR],
                predicted_vars=predicted_vars,
                image_size=self.image_size,
                prediction_mode=self.prediction_mode,
                root_path=root_path,
            ),
            batch_size=batch_size,
        )
        for i, batch in enumerate(data_loader):
            if progress_func is not None and await progress_func(
                i + 1, len(data_loader)
            ):
                return None
            predictions.append(self.predict(batch["image"].to(device)))
        predictions = np.concat(predictions, axis=1)
        return data.assign(
            **{var.pred: predictions[i, :] for i, var in enumerate(self.predicted_vars)}
        )

    def sync_embed_data(
        self,
        data: pd.DataFrame,
        device: str,
        root_path=PT_DS_SEGMENTED,
        predicted_vars: list = [PredictedVariable.OIV],
    ):
        """Compute embeddings for every image in a dataframe.

        Args:
            data (pd.DataFrame): Row metadata, one image per row.
            device (str): Device to run inference on.
            root_path (str, optional): Image root. Defaults to
                PT_DS_SEGMENTED.
            predicted_vars (list, optional): Target variables. Defaults to
                ``[PredictedVariable.OIV]``.
            progress_func (Callable | None, optional): Called as
                ``func(i, n)`` per sample. Defaults to None.

        Returns:
            pd.DataFrame: The metadata with one embedding column per feature.
        """
        self.eval()
        self.to(device)

        dataset = OivDataset(
            data=data,
            aug_kinds=[AugKind.RESIZE, AugKind.NORMALIZE, AugKind.TO_TENSOR],
            image_size=self.image_size,
            root_path=root_path,
            predicted_vars=predicted_vars,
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
                        | {f"ESD{i+1}": [enc] for i, enc in enumerate(emmbedding)}
                    ),
                ]
            )

        return ret

    def sync_predict_data(
        self,
        data: pd.DataFrame,
        device: str,
        batch_size: int = 32,
        predicted_vars: list = [PredictedVariable.OIV],
        root_path=PT_DS_SEGMENTED,
    ):
        """Predict target variables for every image in a dataframe.

        Args:
            data (pd.DataFrame): Row metadata, one image per row.
            device (str): Device to run inference on.
            batch_size (int, optional): Batch size. Defaults to 32.
            predicted_vars (list, optional): Target variables. Defaults to
                ``[PredictedVariable.OIV]``.
            root_path (str, optional): Image root. Defaults to
                PT_DS_SEGMENTED.
            progress_func (Callable | None, optional): Called as
                ``func(i, n)`` per batch. Defaults to None.

        Returns:
            pd.DataFrame: ``data`` with predicted-value columns added.
        """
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
                    root_path=root_path,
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
        """Run a batch through the head and map outputs back to source units.

        Args:
            x (torch.Tensor): Input image batch.
            *args: Forwarded (unused).
            **kwargs: Forwarded (unused).

        Returns:
            np.ndarray: One array per predicted variable, in source units.

        Raises:
            NotImplementedError: If ``prediction_mode`` is unsupported.
        """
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
        """Return the backbone's input image size.

        Returns:
            The image side length of the configured backbone.
        """
        return self.backbone.image_size

    @property
    def var_mode(self) -> VarMode:
        """Return the destination variable mode for this prediction mode.

        Returns:
            VarMode: The mode used when transforming predictions back to source.
        """
        return get_dst_mode(
            prediction_mode=self.prediction_mode, predicted_vars=self.predicted_vars
        )

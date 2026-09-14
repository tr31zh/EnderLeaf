import torch
import torch.nn as nn

import timm

from coral_pytorch.dataset import corn_label_from_logits

from src.enums import PredictionMode, ModelBackbone

torch.set_float32_matmul_precision("high")


class OivModel(nn.Module):
    def __init__(
        self,
        backbone: ModelBackbone = ModelBackbone.SWIN_T_224,
        predicted_vars: list = ["oiv"],
        prediction_mode: PredictionMode = PredictionMode.REGRESSION,
        num_classes: int = 5,
        image_size=224,
        salt_name: str = "oiv",
    ):
        super().__init__()
        self.backbone = backbone
        self.predicted_vars = predicted_vars
        self.prediction_mode = prediction_mode
        self.model_name = f"{salt_name}_{predicted_vars}_{self.backbone}"
        self.short_model_name = f"{salt_name}_{predicted_vars}"
        self.num_classes = num_classes

        # Encoder
        self.encoder = timm.create_model(
            model_name=self.backbone, pretrained=True, num_classes=0
        )
        # Multi level perceptron
        in_features = self.encoder.num_features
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

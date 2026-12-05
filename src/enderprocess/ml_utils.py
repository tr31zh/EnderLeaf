from pathlib import Path
import json
import math
from typing import Literal

import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

from plotly.subplots import make_subplots
import plotly.graph_objects as go
import plotly.express as px
import plotnine as gg

import torch
import torch.nn as nn
from torch.utils.data import Dataset

import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.common.consts import PT_DS_SEGMENTED, IMAGENET_MEAN, IMAGENET_STD
from src.common.enums import AugKind, PredictedVariable, VarMode
from src.common.image_proc import load_row


class RMSE(nn.Module):
    """Mean of the per-element root of the squared error (i.e. RMSE)."""

    def __init__(self, *args, reduction: str = "mean", **kwargs):
        """Create the RMSE module.

        Args:
            *args: Forwarded to the underlying ``nn.MSELoss``.
            reduction (str, optional): Reduction mode of the squared loss.
                Defaults to "mean".
            **kwargs: Forwarded to the underlying ``nn.MSELoss``.
        """
        super().__init__()
        self._mse = nn.MSELoss(reduction=reduction)

    def forward(self, input, target):
        """Return the RMSE between ``input`` and ``target``.

        Args:
            input (torch.Tensor): The prediction.
            target (torch.Tensor): The ground truth.

        Returns:
            torch.Tensor: The root mean squared error.
        """
        return torch.sqrt(self._mse(input, target))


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


def get_augmentations(
    kinds: list[AugKind],
    size: int,
    mean: tuple = IMAGENET_MEAN,
    std: tuple = IMAGENET_STD,
    ignore: list[AugKind] = [],
):
    """Compose an albumentations transform pipeline from requested kinds.

    Args:
        kinds (list[AugKind]): Augmentation kinds to include.
        size (int): Resize target side length.
        mean (tuple, optional): Normalization mean. Defaults to IMAGENET_MEAN.
        std (tuple, optional): Normalization std. Defaults to IMAGENET_STD.
        ignore (list[AugKind], optional): Kinds to skip. Defaults to an empty
            list.

    Returns:
        albumentations.Compose: The composed pipeline.

    Raises:
        NotImplementedError: If a kind is not recognized.
    """
    aug_list = []
    for kind in kinds:
        if kind in ignore:
            continue
        match kind:
            case AugKind.RESIZE:
                aug_list.append(A.Resize(height=size, width=size))
            case AugKind.GEOMETRIC:
                aug_list.extend(
                    [
                        A.OneOf(
                            [A.HorizontalFlip(p=0.2), A.VerticalFlip(p=0.2)], p=0.8
                        ),
                        A.Rotate(p=0.7),
                    ]
                )
            case AugKind.FLIP:
                aug_list.extend(
                    [A.OneOf([A.HorizontalFlip(p=0.2), A.VerticalFlip(p=0.2)], p=0.8)]
                )
            case AugKind.ROTATE:
                aug_list.extend([A.Rotate(p=0.7)])
            case AugKind.ROTATE90:
                aug_list.extend([A.RandomRotate90(p=0.8)])
            case AugKind.COLOR:
                aug_list.extend(
                    [
                        A.RandomBrightnessContrast(
                            brightness_limit=0.2, contrast_limit=0.1, p=0.4
                        ),
                    ]
                )
            case AugKind.NORMALIZE:
                aug_list.extend([A.Normalize(mean=mean, std=std)])
            case AugKind.UN_NORMALIZE:
                aug_list.extend(
                    [
                        A.Normalize(
                            mean=[-m / s for m, s in zip(mean, std)],
                            std=[1.0 / s for s in std],
                            always_apply=True,
                            max_pixel_value=1.0,
                        )
                    ]
                )
            case AugKind.TO_TENSOR:
                aug_list.append(ToTensorV2())
            case _:
                raise NotImplementedError(f"Unknown kind {kind}")
    return A.Compose(aug_list)


class MaskedAugmentations:
    """Augmentation pipeline that respects a leaf-disc mask.

    The mask is reconstructed from black background pixels so augmentations do
    not bleed into the background.
    """

    def __init__(
        self,
        kinds: list[AugKind],
        size: int,
        mean: tuple = IMAGENET_MEAN,
        std: tuple = IMAGENET_STD,
        use_mask: bool = True,
    ):
        """Build the pipeline from the requested augmentation kinds.

        Args:
            kinds (list[AugKind]): Augmentation kinds to include.
            size (int): Resize target side length.
            mean (tuple, optional): Normalization mean. Defaults to IMAGENET_MEAN.
            std (tuple, optional): Normalization std. Defaults to IMAGENET_STD.
            use_mask (bool, optional): Reconstruct and apply the mask during
                transforms. Defaults to True.
        """
        self._kinds = kinds
        self._use_mask = use_mask
        self._resize_aug = (
            A.Resize(height=size, width=size) if AugKind.RESIZE in self._kinds else None
        )
        self._transform_aug = get_augmentations(
            kinds=kinds,
            size=size,
            mean=mean,
            std=std,
            ignore=[AugKind.RESIZE, AugKind.TO_TENSOR],
        )
        self._to_tensor_aug = ToTensorV2() if AugKind.TO_TENSOR in self._kinds else None

    def __call__(self, image):
        """Apply resize, then mask-aware transform, then to-tensor.

        Args:
            image (np.ndarray): The input image.

        Returns:
            np.ndarray or torch.Tensor: The processed image.
        """
        return self.to_tensor(self.transform(self.resize(image)))

    def __repr__(self) -> str:
        """Return a newline-separated representation of the sub-pipelines."""
        return (
            repr(self._resize_aug)
            + "\n"
            + repr(self._transform_aug)
            + "\n"
            + repr(self._to_tensor_aug)
        )

    def to_dict(self) -> dict:
        """Return a JSON-serializable description of the pipeline.

        Returns:
            dict: Pipeline configuration, suitable for saving to disk.
        """
        return {
            "kinds": [k.value for k in self.kinds],
            "use_mask": self._use_mask,
            "resize_aug": (
                None if self._resize_aug is None else self._resize_aug.to_dict()
            ),
            "transform_aug": self._transform_aug.to_dict(),
            "to_tensor_aug": (
                None if self._to_tensor_aug is None else self._to_tensor_aug.to_dict()
            ),
        }

    def save(self, dst: Path):
        """Serialize the pipeline config to a JSON file next to ``dst``.

        Args:
            dst (Path): Output path; its suffix is replaced with ``.json``.
        """
        with open(dst.with_suffix(".json"), "w") as f:
            json.dump(self.to_dict(), f)

    def resize(self, image):
        """Resize the image if a resize augmentation is configured.

        Args:
            image (np.ndarray): The input image.

        Returns:
            np.ndarray: The resized image, or the input unchanged when no resize
            is configured.
        """
        return (
            image
            if self._resize_aug is None
            else self._resize_aug(image=image)["image"]
        )

    def transform(self, image):
        """Apply the transform, optionally masking out the background.

        Args:
            image (np.ndarray): The input image.

        Returns:
            np.ndarray: The transformed image, with the background zeroed when
            ``use_mask`` is set.
        """
        if self._use_mask is True:
            mask = 1 - np.where(image == (0, 0, 0), (1, 1, 1), (0, 0, 0))
            augmented = self._transform_aug(image=image, mask=mask)
            aug_img = augmented["image"]
            aug_mask = augmented["mask"]
            return np.where(aug_mask == (1, 1, 1), aug_img, np.zeros_like(aug_img))
        else:
            return self._transform_aug(image=image)["image"]

    def to_tensor(self, image):
        """Convert the image to a tensor if a to-tensor augmentation is set.

        Args:
            image (np.ndarray): The input image.

        Returns:
            np.ndarray or torch.Tensor: The tensor, or the image unchanged.
        """
        return (
            image
            if self._to_tensor_aug is None
            else self._to_tensor_aug(image=image)["image"]
        )

    @property
    def kinds(self) -> list:
        """Return the list of augmentation kinds in this pipeline.

        Returns:
            list: The configured ``AugKind`` values.
        """
        return self._kinds


class MaeDataset(Dataset):
    """PyTorch dataset of segmented images loaded from a metadata dataframe."""

    def __init__(
        self, data: pd.DataFrame, root_path: str = PT_DS_SEGMENTED, transform=None
    ):
        """Create the dataset.

        Args:
            data (pd.DataFrame): Row metadata, one image per row.
            root_path (str, optional): Root folder the image paths are resolved
                against. Defaults to PT_DS_SEGMENTED.
            transform: Optional callable applied to each opened image. Defaults to
                None.
        """
        self.transform = transform
        self.data = data
        self.root_path = root_path

    def __len__(self):
        """Return the number of samples.

        Returns:
            int: Number of rows in the metadata.
        """
        return len(self.data)

    def __getitem__(self, idx):
        """Open and transform the image at ``idx``.

        Args:
            idx (int): Row index into the metadata.

        Returns:
            np.ndarray or torch.Tensor: The (optionally transformed) image.
        """
        image = self.open_image(idx)
        if self.transform is not None:
            image = self.transform(image=image)["image"]
        return image

    def open_image(self, idx):
        """Load the image referenced by the metadata row at ``idx``.

        Args:
            idx (int): Row index into the metadata.

        Returns:
            np.ndarray: The loaded image.
        """
        return load_row(row=self.data.iloc[idx], root=self.root_path)


# DEFAULT_COL_FILTERS = ["morph_", "cl_", "glcm_"]
DEFAULT_COL_FILTERS = ["cl_", "glcm_"]


def filter_columns(
    data, col_filters: list = DEFAULT_COL_FILTERS, keep_columns: list = []
):
    """Select columns by prefix and an explicit keep-list.

    Args:
        data (pd.DataFrame): The source frame.
        col_filters (list, optional): Substrings; any column containing one is
            included. Defaults to DEFAULT_COL_FILTERS.
        keep_columns (list, optional): Column names always kept. Defaults to an
            empty list.

    Returns:
        pd.DataFrame: ``data`` restricted to the selected columns.
    """
    columns = keep_columns[:]
    for prefix in col_filters:
        columns.extend([c for c in data.columns if prefix in c])
    return data[columns]


def confidence_ellipse(x, y, n_std=1.96, size=100):
    """Return an SVG path for the covariance confidence ellipse of two series.

    References:
        https://matplotlib.org/3.1.1/gallery/statistics/confidence_ellipse.html
        https://community.plotly.com/t/arc-shape-with-path/7205/5

    Args:
        x (np.ndarray): First input series.
        y (np.ndarray): Second input series (same size as ``x``).
        n_std (float, optional): Number of standard deviations for the ellipse
            radii. Defaults to 1.96.
        size (int, optional): Number of points defining the ellipse. Defaults to
            100.

    Returns:
        str: An SVG path string for the ellipse.

    Raises:
        ValueError: If ``x`` and ``y`` differ in size.
    """
    if x.size != y.size:
        raise ValueError("x and y must be the same size")

    cov = np.cov(x, y)
    pearson = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    # Using a special case to obtain the eigenvalues of this
    # two-dimensionl dataset.
    ell_radius_x = np.sqrt(1 + pearson)
    ell_radius_y = np.sqrt(1 - pearson)
    theta = np.linspace(0, 2 * np.pi, size)
    ellipse_coords = np.column_stack(
        [ell_radius_x * np.cos(theta), ell_radius_y * np.sin(theta)]
    )

    # Calculating the stdandard deviation of x from
    # the squareroot of the variance and multiplying
    # with the given number of standard deviations.
    x_scale = np.sqrt(cov[0, 0]) * n_std
    x_mean = np.mean(x)

    # calculating the stdandard deviation of y ...
    y_scale = np.sqrt(cov[1, 1]) * n_std
    y_mean = np.mean(y)

    translation_matrix = np.tile([x_mean, y_mean], (ellipse_coords.shape[0], 1))
    rotation_matrix = np.array(
        [
            [np.cos(np.pi / 4), np.sin(np.pi / 4)],
            [-np.sin(np.pi / 4), np.cos(np.pi / 4)],
        ]
    )
    scale_matrix = np.array([[x_scale, 0], [0, y_scale]])
    ellipse_coords = (
        ellipse_coords.dot(rotation_matrix).dot(scale_matrix) + translation_matrix
    )

    path = f"M {ellipse_coords[0, 0]}, {ellipse_coords[0, 1]}"
    for k in range(1, len(ellipse_coords)):
        path += f"L{ellipse_coords[k, 0]}, {ellipse_coords[k, 1]}"
    path += " Z"
    return path


def calc_pca(
    data,
    col_filters: list = DEFAULT_COL_FILTERS,
    keep_columns: list = [],
    col_names=None,
    n_components=2,
    **kwargs,
):
    """Fit a PCA model on selected, scaled columns.

    Args:
        data (pd.DataFrame): The source frame.
        col_filters (list, optional): Column-prefix filters. Defaults to
            DEFAULT_COL_FILTERS.
        keep_columns (list, optional): Extra columns to keep. Defaults to an
            empty list.
        col_names (list, optional): Explicit columns; when None, derived from the
            filters. Defaults to None.
        n_components (int, optional): Number of components. Defaults to 2.
        **kwargs: Unused; accepted for API symmetry with the other calcs.

    Returns:
        tuple: ``(data, col_names, pca, transformed_X, np.nan)``.
    """
    if col_names is None:
        X = filter_columns(data, col_filters, keep_columns=keep_columns)
        col_names = X.columns
    else:
        X = data[col_names]

    scaler = StandardScaler()
    scaler.fit(X)
    X = scaler.transform(X)

    pca = PCA(n_components=min(n_components, X.shape[1] - 1, X.shape[0]))
    return data, col_names, pca, pca.fit(X).transform(X), np.nan


def calc_lda(
    data,
    target: str,
    col_filters: list = DEFAULT_COL_FILTERS,
    keep_columns: list = [],
    col_names=None,
    n_components=None,
):
    """Fit a Linear Discriminant Analysis model on selected, scaled columns.

    Args:
        data (pd.DataFrame): The source frame.
        target (str): Column used as the class label.
        col_filters (list, optional): Column-prefix filters. Defaults to
            DEFAULT_COL_FILTERS.
        keep_columns (list, optional): Extra columns to keep. Defaults to an
            empty list.
        col_names (list, optional): Explicit columns; when None, derived from the
            filters. Defaults to None.
        n_components (int, optional): Component count for LDA. Defaults to None.

    Returns:
        tuple: ``(data, col_names, lda, transformed_X, score)``.
    """
    if col_names is None:
        X = filter_columns(data, col_filters, keep_columns=keep_columns)
        col_names = X.columns
    else:
        X = data[col_names]

    scaler = StandardScaler()
    scaler.fit(X)
    X = scaler.transform(X)
    y = data[target]

    lda = LinearDiscriminantAnalysis().fit(X, y)

    return data, col_names, lda, lda.transform(X), lda.score(X, y)


def calc_qda(
    data,
    target: str,
    col_filters: list = DEFAULT_COL_FILTERS,
    keep_columns: list = [],
    col_names=None,
):
    """Fit a Quadratic Discriminant Analysis model on selected, scaled columns.

    Args:
        data (pd.DataFrame): The source frame.
        target (str): Column used as the class label.
        col_filters (list, optional): Column-prefix filters. Defaults to
            DEFAULT_COL_FILTERS.
        keep_columns (list, optional): Extra columns to keep. Defaults to an
            empty list.
        col_names (list, optional): Explicit columns; when None, derived from the
            filters. Defaults to None.

    Returns:
        tuple: ``(data, col_names, qda, transformed_X_y, score)``.
    """
    if col_names is None:
        X = filter_columns(data, col_filters, keep_columns=keep_columns)
        col_names = X.columns
    else:
        X = data[col_names]

    scaler = StandardScaler()
    scaler.fit(X)
    X = scaler.transform(X)
    y = data[target]

    qda = QuadraticDiscriminantAnalysis(reg_param=0.5).fit(X, y)
    return data, col_names, qda, qda.transform(X, y), qda.score(X, y)


def calc_plsr(
    data,
    target: str,
    col_filters: list = DEFAULT_COL_FILTERS,
    keep_columns: list = [],
    col_names=None,
    n_components=2,
    **kwargs,
):
    """Fit a Partial Least Squares Regression model on selected columns.

    When ``split_data`` is set, the frame is split and only the validation
    half is returned; otherwise the full frame is used.

    Args:
        data (pd.DataFrame): The source frame.
        target (str): Column used as the regression target.
        col_filters (list, optional): Column-prefix filters. Defaults to
            DEFAULT_COL_FILTERS.
        keep_columns (list, optional): Extra columns to keep. Defaults to an
            empty list.
        col_names (list, optional): Explicit columns; when None, derived from the
            filters. Defaults to None.
        n_components (int, optional): Number of PLS components. Defaults to 2.
        **kwargs: Recognizes ``split_data`` (bool) to train on a split.

    Returns:
        tuple: ``(frame, col_names, pls, transformed_X, score)``.
    """
    if kwargs.get("split_data", False) is True:
        train, val = train_test_split(data, test_size=0.2)
        if col_names is None:
            X_train = filter_columns(train, col_filters, keep_columns=keep_columns)
            col_names = X_train.columns
        else:
            X_train = train[col_names]
        y_train = train[target]
        y_val = val[target]
        X_val = val[col_names]
        pls = PLSRegression(n_components=n_components).fit(X_train, y_train)
        return val, col_names, pls, pls.transform(X_val), pls.score(X_val, y_val)
    else:
        if col_names is None:
            X = filter_columns(data, col_filters, keep_columns=keep_columns)
            col_names = X.columns
        else:
            X = data[col_names]
        y = data[target]
        pls = PLSRegression(n_components=n_components).fit(X, y)
        return data, col_names, pls, pls.transform(X), pls.score(X, y)


def get_model_plot_data(
    df: pd.DataFrame,
    model: str,
    df_cols: list,
    target: str | None = None,
    col_filters: list = DEFAULT_COL_FILTERS,
    keep_columns: list = [],
    col_names=None,
    n_components=2,
    **kwargs,
) -> pd.DataFrame:
    """Build the plotting dataframe for a dimensionality-reduction model.

    Args:
        df (pd.DataFrame): The source frame.
        model (str): One of "pca", "lda", "plsr".
        df_cols (list): Columns to carry through to the result frame.
        target (str | None, optional): Target column for supervised models.
            Defaults to None.
        col_filters (list, optional): Column-prefix filters. Defaults to
            DEFAULT_COL_FILTERS.
        keep_columns (list, optional): Extra columns to keep. Defaults to an
            empty list.
        col_names (list, optional): Explicit columns; when None, derived from the
            filters. Defaults to None.
        n_components (int, optional): Number of components. Defaults to 2.
        **kwargs: Forwarded to the selected ``calc_*`` function.

    Returns:
        dict: Plot data including ``df``, ``score``, ``model``, and
        ``columns``.

    Raises:
        NotImplementedError: If ``model`` is not recognized.
    """
    match model.lower():
        case "pca":
            func = calc_pca
        case "lda":
            func = calc_lda
        case "plsr":
            func = calc_plsr
        case _:
            raise NotImplementedError(f"Unknown model {model}")
    data, columns, model, pc, score = func(
        data=df,
        target=target,
        col_names=col_names,
        col_filters=col_filters,
        keep_columns=keep_columns,
        n_components=n_components,
        **kwargs,
    )
    result = {
        "df": pd.DataFrame(
            data={c: data[c] for c in df_cols}
            | {
                f"PC{x+1}": pc[:, x] / abs(pc[:, x]).max()
                for x in range(min(n_components, pc.shape[1]))
            }
        ),
        "score": score,
        "model": model,
        "columns": columns,
    }
    try:
        result |= {
            "scalings": pd.DataFrame(
                data={"variable": columns}
                | {
                    f"SC{n+1}": model.scalings_[:, n]
                    * model.explained_variance_ratio_[n]
                    for n in range(n_components)
                }
            ).assign(
                variable=lambda x: pd.Categorical(x.variable, categories=x.variable)
            )
        }
    except:
        pass
    return result


def plot_confidence_ellipses(
    fig,
    data: pd.DataFrame,
    col_name: str,
    col_index: int | None = None,
    row_index: int | None = None,
    ax_1_name: str = "PC1",
    ax_2_name: str = "PC2",
):
    """Add per-class confidence ellipses to a figure.

    Args:
        fig (go.Figure): The figure to draw on.
        data (pd.DataFrame): The plotting frame containing ``col_name`` and the
            principal-component columns.
        col_name (str): Column grouping the confidence ellipses.
        col_index (int | None, optional): Plotly subplot column. Defaults to
            None.
        row_index (int | None, optional): Plotly subplot row. Defaults to None.
        ax_1_name (str, optional): Name of the first axis. Defaults to "PC1".
        ax_2_name (str, optional): Name of the second axis. Defaults to "PC2".

    Returns:
        go.Figure: The figure with the added shapes.
    """
    for value, color in zip(data[col_name].unique(), px.colors.qualitative.Plotly):
        x = data[data[col_name] == value][ax_1_name]
        y = data[data[col_name] == value][ax_2_name]
        fig.add_shape(
            type="path",
            path=confidence_ellipse(x=x, y=y),
            opacity=0.2,
            fillcolor=color,
            line_color="black",
            col=col_index,
            row=row_index,
        )
    return fig


def plot_scatter(
    fig,
    data,
    draw_confidence_ellipse,
    col=None,
    row=None,
    show_legend: bool = False,
    pca=None,
    col_names=None,
    main_col: str = "treatment",
):
    """Draw per-condition scatter points (and loadings/ellipses) on a figure.

    Args:
        fig (go.Figure): The figure to draw on.
        data (pd.DataFrame): The plotting frame.
        draw_confidence_ellipse (bool): Whether to add confidence ellipses.
        col (int | None, optional): Subplot column. Defaults to None.
        row (int | None, optional): Subplot row. Defaults to None.
        show_legend (bool, optional): Show the legend. Defaults to False.
        pca (object, optional): Fitted PCA used to draw loadings. Defaults to
            None.
        col_names (list, optional): Feature names for the loadings. Defaults to
            None.
        main_col (str, optional): Grouping column. Defaults to "treatment".

    Returns:
        go.Figure: The figure with the added traces.
    """
    main_cols = list(data[main_col].unique())
    marker_size = 10 if col is None else 6

    if pca is not None and col_names is not None:
        loadings = pca.components_.T
        loadings_pcx = loadings[:, 0] / abs(loadings[:, 0]).max()
        loadings_pcy = loadings[:, 1] / abs(loadings[:, 1]).max()
        for i, feature in enumerate(col_names):
            fig.add_shape(
                type="line",
                x0=0,
                y0=0,
                x1=loadings_pcx[i],
                y1=loadings_pcy[i],
                line=dict(width=4),
                opacity=0.5,
                col=col,
                row=row,
            )
            fig.add_annotation(
                x=loadings_pcx[i],
                y=loadings_pcy[i],
                ax=0,
                ay=0,
                xanchor="center",
                yanchor="bottom",
                text=feature,
                col=col,
                row=row,
            )

    if draw_confidence_ellipse is True:
        fig = plot_confidence_ellipses(
            fig=fig, data=data, col_name=main_col, col_index=col, row_index=row
        )

    for mc_val, color in zip(main_cols, px.colors.qualitative.Plotly):
        x = data[data[main_col] == mc_val]["PC1"]
        y = data[data[main_col] == mc_val]["PC2"]
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                name=mc_val,
                marker_color=color,
                line_color=color,
                mode="markers",
                marker_line_width=2,
                marker_size=marker_size,
                opacity=0.8,
                showlegend=show_legend,
            ),
            col=col,
            row=row,
        )
    for mc_val, color in zip(main_cols, px.colors.qualitative.Plotly):
        x = data[data[main_col] == mc_val]["PC1"]
        y = data[data[main_col] == mc_val]["PC2"]
        fig.add_trace(
            go.Scatter(
                x=[x.mean()],
                y=[y.mean()],
                marker_color=color,
                mode="markers",
                marker_line_width=2,
                marker_size=marker_size * 2,
                marker_symbol="x",
                showlegend=False,
                name=mc_val,
            ),
            col=col,
            row=row,
        )
    return fig


def plot_conditions_model(
    data,
    pca,
    pca_pc,
    col_names,
    main_col: str = "treatment",
    title: str = "PCA",
    ncols=4,
    facet_col=None,
    width=800,
    height=None,
    plot_loadings: bool = False,
    draw_confidence_ellipse: bool = False,
):
    """Build a (optionally faceted) PCA/LDA/PLSR scatter figure.

    Args:
        data (pd.DataFrame): The source frame.
        pca: The fitted model providing ``explained_variance_ratio_``.
        pca_pc (np.ndarray): The transformed coordinates to plot.
        col_names (list): Feature names for the loadings.
        main_col (str, optional): Grouping column. Defaults to "treatment".
        title (str, optional): Figure title. Defaults to "PCA".
        ncols (int, optional): Subplot columns when faceting. Defaults to 4.
        facet_col (str, optional): Column to facet by; when None, a single plot.
            Defaults to None.
        width (int, optional): Figure width. Defaults to 800.
        height (int, optional): Figure height. Defaults to None.
        plot_loadings (bool, optional): Draw feature loadings. Defaults to
            False.
        draw_confidence_ellipse (bool, optional): Draw confidence ellipses.
            Defaults to False.

    Returns:
        go.Figure: The constructed figure.
    """
    plot_df = pd.DataFrame(
        data={
            main_col: data[main_col].astype(str),
            "PC1": pca_pc[:, 0] / abs(pca_pc[:, 0]).max(),
            "PC2": pca_pc[:, 1] / abs(pca_pc[:, 1]).max(),
        }
    )

    if facet_col is None:
        fig = plot_scatter(
            fig=go.Figure(),
            data=plot_df,
            draw_confidence_ellipse=draw_confidence_ellipse,
            show_legend=True,
            pca=pca if plot_loadings is True else None,
            col_names=col_names if plot_loadings is True else None,
            main_col=main_col,
        )
    else:
        plot_df[facet_col] = data[facet_col]
        # plot_df = plot_df.sort_values(facet_col)
        facets = list(plot_df[facet_col].unique())
        nrows = (
            len(facets) // ncols
            if len(facets) % ncols == 0
            else (len(facets) // ncols) + 1
        )
        fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=facets)
        col, row = 1, 1
        for facet in facets:
            fig = plot_scatter(
                fig=fig,
                data=plot_df[plot_df[facet_col] == facet].sort_values(main_col),
                draw_confidence_ellipse=draw_confidence_ellipse,
                show_legend=True,  # (col == 1 and row == 1) or col is None,
                col=col,
                row=row,
                pca=pca if plot_loadings is True else None,
                col_names=col_names if plot_loadings is True else None,
                main_col=main_col,
            )
            col += 1
            if col > ncols:
                col = 1
                row += 1

    if pca is not None:
        fig = fig.update_layout(
            xaxis_title=f"PC1 ({pca.explained_variance_ratio_[0] * 100:.2f}%)",
            yaxis_title=f"PC2 ({pca.explained_variance_ratio_[1] * 100:.2f}%)",
            width=width,
            height=height,
            title=title,
        )
    else:
        fig = fig.update_layout(width=width, height=height, title=title)

    # fig.update_xaxes(range=[-1.2, 1.2])
    # fig.update_yaxes(range=[-1.2, 1.2])

    return fig


def plot_embedding(X, y, title, idx):
    """Plot a 2D embedding of ``X`` colored by the target ``y``.

    Args:
        X (np.ndarray): A ``(2, n)`` or ``((n, 2)``-shaped embedding matrix.
        y (pd.Series): Target values used for coloring.
        title (str): Plot title.
        idx (int): Panel index, rendered as a lowercase lettered tag.

    Returns:
        plotnine object: The constructed embedding plot.
    """
    X = MinMaxScaler().fit_transform(X)

    return (
        gg.ggplot(
            data=pd.DataFrame(
                {"x": X.T[0], "y": X.T[1], "OIV": y.astype(int).astype(str)}
            ),
            mapping=gg.aes("x", "y", color="OIV"),
        )
        + gg.geom_point(alpha=0.5)
        + gg.stat_ellipse()
        + gg.labs(title=title, tag=f"{chr(idx + 65)})".lower())
    )


def plot_lda(data, target):
    """Plot an LDA scatter colored by target, with an accuracy title.

    Args:
        data (pd.DataFrame): The source frame.
        target (str): The target column.

    Returns:
        plotnine object: The constructed LDA plot.
    """
    mpd = get_model_plot_data(df=data, df_cols=[target], model="lda", target=target)
    df = mpd["df"].assign(**{target: lambda x: x[target].astype(str)})
    add_ellipsies = "PC2" in df
    if not add_ellipsies:
        df["PC2"] = 0

    p = gg.ggplot(data=df, mapping=gg.aes("PC1", "PC2", color=target))
    if add_ellipsies:
        p += gg.stat_ellipse(size=3)

    return (
        p
        + gg.labs(title=f"{target} accuracy {mpd["score"]:.2f}")
        + gg.geom_point(size=2, alpha=0.5)
    )


def plot_dataset(
    df,
    selected_columns: list = PredictedVariable.annotated(),
    figure_size: tuple = (12, 8),
):
    """Plot value-count histograms for a set of predicted-variable columns.

    Args:
        df (pd.DataFrame): The source frame.
        selected_columns (list, optional): Columns (``PredictedVariable`` or
            names) to plot. Defaults to the annotated variables.
        figure_size (tuple, optional): Figure size. Defaults to (12, 8).

    Returns:
        plotnine object: The faceted histogram plot.
    """
    selected_columns = [c.value for c in selected_columns]
    return (
        gg.ggplot(
            data=pd.concat(
                [
                    df[["dpi", col]]
                    .value_counts()
                    .reset_index()
                    .assign(num_col=lambda x: x[col])
                    .assign(value=lambda x: x[col].astype(int))
                    .assign(value=lambda x: x[col].astype(str).str.replace(".0", ""))
                    .assign(dpi=lambda x: x.dpi.astype(str))
                    .assign(variable=col)
                    .assign(
                        variable=lambda x: pd.Categorical(
                            x.variable, categories=selected_columns
                        )
                    )
                    .drop([col], axis=1)
                    for col in selected_columns
                ]
            ),
            mapping=gg.aes(f"reorder(value, num_col)", "count", fill="dpi"),
        )
        + gg.theme_gray()
        + gg.geom_col(color="white")
        + gg.facet_wrap("variable", scales="free")
        + gg.labs(x="value")
        + gg.theme(figure_size=figure_size)
    )


def plot_confusion_matrix(
    y,
    y_pred,
    labels: list = ["1", "3", "5", "7", "9"],
    x_axis_label: str = "True label",
    y_axis_label: str = "Predicted label",
    title: str = "",
):
    """Plot a confusion matrix as a filled tile grid.

    Args:
        y: True labels.
        y_pred: Predicted labels.
        labels (list, optional): Label categories. Defaults to OIV levels.
        x_axis_label (str, optional): X axis label. Defaults to "True label".
        y_axis_label (str, optional): Y axis label. Defaults to
            "Predicted label".
        title (str, optional): Plot title. Defaults to "".

    Returns:
        plotnine object: The confusion-matrix plot.
    """
    return (
        gg.ggplot(
            data=pd.DataFrame(
                confusion_matrix(y_true=y, y_pred=y_pred),
                columns=labels,
                index=labels,
            )
            .melt(ignore_index=False)
            .reset_index()
            .set_axis(labels=[x_axis_label, y_axis_label, "cardinal"], axis=1)
            .sort_values(x_axis_label, ascending=False)
            .assign(
                **{
                    x_axis_label: lambda x: pd.Categorical(
                        x[x_axis_label], categories=x[x_axis_label].unique()
                    )
                }
            ),
            mapping=gg.aes(x=y_axis_label, y=x_axis_label, fill="cardinal"),
        )
        + gg.geom_tile(color="white")
        + gg.geom_label(mapping=gg.aes(label="cardinal"), fill="white", size=12)
        + gg.labs(fill="", title=title)
        + gg.theme_tufte()
    )


def plot_regression_as_cm(
    df: pd.DataFrame,
    add_tiles: bool = True,
    add_violins: bool = True,
    violin_style="full",
    add_jitter: bool = True,
    add_points: bool = False,
    flip_x: bool = True,
    flip_coords: bool = True,
    target_var: PredictedVariable = PredictedVariable.OIV,
    figure_size: tuple = (8, 6),
    error_measure: str = "rmse",
    rank_error: bool = True,
    true_label_mae: bool = False,
    true_label_cardinal: bool = True,
):
    """Plot predicted-vs-true labels as a confusion-matrix style grid.

    Args:
        df (pd.DataFrame): Frame with ``target_var.value`` and
            ``target_var.pred`` columns.
        add_tiles (bool, optional): Draw background tiles. Defaults to True.
        add_violins (bool, optional): Draw violin layers. Defaults to True.
        violin_style (str, optional): Violin style. Defaults to "full".
        add_jitter (bool, optional): Add a jitter layer. Defaults to True.
        add_points (bool, optional): Add raw points. Defaults to False.
        flip_x (bool, optional): Reverse the x ordering. Defaults to True.
        flip_coords (bool, optional): Flip the plot coordinates. Defaults to
            True.
        target_var (PredictedVariable, optional): The target variable. Defaults
            to OIV.
        figure_size (tuple, optional): Figure size. Defaults to (8, 6).
        error_measure (str, optional): "rmse" or "mae" for the title.
            Defaults to "rmse".
        rank_error (bool, optional): Compute the error on compressed values.
            Defaults to True.
        true_label_mae (bool, optional): Reserved flag. Defaults to False.
        true_label_cardinal (bool, optional): Reserved flag. Defaults to True.

    Returns:
        plotnine object: The constructed plot.
    """
    df_compressed = df.assign(
        **{
            target_var.value: target_var.transform(
                df[target_var.value], VarMode.SOURCE, VarMode.CONTINUOUS
            ),
            target_var.pred: target_var.transform(
                df[target_var.pred], VarMode.SOURCE, VarMode.CONTINUOUS
            ),
        }
    )

    p = gg.ggplot(
        df_compressed.sort_values(target_var.value, ascending=flip_x is False)
        .assign(offset_jitter=lambda x: x[target_var.value] + 0.85)
        .assign(
            **{
                target_var.value: lambda x: pd.Categorical(
                    x[target_var.value].astype(int),
                    categories=x[target_var.value].astype(int).unique(),
                )
            }
        )
        .assign(round_pred=lambda x: x[target_var.pred].round()),
        mapping=gg.aes(x=target_var.value, y=target_var.pred, fill=target_var.value),
    )
    if add_tiles is True:
        p += gg.geom_tile(
            fill="white",
            color="black",
            mapping=gg.aes(x=target_var.value, y="round_pred"),
        )
    if add_violins is True:
        p = p + gg.geom_violin(alpha=1, style=violin_style, width=1)
    if add_jitter is True:
        jitter_mapping = (
            None
            if add_violins is False or violin_style == "full"
            else gg.aes(x="offset_jitter")
        )
        p = p + gg.geom_jitter(
            mapping=jitter_mapping,
            height=0,
            random_state=42,
            alpha=0.4,
            width=0.1,
        )
    if add_points is True:
        p = p + gg.geom_point(alpha=0.2, color="black")

    p = p + gg.scale_x_discrete(
        breaks=list(df_compressed[target_var.value].unique()),
        labels=[
            f"{int(val)} ({len(df[df[target_var.value] == val])})"
            for val in df[target_var.value].unique()
        ],
        drop=False,
    )
    y_values = pd.concat(
        [df_compressed[target_var.value], df_compressed[target_var.pred]]
    )
    p = p + gg.scale_y_continuous(
        breaks=list(df_compressed[target_var.value].unique()),
        labels=list(df[target_var.value].astype(int).unique()),
        limits=(min(y_values.min(), 0) - 0.5, math.ceil(y_values.max()) + 0.5),
    )
    # p = p + gg.scale_color_discrete(
    #     breaks=list(df_compressed[target_var.value].unique()),
    #     labels=list(df[target_var.value].astype(int).unique()),
    # )
    p = p + gg.scale_fill_discrete(
        breaks=[],
        labels=[],
    )

    yt, yp = (
        (df_compressed[target_var.value], df_compressed[target_var.pred])
        if rank_error is True
        else (df[target_var.value], df[target_var.pred])
    )
    err_val = (
        root_mean_squared_error(yt, yp)
        if error_measure == "rmse"
        else mean_absolute_error(yt, yp)
    )
    err_name = "RMSE" if error_measure == "rmse" else "MAE"
    p = (
        p
        + gg.scale_fill_discrete(
            breaks=[],
            labels=[],
        )
        # + gg.scale_fill_discrete(
        #     labels=lambda breaks: [int(val) * 2 + 1 for val in breaks]
        # )
        + gg.labs(
            x="True label",
            y="Predicted label",
            fill="",
            title=f"{err_name}: {err_val:.3f}",
        )
    )
    if flip_coords is True:
        p += gg.coord_flip()

    return p + gg.theme_tufte() + gg.theme(figure_size=figure_size)


def plot_correlation(
    df: pd.DataFrame,
    text_size: int = 10,
    figure_size: tuple[int] | None = (6, 5),
    title: str | None = "Corrélation des variables",
    method: Literal["pearson", "kendall", "spearman"] = "pearson",
):
    """Plot a correlation heatmap of the frame's columns.

    Args:
        df (pd.DataFrame): The source frame; its numeric columns are correlated.
        text_size (int, optional): Label and axis text size. Defaults to 10.
        figure_size (tuple[int] | None, optional): Figure size. Defaults to
            (6, 5).
        title (str | None, optional): Plot title. Defaults to a French caption.
        method (Literal["pearson", "kendall", "spearman"], optional):
            Correlation method. Defaults to "pearson".

    Returns:
        plotnine object: The correlation heatmap.
    """
    return (
        gg.ggplot(
            data=df.corr(method=method)
            .melt(ignore_index=False)
            .reset_index()
            .set_axis(labels=["var1", "var2", "value"], axis=1)
            .assign(lab_text=lambda x: np.round(x.value, 3))
            .assign(lab_text_color=lambda x: np.where(x.value > 0, 1, -1))
            .assign(var1=lambda x: x.var1.str.replace("_", " "))
            .assign(var2=lambda x: x.var2.str.replace("_", " "))
            .assign(var1=lambda x: pd.Categorical(x.var1, categories=x.var1.unique()))
            .assign(var2=lambda x: pd.Categorical(x.var2, categories=x.var2.unique())),
            mapping=gg.aes(x="var1", y="var2", fill="value", color="lab_text_color"),
        )
        + gg.geom_tile(width=0.97, height=0.97)
        + gg.geom_label(mapping=gg.aes(label="lab_text"), fill="white", size=text_size)
        + gg.scale_fill_gradient2()
        + gg.scale_color_gradient2(breaks=[])
        + gg.theme_tufte()
        + gg.labs(title=title, x="", y="", fill="Corrélation")
        + gg.theme(
            axis_text_x=gg.element_text(rotation=45, hjust=1, size=text_size),
            axis_text_y=gg.element_text(size=text_size),
            figure_size=figure_size,
        )
    )

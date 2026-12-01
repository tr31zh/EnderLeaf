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

from src.enderprocess.consts import PT_DI_SEGMENTED, IMAGENET_MEAN, IMAGENET_STD
from src.enderprocess.enums import AugKind, PredictedVariable, VarMode
from src.enderprocess.image import load_row


class RMSE(nn.Module):
    def __init__(self, *args, reduction: str = "mean", **kwargs):
        super().__init__()
        self._mse = nn.MSELoss(reduction=reduction)

    def forward(self, input, target):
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
    def __init__(
        self,
        kinds: list[AugKind],
        size: int,
        mean: tuple = IMAGENET_MEAN,
        std: tuple = IMAGENET_STD,
        use_mask: bool = True,
    ):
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
        return self.to_tensor(self.transform(self.resize(image)))

    def __repr__(self) -> str:
        return (
            repr(self._resize_aug)
            + "\n"
            + repr(self._transform_aug)
            + "\n"
            + repr(self._to_tensor_aug)
        )

    def to_dict(self) -> dict:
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
        with open(dst.with_suffix(".json"), "w") as f:
            json.dump(self.to_dict(), f)

    def resize(self, image):
        return (
            image
            if self._resize_aug is None
            else self._resize_aug(image=image)["image"]
        )

    def transform(self, image):
        if self._use_mask is True:
            mask = 1 - np.where(image == (0, 0, 0), (1, 1, 1), (0, 0, 0))
            augmented = self._transform_aug(image=image, mask=mask)
            aug_img = augmented["image"]
            aug_mask = augmented["mask"]
            return np.where(aug_mask == (1, 1, 1), aug_img, np.zeros_like(aug_img))
        else:
            return self._transform_aug(image=image)["image"]

    def to_tensor(self, image):
        return (
            image
            if self._to_tensor_aug is None
            else self._to_tensor_aug(image=image)["image"]
        )

    @property
    def kinds(self) -> list:
        return self._kinds


class MaeDataset(Dataset):
    def __init__(
        self, data: pd.DataFrame, root_path: str = PT_DI_SEGMENTED, transform=None
    ):
        self.transform = transform
        self.data = data
        self.root_path = root_path

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image = self.open_image(idx)
        if self.transform is not None:
            image = self.transform(image=image)["image"]
        return image

    def open_image(self, idx):
        return load_row(row=self.data.iloc[idx], root=self.root_path)


# DEFAULT_COL_FILTERS = ["morph_", "cl_", "glcm_"]
DEFAULT_COL_FILTERS = ["cl_", "glcm_"]


def filter_columns(
    data, col_filters: list = DEFAULT_COL_FILTERS, keep_columns: list = []
):
    columns = keep_columns[:]
    for prefix in col_filters:
        columns.extend([c for c in data.columns if prefix in c])
    return data[columns]


def confidence_ellipse(x, y, n_std=1.96, size=100):
    """
    Get the covariance confidence ellipse of *x* and *y*.
    Parameters
    ----------
    x, y : array-like, shape (n, )
        Input data.
    n_std : float
        The number of standard deviations to determine the ellipse's radiuses.
    size : int
        Number of points defining the ellipse
    Returns
    -------
    String containing an SVG path for the ellipse

    References (H/T)
    ----------------
    https://matplotlib.org/3.1.1/gallery/statistics/confidence_ellipse.html
    https://community.plotly.com/t/arc-shape-with-path/7205/5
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

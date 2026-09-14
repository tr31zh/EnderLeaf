from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)

from matplotlib.figure import Figure
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import plotly.express as px
import plotnine as gg

import torch
from torch.utils.data import Dataset

import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.consts import PT_DI_SEGMENTED, PT_DI_CROPPED, ANNOTATION_COLUMNS
from src.enums import PredictionMode
from src.image import load_row, load_image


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
                        A.Rotate(p=0.7),
                        A.RandomBrightnessContrast(
                            brightness_limit=0.2, contrast_limit=0.2, p=0.4
                        ),
                    ]
                )
            case "normalize":
                aug_list.extend([A.Normalize(mean=mean, std=std)])
            case "to_tensor":
                aug_list.extend([ToTensorV2()])
            case "un_normalize":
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
            case _:
                raise NotImplementedError(f"Unknown kind {kind}")
    return A.Compose(aug_list)


class MaeDataset(Dataset):
    def __init__(
        self, data: pd.DataFrame, image_type: str = PT_DI_SEGMENTED, transform=None
    ):
        self.transform = transform
        self.data = data
        self.image_type = image_type

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image = self.open_image(idx)
        if self.transform is not None:
            image = self.transform(image=image)["image"]
        return image

    def open_image(self, idx):
        return load_row(row=self.data.iloc[idx], root=self.image_type)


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
            for col in self.predicted_vars:
                if self.data[col].max() == 1:
                    pass
                else:
                    self.data[col] = (self.data[col] - 1) // 2
                    self.data[col] = self.data[col].astype(int)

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


def get_model_plot_data(
    df: pd.DataFrame,
    model: str,
    df_cols: list,
    target: str | None = None,
    col_filters: list = DEFAULT_COL_FILTERS,
    keep_columns: list = [],
    col_names=None,
    n_components=2,
) -> pd.DataFrame:
    match model.lower():
        case "pca":
            func = calc_pca
        case "lda":
            func = calc_lda
        case _:
            raise NotImplementedError(f"Unknown model {model}")
    data, columns, model, pc, score = func(
        data=df,
        target=target,
        col_names=col_names,
        col_filters=col_filters,
        keep_columns=keep_columns,
        n_components=n_components,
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
    df, selected_columns: list = ANNOTATION_COLUMNS, figure_size: tuple = (12, 8)
):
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
        + gg.geom_tile()
        + gg.geom_label(mapping=gg.aes(label="cardinal"), fill="white", size=12)
        + gg.labs(fill="")
        + gg.theme_tufte()
    )

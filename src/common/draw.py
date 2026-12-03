from pathlib import Path

import numpy as np
import cv2
import pandas as pd

import torch
import albumentations as A

from matplotlib.figure import Figure
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from src.common.consts import (
    C_CBF_RED,
    C_CBF_GREEN,
    C_CBF_BLUE,
    COLOR_SPACES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PT_DS_SEGMENTED,
)
from src.common.utils_file import row_to_path
from src.common.image import get_channels, load_image, replace_color


def plot_image_to_ax(
    ax, image, title=None, fontsize=18, remove_axis=True, title_loc="center"
):
    """Plot image to existing ax and set title

    Args:
        ax (Matplotlib ax): target ax
        image (Opencv Image): source image
        title (str, optional): image title. Defaults to None.
        fontsize (int, optional): Font size in matplotlib scale. Defaults to 18.
        remove_axis (bool): Remove ax axii. Defaults to True.
        title_loc (str): Title location. Defaults to center.
    """
    if len(image.shape) == 2:
        ax.imshow(image, cmap="gray")
    else:
        ax.imshow(image)
    if title is not None:
        ax.set_title(title, fontsize=fontsize)
    ax.set_axis_off()


def image_grid(
    images: list,
    row_count: int,
    col_count: int | None = None,
    figsize: tuple | int = (20, 20),
) -> Figure:
    """Builds image mosaic in Matplotlib Figure

    Args:
        images (list): List of images
        row_count (int): Row count
        col_count (int | None, optional): Column count. Defaults to None.
        figsize (tuple, optional): Figure size. Defaults to (20, 20).

    Returns:
        Figure: Matplotlib figure with images
    """
    col_count = row_count if col_count is None else col_count
    # Square grid when only a row count is given
    fig = Figure(
        figsize=(
            figsize
            if isinstance(figsize, tuple)
            else (col_count * figsize, row_count * figsize)
        )
    )
    axii = fig.subplots(nrows=row_count, ncols=col_count)
    for ax, image in zip(axii.flatten(), images):
        try:
            plot_image_to_ax(ax=ax, image=image)
        except:
            ax.set_axis_off()
    for ax in axii.flatten():
        ax.set_axis_off()

    fig.tight_layout()
    return fig


def draw_circles(image, circles, thickness=12):
    """Draws detected circles on the image with different colors based on their status

    Args:
        image (np.ndarray): Input image
        circles (dict): Dictionary containing circle data:
            - "accepted": list of (id, cx, cy, r)
            - "discarded_position": list of (id, cx, cy, r)
            - "discarded_accu": list of (id, cx, cy, r)
        thickness (int, optional): Thickness of the circle lines. Defaults to 12.

    Returns:
        np.ndarray: Image with circles drawn
    """
    out = image.copy()
    # Accepted discs: solid black ring at full thickness
    for _, cx, cy, r in circles["accepted"]:
        out = cv2.circle(out, (cx, cy), r, (0, 0, 0), thickness=thickness)
    # Discarded for position: red ring at half thickness
    for _, cx, cy, r in circles["discarded_position"]:
        out = cv2.circle(out, (cx, cy), r, (255, 0, 0), thickness=thickness // 2)
    # Discarded for accuracy: magenta ring at half thickness
    for accu, cx, cy, r in circles["discarded_accu"]:
        _ = cv2.circle(out, (cx, cy), r, (255, 0, 255), thickness=thickness // 2)
    return out


def resize_with_padding(
    image: np.ndarray,
    max_size: int,
    out_width: int | None = None,
    out_height: int | None = None,
    interpolation: int = cv2.INTER_CUBIC,
) -> np.ndarray:
    """Resizes an image and adds padding to maintain aspect ratio or reach target size

    Args:
        image (np.ndarray): Source image
        max_size (int): Maximum dimension size
        out_width (int | None, optional): Target output width. Defaults to None.
        out_height (int | None, optional): Target output height. Defaults to None.
        interpolation (int, optional): Interpolation method. Defaults to cv2.INTER_CUBIC.

    Returns:
        np.ndarray: Resized and padded image
    """
    # Resize down to max_size, then pad up to the target (or max_size) in each axis
    return A.Compose(
        [
            A.LongestMaxSize(max_size=max_size, p=1, interpolation=interpolation),
            A.PadIfNeeded(
                min_height=max_size if out_height is None else out_height,
                min_width=max_size if out_width is None else out_width,
                p=1,
                border_mode=cv2.BORDER_CONSTANT,
            ),
        ]
    )(image=image)["image"]


def plot_focus_plotly(df, width: int = 400):
    """Plots focus values using Plotly

    Args:
        df (pd.DataFrame): DataFrame containing focus values with 'z' as index or column
        width (int, optional): Width of the figure. Defaults to 400.

    Returns:
        plotly.graph_objects.Figure: Plotly figure
    """
    fig = px.line(
        pd.melt(df, id_vars=["z"]),
        x="z",
        y="value",
        color="variable",
        markers=True,
        width=width,
    )
    fig.update_traces(mode="markers+lines", hovertemplate=None)
    fig.update_layout(hovermode="x unified")
    return fig


def plot_focus_plt(df, width: int = 200):
    """Plots focus values using Matplotlib and Seaborn

    Args:
        df (pd.DataFrame): DataFrame containing focus values with 'z' as index or column
        width (int, optional): Figure width. Defaults to 200.

    Returns:
        Figure: Matplotlib figure
    """
    df_melted = pd.melt(df, id_vars=["z"])
    fig = Figure(figsize=(4, 4))
    ax = fig.subplots(nrows=1, ncols=1)
    sns.lineplot(
        data=df_melted,
        x="z",
        y="value",
        hue="variable",
        markers=True,
        dashes=False,
        ax=ax,
    )
    return fig


def plot_images_with_histograms(
    images: list,
    color_spaces: list = ["rgb"],
    fig_height: int = 4,
    titles: list | None = None,
):
    """Plots images along with their color histograms for specified color spaces

    Args:
        images (list): List of images to plot
        color_spaces (list, optional): List of color spaces to compute histograms for. Defaults to ["rgb"].
        fig_height (int, optional): Height of the figure per image/histogram set. Defaults to 4.
        titles (list | None, optional): Titles for the images. Defaults to None.

    Returns:
        Figure: Matplotlib figure containing images and histograms
    """
    fig = Figure(
        figsize=(len(images) * fig_height, fig_height * (len(color_spaces) + 1))
    )
    axii = fig.subplots(nrows=1 + len(color_spaces), ncols=len(images))
    for idx, image in enumerate(images):
        ax_img = axii[0, idx] if len(images) > 1 else axii[0]
        ax_hists = axii[1:, idx] if len(images) > 1 else axii[1:]

        ax_img.imshow(image)
        if titles is not None and len(titles) > idx:
            ax_img.set_title(titles[idx])
        ax_img.set_axis_off()

        for ax_hist, color_space in zip(ax_hists, color_spaces):
            for color_value, color_label, channel in zip(
                [C_CBF_RED, C_CBF_GREEN, C_CBF_BLUE],
                COLOR_SPACES[color_space],
                get_channels(image=image, color_space=color_space),
            ):
                histr = cv2.calcHist([channel], [0], None, [256], [0, 256])
                ax_hist.plot(
                    histr, color=np.array(color_value) / 255, label=color_label
                )
            ax_hist.set_axis_off()
            # Show the color-channel legend only once, on the first image column
            if idx == 0:
                ax_hist.legend()

    fig.tight_layout()
    return fig


def draw_marker(
    image,
    pos: list,
    marker_size: int,
    thickness: int,
    colors: tuple,
    marker_type=cv2.MARKER_CROSS,
):
    """Draw a two-layer marker (an outer and a smaller inner one) at pos.

    Args:
        image (np.ndarray): Image to draw on (copied by the first call).
        pos (list): (x, y) location of the marker.
        marker_size (int): Size of the outer marker; the inner one is half this.
        thickness (int): Thickness of the outer marker; the inner one is half this.
        colors (tuple): (outer_color, inner_color) used for the two layers.
        marker_type (int, optional): OpenCV marker type. Defaults to
            cv2.MARKER_CROSS.

    Returns:
        np.ndarray: The image with the two-layer marker drawn.
    """
    return cv2.drawMarker(
        cv2.drawMarker(
            image,
            pos,
            color=colors[0],
            markerType=marker_type,
            markerSize=marker_size,
            thickness=thickness,
        ),
        pos,
        color=colors[1],
        markerType=marker_type,
        markerSize=marker_size // 2,
        thickness=thickness // 2,
    )


def draw_seeds(image, input_points, input_labels, marker_size=None, marker_thickness=4):
    """Annotate an image with seed markers, colour-coded by label.

    Label 0 (background) seeds are drawn as red tilted crosses, every other label (foreground) as green
    squares.

    Args:
        image (np.ndarray): Image to annotate (copied before drawing).
        input_points (list): List of (x, y) seed locations.
        input_labels (list): Label for each seed; 0 selects the red cross marker.
        marker_size (int, optional): Marker size. If None, it is derived from the
            image size. Defaults to None.
        marker_thickness (int, optional): Marker line thickness. Defaults to 4.

    Returns:
        np.ndarray: The image with the seed markers drawn.
    """
    image = image.copy()
    marker_size = max(image.shape) // 50 if marker_size is None else marker_size

    for seed, label in zip(input_points, input_labels):
        image = draw_marker(
            image=image,
            pos=seed,
            marker_size=marker_size,
            thickness=marker_thickness,
            colors=((255, 255, 255), C_CBF_RED if label == 0 else C_CBF_GREEN),
            marker_type=cv2.MARKER_TILTED_CROSS if label == 0 else cv2.MARKER_SQUARE,
        )

    return image


def plot_images_with_histograms(
    images: list,
    color_spaces: list = ["rgb"],
    fig_height: int = 4,
    titles: list | None = None,
):
    """Plot images side by side with a per-color-space channel histogram below each.

    Args:
        images (list): Images to display.
        color_spaces (list, optional): Color spaces whose channel histograms are
            plotted. Defaults to ["rgb"].
        fig_height (int, optional): Height of each column. Defaults to 4.
        titles (list, optional): Per-image titles. Defaults to None.

    Returns:
        Figure: The matplotlib figure.
    """
    fig = Figure(
        figsize=(len(images) * fig_height, fig_height * (len(color_spaces) + 1))
    )
    axii = fig.subplots(nrows=1 + len(color_spaces), ncols=len(images))
    for idx, image in enumerate(images):
        ax_img = axii[0, idx] if len(images) > 1 else axii[0]
        ax_hists = axii[1:, idx] if len(images) > 1 else axii[1:]

        ax_img.imshow(image)
        if titles is not None and len(titles) > idx:
            ax_img.set_title(titles[idx])
        ax_img.set_axis_off()

        for ax_hist, color_space in zip(ax_hists, color_spaces):
            for color_value, color_label, channel in zip(
                [C_CBF_RED, C_CBF_GREEN, C_CBF_BLUE],
                COLOR_SPACES[color_space],
                get_channels(image=image, color_space=color_space),
            ):
                histr = cv2.calcHist([channel], [0], None, [256], [0, 256])
                ax_hist.plot(
                    histr, color=np.array(color_value) / 255, label=color_label
                )
            ax_hist.set_axis_off()
            if idx == 0:
                ax_hist.legend()

    fig.tight_layout()
    return fig


def show_torch_image(ax, image, title: str | None = ""):
    """Display a normalized torch image on a matplotlib axis.

    The image is un-normalized with IMAGENET_MEAN/IMAGENET_STD and scaled to
    0-255 before display.

    Args:
        ax (matplotlib.axes.Axes): Axis to draw on.
        image (torch.Tensor): Image tensor of shape [H, W, 3].
        title (str, optional): Title shown above the image. Defaults to "".
    """
    # image is [H, W, 3]
    assert image.shape[2] == 3
    ax.imshow(torch.clip((image * IMAGENET_MEAN + IMAGENET_STD) * 255, 0, 255).int())
    if title is not None:
        ax.set_title(title, fontsize=16)
    ax.set_axis_off()
    return


def mae_demo_one_image(img, model):
    """Build a MAE reconstruction demo figure for one or more images.

    Runs the model, unpatchifies the prediction and mask, and lays out the
    original, masked, reconstructed, and reconstruction+visible images.

    Args:
        img (torch.Tensor): Input image tensor of shape [N, C, H, W].
        model (nn.Module): Masked autoencoder exposing unpatchify and patch_embed.

    Returns:
        Figure: The matplotlib figure with the reconstruction demo.
    """
    # run MAE
    pred_target, mask = model(img.float(), mask_ratio=0.85)
    pred_target, mask = pred_target.to("cpu"), mask.to("cpu")
    pred, target = pred_target
    pred = model.unpatchify(pred)
    pred = torch.einsum("nchw->nhwc", pred).detach().cpu()

    # visualize the mask
    mask = mask.detach()
    mask = mask.unsqueeze(-1).repeat(
        1, 1, model.patch_embed.patch_size[0] ** 2 * 3
    )  # (N, H*W, p*p*3)
    mask = model.unpatchify(mask)  # 1 is removing, 0 is keeping
    mask = torch.einsum("nchw->nhwc", mask).detach().cpu()

    x = torch.einsum("nchw->nhwc", img).to("cpu")

    # masked image
    im_masked = x * (1 - mask)

    # MAE reconstruction pasted with visible patches
    im_paste = x * (1 - mask) + pred * mask

    # make the plt figure larger
    nrows = x.shape[0]
    fig = Figure(figsize=(4 * nrows, 16))
    axii = fig.subplots(nrows=4, ncols=nrows)

    if nrows == 1:
        show_torch_image(axii[0], x[0], "original")
        show_torch_image(axii[1], im_masked[0], "masked")
        show_torch_image(axii[2], pred[0], "reconstruction")
        show_torch_image(axii[3], im_paste[0], "reconstruction + visible")
    else:
        for i in range(nrows):
            show_torch_image(axii[0, i], x[i], "original" if i == 0 else None)
            show_torch_image(axii[1, i], im_masked[i], "masked" if i == 0 else None)
            show_torch_image(axii[2, i], pred[i], "reconstruction" if i == 0 else None)
            show_torch_image(
                axii[3, i], im_paste[i], "reconstruction + visible" if i == 0 else None
            )

    fig.tight_layout()
    return fig


def plot_rejected_hist(df_src, height=600):
    """Plot a histogram of sheet load comments, annotated with the success count.

    Args:
        df_src (pd.DataFrame): Source data holding a comment column.
        height (int, optional): Plotly figure height. Defaults to 600.

    Returns:
        Figure: The plotly figure.
    """
    fig = px.histogram(
        data_frame=df_src.sort_values(["comment"]),
        x="comment",
        color="comment",
        # width=1000,
        height=height,
        text_auto=True,
    ).update_layout(
        font=dict(
            family="Courier New, monospace",
            size=14,
        ),
        xaxis=go.layout.XAxis(title="Time", showticklabels=False),
        xaxis_visible=False,
        legend=dict(xanchor="center", yanchor="top", y=-0.1, x=0.3),
    )

    fig.add_annotation(
        dict(
            x=0.1,
            y=-0.12,
            showarrow=False,
            text=f"From {df_src.shape[0]} sheets available {df_src[df_src.comment == 'success'].shape[0]} were successfully loaded",
            textangle=0,
            xanchor="left",
            xref="paper",
            yref="paper",
        )
    )

    return fig


def draw_plate(
    df: pd.DataFrame,
    fig_size=(18, 18),
    font_size=12,
    background_color: list | tuple | None = None,
    root_path: Path = PT_DS_SEGMENTED,
):
    """Arrange a plate of leaf disc images on a 9x9 grid by their row/col.

    Each image is looked up via row_to_path, padded to at least 1024x1024, and
    labelled with its row/col; missing files are skipped.

    Args:
        df (pd.DataFrame): Dataframe with row, col, and path columns.
        fig_size (tuple, optional): Figure size in inches. Defaults to (18, 18).
        font_size (int, optional): Font size of the row/col labels. Defaults to 12.
        background_color (list | tuple, optional): Colour replacing black
            pixels. Defaults to None.
        root_path (Path, optional): Root the image paths are built under.
            Defaults to PT_DS_SEGMENTED.

    Returns:
        Figure: The matplotlib figure with the plate.
    """
    fig = Figure(figsize=fig_size)
    axii = fig.subplots(nrows=9, ncols=9)
    padder = A.PadIfNeeded(min_height=1024, min_width=1024)

    for _, line in df.iterrows():
        image_path = row_to_path(row=line, root_path=root_path)
        if not image_path.is_file():
            continue
        row = line.row
        col = line.col
        if isinstance(row, str):
            row = ord(row) - 64
        if isinstance(col, str):
            col = ord(col) - 64
        row -= 1
        col -= 1
        ax = axii[row, col]
        image = padder(image=load_image(image_path=image_path))["image"]
        if background_color is not None:
            image = replace_color(
                image=image, old_color=(0, 0, 0), new_color=background_color
            )
        ax.imshow(image)
        t = ax.text(
            30,
            30,
            f"{line.row}, {line.col}",
            ha="left",
            va="top",
            fontsize=font_size,
            color="white",
        )
        t.set_bbox(dict(facecolor="black", alpha=1, edgecolor="red"))

    for ax in axii.flat:
        ax.set_axis_off()

    fig.tight_layout()
    fig.subplots_adjust(wspace=0, hspace=0)
    return fig

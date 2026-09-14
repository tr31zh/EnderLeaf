import random
import cv2

import numpy as np
from matplotlib.figure import Figure

import plotly.graph_objects as go
import plotly.express as px


import torch

from src.consts import (
    COLOR_SPACES,
    C_CBF_RED,
    C_CBF_GREEN,
    C_CBF_BLUE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from src.image import get_channels


def _update_axis(
    axis,
    image,
    title=None,
    fontsize=18,
    remove_axis=True,
    title_loc="center",
):
    axis.imshow(image, origin="upper")
    if title is not None:
        axis.set_title(title, fontsize=fontsize, loc=title_loc)
    if remove_axis is True:
        axis.set_axis_off()


def plot_images_with_histograms(
    images: list,
    color_spaces: list = ["rgb"],
    fig_height: int = 4,
    titles: list | None = None,
):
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
    # image is [H, W, 3]
    assert image.shape[2] == 3
    ax.imshow(torch.clip((image * IMAGENET_MEAN + IMAGENET_STD) * 255, 0, 255).int())
    if title is not None:
        ax.set_title(title, fontsize=16)
    ax.set_axis_off()
    return


def mae_demo_one_image(img, model):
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

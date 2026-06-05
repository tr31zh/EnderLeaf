import cv2

import numpy as np
from matplotlib.figure import Figure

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


def draw_mask(
    image,
    mask,
    foreground_type: str | tuple = "source",
    background_type: str | tuple = "bw",
    draw_contours: bool = True,
    contours_thickness: int = 4,
):
    if len(mask.shape) > 2 and mask.shape[2] == 3:
        mask = mask[:, :, 0]
    if foreground_type == "source":
        foreground = cv2.bitwise_and(image, image, mask=mask)
    elif isinstance(foreground_type, tuple) and len(foreground_type) == 3:
        foreground = np.zeros_like(image)
        foreground[mask != 0] = foreground_type
    else:
        raise NotImplementedError(f"Unknwon foreground:: {foreground_type}")

    if background_type == "bw":
        background = cv2.cvtColor(
            cv2.bitwise_and(image, image, mask=255 - mask), cv2.COLOR_RGB2GRAY
        )
        background = background * 0.4
        background[background > 255] = 255
        background = cv2.merge([background, background, background]).astype(np.uint8)
    elif background_type == "source":
        background = image.copy()
    elif isinstance(background_type, tuple):
        background = np.full_like(image, background_type)
    else:
        raise NotImplementedError(f"Unknwon background:: {background_type}")
    out = cv2.bitwise_or(foreground, background)
    if draw_contours is True:
        cur_color = 0
        colors = [C_CBF_RED, C_CBF_GREEN, C_CBF_BLUE]
        for cnt in cv2.findContours(
            mask, mode=cv2.RETR_LIST, method=cv2.CHAIN_APPROX_NONE
        )[0]:
            out = cv2.drawContours(
                out,
                [cnt],
                contourIdx=0,
                color=colors[cur_color],
                thickness=contours_thickness,
            )
            cur_color += 1
            if cur_color > len(colors) - 1:
                cur_color = 0

    return out


def draw_marker(
    image,
    pos: list,
    marker_size: int,
    thickness: int,
    colors: tuple,
    marker_type=cv2.MARKER_CROSS,
):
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
            show_torch_image(axii[0,i], x[i], "original" if i == 0 else None)
            show_torch_image(axii[1,i], im_masked[i], "masked" if i == 0 else None)
            show_torch_image(axii[2,i], pred[i], "reconstruction" if i == 0 else None)
            show_torch_image(
                axii[3,i], im_paste[i], "reconstruction + visible" if i == 0 else None
            )

    fig.tight_layout()
    return fig

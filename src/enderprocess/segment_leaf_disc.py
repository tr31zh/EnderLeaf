import math

import numpy as np
import cv2

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from segment_anything import sam_model_registry, SamPredictor

from src.common.consts import PT_CHECKPOINTS
from src.enderprocess.ml_utils import get_device
from src.common.utils_shape import Circle
from src.common.draw_primitives import draw_seeds, draw_mask


def get_predictor():
    """Build and return a device-loaded SAM ``SamPredictor``.

    Returns:
        SamPredictor: The SAM predictor, moved to the best available device.
    """
    sam = sam_model_registry["vit_h"](
        checkpoint=PT_CHECKPOINTS.joinpath("sam_vit_h_4b8939.pth")
    )
    sam.to(device=get_device())

    return SamPredictor(sam)


def get_negative_prompts(size):
    """Return corner point coordinates that seed SAM with negative labels.

    Args:
        size (int): Square image side length.

    Returns:
        list: Four ``[x, y]`` points near the four corners, inside the inset
        border.
    """
    b = int((size * (2**0.5 - 1)) / (4 * (2**0.5)))
    return [[b, b], [size - b, size - b], [b, size - b], [size - b, b]]


def get_positive_prompts(size, b_factor: float = 3):
    """Return point coordinates that seed SAM with positive (object) labels.

    Args:
        size (int): Square image side length.
        b_factor (float, optional): Multiplier on the corner inset used to place
            the four points around the center. Defaults to 3.

    Returns:
        list: Four ``[x, y]`` points around the image center.
    """
    b = int((size * (2**0.5 - 1)) / (4 * (2**0.5))) * b_factor
    center = size // 2
    return [
        [center + b, center + b],
        [center - b, center + b],
        [center + b, center - b],
        [center - b, center - b],
    ]


def get_seeds(image):
    """Build the point/label pairs used to seed a SAM prediction.

    Args:
        image (np.ndarray): The image to predict on.

    Returns:
        tuple: ``input_points`` (the negative corner points) and
        ``input_labels`` (a list of ``1``s, one per point).
    """
    _, width = image.shape[:2]
    pos_p = get_negative_prompts(width)
    return np.array(pos_p), np.array([1 for _ in range(len(pos_p))])


def predict_image(predictor, image, multimask_output: bool = True):
    """Run a SAM prediction on an image with corner point seeds.

    Args:
        predictor (SamPredictor): A prepared SAM predictor.
        image (np.ndarray): The image to segment.
        multimask_output (bool, optional): Ask SAM for multiple masks.
            Defaults to True.

    Returns:
        tuple: ``masks``, ``scores``, ``logits`` from SAM and the index of the
        highest-scoring mask.
    """
    predictor.set_image(image)
    input_points, input_labels = get_seeds(image)

    masks, scores, logits = predictor.predict(
        point_coords=input_points,
        point_labels=input_labels,
        multimask_output=multimask_output,
    )
    return masks, scores, logits, np.argmax(scores)


def to_mask(mask, keep_background: bool = True):
    """Convert a boolean/float mask to a uint8 mask.

    Args:
        mask (np.ndarray): The source mask.
        keep_background (bool, optional): Invert the mask so the background is
            the high value. Defaults to True.

    Returns:
        np.ndarray: A ``uint8`` mask with values in ``{0, 255}``.
    """
    mask = np.where(mask.astype(int) == 0, 0, 255).astype(np.uint8)
    if keep_background is True:
        mask = 255 - mask
    return mask

def to_bool(mask, keep_background: bool = True):
    """Convert a mask to a boolean array.

    Args:
        mask (np.ndarray): The source mask.
        keep_background (bool, optional): Invert the mask so the background is
            the high value. Defaults to True.

    Returns:
        np.ndarray: A boolean mask.
    """
    mask = np.where(mask == 0, False, True).astype(np.bool)
    if keep_background is True:
        mask = 255 - mask
    return mask


def predict_mask(
    predictor, image, keep_background: bool = True, multimask_output: bool = True
):
    """Return the best-scoring SAM mask for an image as a uint8 mask.

    Args:
        predictor (SamPredictor): A prepared SAM predictor.
        image (np.ndarray): The image to segment.
        keep_background (bool, optional): Invert the mask to keep the
            background. Defaults to True.
        multimask_output (bool, optional): Ask SAM for multiple masks.
            Defaults to True.

    Returns:
        np.ndarray: The uint8 mask of the highest-scoring prediction.
    """
    masks, scores, logits, best_index = predict_image(
        predictor, image, multimask_output=multimask_output
    )
    return to_mask(masks[best_index], keep_background=keep_background)


def demo_prediction(image, masks, scores, logits, best_index):
    """Build a figure visualizing a SAM prediction for debugging.

    Args:
        image (np.ndarray): The source image.
        masks (np.ndarray): The SAM-predicted masks.
        scores (np.ndarray): Per-mask confidence scores.
        logits (np.ndarray): The raw mask logits.
        best_index (int): Index of the best mask (ignored in favor of
            ``argmax(scores)``).

    Returns:
        matplotlib.figure.Figure: The visualization figure.
    """
    input_points, input_labels = get_seeds(image)

    best_idx = np.argmax(scores)

    fig = Figure(figsize=(16, 12))
    axii = fig.subplots(nrows=2, ncols=3)

    axii[0, 0].imshow(draw_seeds(image, input_points, input_labels))
    axii[0, 0].set_title("Source")

    axii[0, 1].imshow(logits[best_index])
    axii[0, 1].set_title("Logits")

    axii[0, 2].imshow(
        draw_seeds(
            image=draw_mask(image=image, mask=to_mask(masks[best_index])),
            input_points=input_points,
            input_labels=input_labels,
        )
    )
    axii[0, 2].set_title("Masked")

    for i in range(len(scores)):
        axii[1, i].imshow(
            draw_seeds(
                image=draw_mask(image=image, mask=to_mask(masks[i])),
                input_points=input_points,
                input_labels=input_labels,
            )
        )
        axii[1, i].set_title(f"Score {scores[i]:.2f} {'*' if i == best_idx else ''}")

    for ax in axii.flat:
        ax.set_axis_off()

    fig.tight_layout()

    return fig

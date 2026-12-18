"""Colour-space helpers for the EnderLeaf/common image layer.

This module holds the colour-related image helpers: channel extraction and
histogram equalisation in a chosen colour space, per-channel image merging, and
the RGB colour-mapping helpers (``scaled_rgb`` / ``build_color_steps`` /
``replace_color``).

It sits just above :mod:`src.common.image_base` in the ``src/common`` layering:
it depends only on :mod:`src.common.image_base` (for ``to_pil``), the shared
constants/enums, and third-party libraries (``numpy``, ``cv2``). It does **not**
import from ``image_proc`` / ``image_draw`` / ``image_plot`` or from the
``enderscope`` / ``enderleaf`` / ``enderprocess`` layers, keeping the foundation
acyclic.

``image_proc`` re-imports the channel helpers it still uses internally
(``get_channel`` in ``canny`` / ``get_masked_color_data`` / ``Thresholder``).
"""

from typing import Literal

import numpy as np
import cv2

from src.common.image_base import to_pil
from src.common.consts import COLOR_SPACES
from src.common.enums import ImageMergeMode


# MARK: Channel extraction & histogram
def get_channels(image, color_space, rgb_source: bool = True):
    """Get all channels from a color space

    Args:
        image (np.ndarray): Source RGB image
        color_space (str): color space
        rgb_source (bool): True if source is RGB false if BGR, defaults to True

    Raises:
        NotImplementedError: Unknown color space

    Returns:
        tuple: channels
    """
    if color_space.lower() == "rgb":
        return cv2.split(image)
    elif color_space.lower() == "hsv":
        return cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    elif color_space.lower() == "yiq":
        return [
            ((c - np.min(c)) / (np.max(c) - np.min(c)) * 255).astype(np.uint8)
            for c in cv2.split(np.array(color.rgb2yiq(to_pil(image))))
        ]
    elif color_space.lower() == "lab":
        return cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2LAB))
    elif color_space.lower() == "yuv":
        return cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2YUV))
    elif color_space.lower() == "ycrcb":
        return cv2.split(cv2.cvtColor(image, cv2.COLOR_YCrCb))
    else:
        raise NotImplementedError(f"Unknown color space {color_space}")


def get_channel(image: np.ndarray, color_space: str, channel: str) -> np.ndarray:
    """Extract channel from image

    Args:
        image (np.ndarray): Source image
        color_space (str): Color space
        channel (str): channel

    Raises:
        NotImplementedError: Checks that channel and color space are supported

    Returns:
        np.ndarray: Channel
    """
    channels = get_channels(image=image, color_space=color_space)
    if channel.lower() in ["r", "h", "y", "l"]:
        return channels[0]
    if channel.lower() in ["g", "s", "i", "a", "u", "cr"]:
        return channels[1]
    if channel.lower() in ["b", "v", "q", "b", "cb"]:
        return channels[2]
    else:
        raise NotImplementedError(
            f"Unknown combination color space {color_space}, channel {channel}"
        )


def equalize_hist(image, color_space):
    """Equalizes the histogram of the luminance channel in a specified color space

    Args:
        image (np.ndarray): Source image
        color_space (str): Color space for equalization ("hsv", "lab", "yuv", "ycrcb")

    Returns:
        np.ndarray: Image with equalized luminance channel in BGR format
    """
    assert color_space in ["hsv", "lab", "yuv", "ycrcb"]
    if color_space == "hsv":
        # Equalize the Value channel in HSV
        h, s, v = get_channels(image=image, color_space=color_space)
        return cv2.cvtColor(cv2.merge([h, s, cv2.equalizeHist(v)]), cv2.COLOR_HSV2BGR)
    else:
        # Equalize the Luminance channel in other spaces
        l, c1, c2 = get_channels(image=image, color_space=color_space)
        return cv2.cvtColor(
            cv2.merge([cv2.equalizeHist(l), c1, c2]),
            (
                cv2.COLOR_LAB2BGR
                if color_space == "lab"
                else cv2.COLOR_YUV2BGR if color_space == "yuv" else cv2.COLOR_YCrCb2BGR
            ),
        )


# MARK: Image merging
def merge_images(
    image_list: list,
    merge_mode: Literal[
        ImageMergeMode.MIN,
        ImageMergeMode.MAX,
        ImageMergeMode.MEDIAN,
        ImageMergeMode.AVG,
    ],
):
    """Merges a list of images using a specified aggregation mode

    Args:
        image_list (list): List of images (np.ndarray) to merge
        merge_mode (Literal): The aggregation mode (MIN, MAX, MEDIAN, AVG)

    Returns:
        np.ndarray: Merged image
    """
    if len(image_list) == 1:
        result = image_list[0]
    else:
        match merge_mode:
            case ImageMergeMode.MIN:
                result = np.minimum(image_list[0], image_list[1])
                if len(image_list) == 2:
                    return result
                for img in image_list[2:]:
                    result = np.minimum(img, result)
            case ImageMergeMode.MAX:
                result = np.maximum(image_list[0], image_list[1])
                if len(image_list) == 2:
                    return result
                for img in image_list[2:]:
                    result = np.maximum(img, result)
            case ImageMergeMode.AVG:
                result = np.mean(image_list, axis=0).astype(np.uint8)
            case ImageMergeMode.MEDIAN:
                result = np.median(image_list, axis=0).astype(np.uint8)
            case _:
                raise NotImplementedError(f"Unknown mode '{merge_mode}")

    return result


def merge_images_channels(image_list: list, color_space: str, merge_modes: list):
    """Merges multiple images by applying specific merge modes to each channel of a chosen color space

    Args:
        image_list (list): List of images to merge
        color_space (str): Target color space
        merge_modes (list): List of merge modes, one for each channel of the color space

    Returns:
        np.ndarray: Merged image converted back to RGB
    """
    result = cv2.merge(
        [
            merge_images(
                image_list=[
                    get_channel(image=image, color_space=color_space, channel=channel)
                    for image in image_list
                ],
                merge_mode=method,
            )
            for channel, method in zip(COLOR_SPACES[color_space], merge_modes)
        ]
    )
    if color_space == "rgb":
        pass
    elif color_space == "hsv":
        result = cv2.cvtColor(result, cv2.COLOR_HSV2RGB)
    elif color_space == "yiq":
        raise NotImplementedError("Non conversion available for YIQ")
    elif color_space == "lab":
        result = cv2.cvtColor(result, cv2.COLOR_LAB2RGB)
    elif color_space == "yuv":
        result = cv2.cvtColor(result, cv2.COLOR_YUV2RGB)
    elif color_space == "ycrcb":
        result = cv2.cvtColor(result, cv2.COLOR_YCrCb2RGB)

    return result


# MARK: Colour mapping helpers
def scaled_rgb(mag, color_min, color_max) -> tuple:
    """Return a tuple of integers, as used in AWT/Java plots

    Args:
        mag (int): Value to map to a color.
        color_min (int): Minimum value (mapped to blue).
        color_max (int): Maximum value (mapped to yellow).

    Returns:
        tuple: RGB tuple of ints in the range 0-255.
    """
    import math

    try:
        x = float(mag - color_min) / (color_max - color_min)
    except ZeroDivisionError:
        x = 0.5  # color_max == color_min
    blue = min((max((4 * (0.75 - x), 0.0)), 1.0))
    red = min((max((4 * (x - 0.25), 0.0)), 1.0))
    green = min((max((4 * math.fabs(x - 0.5) - 1.0), 0.0)), 1.0)
    return int(red * 255), int(green * 255), int(blue * 255)


def build_color_steps(step_count: int) -> list:
    """Build a list of step_count different colors, from blue to yellow

    Args:
        step_count (int): Number of colors in the list.

    Returns:
        list: List of RGB tuples (see scaled_rgb).
    """
    if step_count <= 1:
        return [(255, 0, 255)]
    else:
        return [
            scaled_rgb(mag=i, color_min=0, color_max=step_count)
            for i in range(step_count)
        ]


def replace_color(image, old_color: tuple, new_color: tuple):
    """Replace every pixel of a colour with another.

    Args:
        image (np.ndarray): Source image (modified in place).
        old_color (tuple): Colour to replace, matched exactly on every channel.
        new_color (tuple): Colour to substitute.

    Returns:
        np.ndarray: The image with the colour replaced.
    """
    image[np.all(image == old_color, axis=-1)] = new_color
    return image

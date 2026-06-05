from pathlib import Path
from typing import Literal

import albumentations as A

import numpy as np
from skimage import color
import cv2
from PIL import Image
from skimage.transform import hough_circle, hough_circle_peaks

from src.consts import ImageMergeMode, COLOR_SPACES
from src.tools import Rectangle


def load_image(image_path: Path, rgb: bool = True) -> np.ndarray:
    try:
        image = cv2.imread(str(image_path))
        if rgb is True:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image
    except Exception as e:
        print(image_path)
        print(f"Failed load image: {str(e)}")
        return None


def to_pil(image, size: tuple = None) -> Image:
    """Converts image from OpenCV (RGB) format to Pillow format

    Args:
        image (nd.array): Source RGB image
        size (tuple, optional): Resize values. Defaults to None.

    Returns:
        Image: Pillow image
    """
    if image is None:
        return None
    ret = Image.fromarray(image)
    if size is not None:
        ret = ret.resize(size=size, resample=Image.Resampling.LANCZOS)
    return ret


def to_cv(image, size: tuple = None):
    if size is not None:
        image = image.resize(size=size, resample=Image.Resampling.LANCZOS)
    return np.array(image)


def crop_image(image, crop_data: Rectangle = Rectangle()):
    height, width, _ = image.shape
    return image[
        crop_data.top : (
            crop_data.bottom if crop_data.bottom > 0 else height + crop_data.bottom
        ),
        crop_data.left : (
            crop_data.right if crop_data.right > 0 else width + crop_data.right
        ),
    ]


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
        return cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb))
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


def merge_images(
    image_list: list,
    merge_mode: Literal[
        ImageMergeMode.MIN,
        ImageMergeMode.MAX,
        ImageMergeMode.MEDIAN,
        ImageMergeMode.AVG,
    ],
):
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


def merge_images_channels(image_list: list, color_space: list, merge_modes: list):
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


def canny(
    image, color_space, channel, min_thresholf=100, max_threshold=200, aperture=3
):
    return cv2.Canny(
        cv2.normalize(
            get_channel(image=image, color_space=color_space, channel=channel),
            None,
            alpha=0,
            beta=200,
            norm_type=cv2.NORM_MINMAX,
        ),
        min_thresholf,
        max_threshold,
        None,
        aperture,
    )


def find_circles(edges, radii, max_circles: int = 3):
    accus, xs, ys, raddi = hough_circle_peaks(
        hough_circle(edges, radii),
        radii,
        total_num_peaks=max_circles,
        min_xdistance=round(radii.max() * 1.8),
        min_ydistance=round(radii.max() * 1.8),
    )
    return [[a, x, y, r] for a, x, y, r in zip(accus, xs, ys, raddi)]


def filter_circles(circles, img_width, img_height):
    accepted, discarded_position, discarded_accu = [], [], []
    for accu, cx, cy, r in circles:
        if cx + r > img_width or cx - r < 0 or cy + r > img_height or cy - r < 0:
            discarded_position.append([accu, cx, cy, r])
        elif accu < 0.15:
            discarded_accu.append([accu, cx, cy, r])
        else:
            accepted.append([accu, cx, cy, r])
    return {
        "accepted": accepted,
        "discarded_position": discarded_position,
        "discarded_accu": discarded_accu,
    }


def get_circles(
    image,
    color_space: str = "hsv",
    channel: str = "s",
    min_threshold=100,
    max_threshold=200,
    aperture=3,
    max_circles=3,
    resize_factor=4,
    normalize: bool = True,
    median_blur=7,
    radii_data: tuple = (450, 550, 20),
):
    im_width = image.shape[1] // resize_factor
    im_height = image.shape[0] // resize_factor
    image = cv2.resize(image, (im_width, im_height))
    if normalize is True:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
    if median_blur > 1:
        image = cv2.medianBlur(image, ksize=median_blur)
    edges = canny(
        image=image,
        color_space=color_space,
        channel=channel,
        min_thresholf=min_threshold,
        max_threshold=max_threshold,
        aperture=aperture,
    )
    circles = filter_circles(
        find_circles(
            edges=edges,
            radii=np.arange(
                radii_data[0] // resize_factor,
                radii_data[1] // resize_factor,
                radii_data[2] // resize_factor,
            ),
            max_circles=max_circles,
        ),
        img_width=im_width,
        img_height=im_height,
    )
    return {
        k: [
            [a, x * resize_factor, y * resize_factor, r * resize_factor]
            for a, x, y, r in v
        ]
        for k, v in circles.items()
    } | {"edges": edges}


def resize_with_padding(
    image: np.ndarray,
    max_size: int,
    out_width: int | None = None,
    out_height: int | None = None,
    interpolation: int = cv2.INTER_CUBIC,
) -> np.ndarray:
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


def hconcat_resize_min(
    im_list: list, interpolation: int = cv2.INTER_CUBIC, height: int | None = None
) -> np.ndarray:
    """Horizontally concatenate a list of images

    Args:
        im_list (list): List of images in OpenCV format
        interpolation (int, optional): Interpolation method. Defaults to cv2.INTER_CUBIC.
        height (int | None, optional): Output image height. Defaults to None.

    Returns:
        np.ndarray: Concatenated image
    """
    h_min = min(im.shape[0] for im in im_list) if height is None else height
    im_list_resize = [
        resize_with_padding(
            image=im if len(im.shape) == 3 else cv2.merge([im, im, im]),
            max_size=h_min,
            out_width=int(im.shape[1] * h_min / im.shape[0]),
            out_height=h_min,
            interpolation=interpolation,
        )
        for im in im_list
    ]
    return cv2.hconcat(im_list_resize)


def vconcat_resize_min(
    im_list: list, interpolation: int = cv2.INTER_CUBIC, width: int | None = None
) -> np.ndarray:
    """Vertically concatenate a list of images

    Args:
        im_list (list): List of images in OpenCV format
        interpolation (int, optional): Interpolation method. Defaults to cv2.INTER_CUBIC.
        width (int | None, optional): Output image width. Defaults to None.

    Returns:
        np.ndarray: Concatenated image
    """
    w_min = min(im.shape[1] for im in im_list) if width is None else width
    im_list_resize = [
        resize_with_padding(
            image=im if len(im.shape) == 3 else cv2.merge([im, im, im]),
            max_size=w_min,
            out_width=w_min,
            out_height=int(im.shape[0] * w_min / im.shape[1]),
            interpolation=interpolation,
        )
        for im in im_list
    ]
    return cv2.vconcat(im_list_resize)


def concat_tile_resize(
    im_list_2d: list,
    interpolation=cv2.INTER_CUBIC,
    width: int | None = None,
    height: int | None = None,
) -> np.ndarray:
    """Builds mosaic image from list of images

    Args:
        im_list_2d (list): List of images
        interpolation (int, optional): Interpolation mode. Defaults to cv2.INTER_CUBIC.
        width (int | None, optional): Mosaic width. Defaults to None.
        height (int | None, optional): Mosaic height. Defaults to None.

    Returns:
        np.ndarray: Mosaic
    """
    im_list_v = [
        hconcat_resize_min(im_list_h, interpolation=interpolation, height=height)
        for im_list_h in im_list_2d
    ]
    return vconcat_resize_min(im_list_v, interpolation=interpolation, width=width)

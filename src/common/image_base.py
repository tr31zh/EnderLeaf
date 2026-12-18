"""Base image conversions and geometry with no dependency on the ``src`` tree.

These helpers depend only on third-party libraries (``numpy``, ``cv2``,
``PIL``), so they sit at the bottom of the ``src/common/`` layering: they may
be imported by any other module, but they import nothing from ``src``.
"""

import numpy as np
import cv2
from PIL import Image, ImageOps


def to_pil(image, size: tuple = None) -> Image:
    """Converts image from OpenCV (RGB) format to Pillow format

    Args:
        image (np.ndarray): Source RGB image
        size (tuple, optional): Resize values. Defaults to None.

    Returns:
        PIL.Image: Pillow image
    """
    if image is None:
        return None
    ret = Image.fromarray(image)
    if size is not None:
        ret = ret.resize(size=size, resample=Image.Resampling.LANCZOS)
    return ret


def to_cv(image, size: tuple = None):
    """Convert a Pillow image to a numpy array, optionally resizing.

    Args:
        image (PIL.Image): Source image.
        size (tuple, optional): Target (width, height). If None, the image is
            not resized. Defaults to None.

    Returns:
        np.ndarray: The image as a numpy array.
    """
    if size is not None:
        image = image.resize(size=size, resample=Image.Resampling.LANCZOS)
    return np.array(image)


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Normalize an image to the 0-255 uint8 range.

    Args:
        image (np.ndarray): Source image of any dtype/range.

    Returns:
        np.ndarray: The image scaled to 0-255 as uint8.
    """
    return cv2.normalize(image, None, 255, 0, cv2.NORM_MINMAX, cv2.CV_8U)


def resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize an image to the given width and height.

    Args:
        image (np.ndarray): Source image.
        width (int): Target width.
        height (int): Target height.

    Returns:
        np.ndarray: The resized image.
    """
    return cv2.resize(image, (width, height))


def match_size(image: np.ndarray, dst_size_image: np.ndarray) -> np.ndarray:
    """Resize an image to the spatial size of another image.

    Args:
        image (np.ndarray): Image to resize.
        dst_size_image (np.ndarray): Image whose height/width is used as the target.

    Returns:
        np.ndarray: The image resized to dst_size_image's shape.
    """
    height, width = dst_size_image.shape[:2]
    return resize(image=image, width=width, height=height)


def safe_pil_resize(image: Image, new_width, new_height):
    """Resizes a PIL image to fit within specified dimensions while maintaining aspect ratio

    Args:
        image (PIL.Image): Source image.
        new_width (int): Target width.
        new_height (int): Target height.

    Returns:
        PIL.Image: Resized image.
    """
    return ImageOps.contain(image=image, size=(new_width, new_height))

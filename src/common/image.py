from pathlib import Path
from typing import Literal
import base64
import math
from typing import Any
from collections import defaultdict

from tqdm import tqdm
from joblib import delayed, Parallel

import numpy as np
import pandas as pd
import cv2
from PIL import Image, ImageOps

import albumentations as A


from scipy.spatial.transform import Rotation as R
from skimage import color
from skimage.transform import hough_circle, hough_circle_peaks
from skimage.feature import SIFT, match_descriptors
import skimage.feature as feature

from src.common.consts import (
    COLOR_SPACES,
    PT_DS_SEGMENTED,
    C_BLACK,
    C_CBF_RED,
    C_CBF_GREEN,
    C_CBF_BLUE,
)
from src.common.enums import ImageMergeMode, MorphOp
from src.common.utils_shape import Rectangle, Circle
from src.common.utils_file import row_to_path


def scaled_rgb(mag, color_min, color_max) -> tuple:
    """Return a tuple of integers, as used in AWT/Java plots

    Args:
        mag (int): Value to map to a color.
        color_min (int): Minimum value (mapped to blue).
        color_max (int): Maximum value (mapped to yellow).

    Returns:
        tuple: RGB tuple of ints in the range 0-255.
    """
    try:
        x = float(mag - color_min) / (color_max - color_min)
    except ZeroDivisionError:
        x = 0.5  # color_max == color_min
    blue = min((max((4 * (0.75 - x), 0.0)), 1.0))
    red = min((max((4 * (x - 0.25), 0.0)), 1.0))
    green = min((max((4 * math.fabs(x - 0.5) - 1.0, 0.0)), 1.0))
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


def load_image(
    image_path: Path, rgb: bool = True, image_size: int = None
) -> np.ndarray:
    """Loads an image from a file path, optionally converts to RGB and resizes

    Args:
        image_path (Path): Path to the image file
        rgb (bool, optional): If True, converts BGR to RGB. Defaults to True.
        image_size (int, optional): If provided, resizes image to (image_size, image_size). Defaults to None.

    Returns:
        np.ndarray: Loaded image or None if failure occurs
    """
    image = cv2.imread(str(image_path))
    if rgb is True:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image_size is not None:
        # Use LANCZOS4 interpolation for high-quality downsampling
        image = cv2.resize(
            image, dsize=(image_size, image_size), interpolation=cv2.INTER_LANCZOS4
        )
    return image


def load_row(
    row,
    root: Path = PT_DS_SEGMENTED,
    annotation: list | None = None,
    font_scale: float = 1,
    colour: tuple = (255, 255, 255),
):
    """Load the image for a metadata row, optionally overlaying an annotation.

    Args:
        row (pd.Series): Metadata row with exp/inoc/file_name columns.
        root (Path, optional): Root the image path is built under. Defaults to
            PT_DS_SEGMENTED.
        annotation (list, optional): Column keys whose values are drawn on the
            image as "key:value" text. Defaults to None.
        font_scale (float, optional): Font scale of the annotation text. Defaults to 1.
        colour (tuple, optional): Colour of the annotation text. Defaults to
            (255, 255, 255).

    Returns:
        np.ndarray: The loaded (and optionally annotated) image.
    """
    image = load_image(row_to_path(row, root_path=root))
    if annotation is not None:
        cv2.putText(
            image,
            ", ".join(f"{k}:{row[k]:.4f}" for k in annotation),
            (0, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            colour,
            3,
            cv2.LINE_AA,
        )
    return image


def encode_image(img, format=".jpg") -> str:
    """Encodes an OpenCV image to a base64 string for transmission

    Args:
        img (np.ndarray): Source image
        format (str, optional): Image format (e.g. ".jpg", ".png"). Defaults to ".jpg".

    Returns:
        str: Base64 encoded image string
    """
    success, encoded = cv2.imencode(format, img)
    if not success:
        raise ValueError("Image encoding failed")
    return base64.b64encode(encoded.tobytes()).decode("utf-8")


def to_mask(image: np.ndarray, mask_type: str | bool) -> np.ndarray:
    """Coerce an image into a mask of the requested kind.

    Args:
        image (np.ndarray): Source image.
        mask_type (str | bool): "False" returns the image unchanged; "True" keeps
            the first channel; "binary" returns a 0/1 mask. Anything else raises.

    Returns:
        np.ndarray: The mask.
    """
    match mask_type:
        case False:
            return image
        case True:
            return image if len(image.shape) == 2 else image[:, :, 0]
        case "binary":
            mask = image if len(image.shape) == 2 else image[:, :, 0]
            mask[mask != 0] = 1
            return mask
        case _:
            raise NotImplementedError(f"Unknown mask type {mask_type}")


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


def crop_image(image, crop_data: Rectangle = Rectangle()):
    """Crops an image based on a Rectangle object, supporting negative indices for relative cropping

    Args:
        image (np.ndarray): Source image
        crop_data (Rectangle): Rectangle defining the crop region. Defaults to an empty Rectangle.

    Returns:
        np.ndarray: Cropped image
    """
    height, width, _ = image.shape
    return image[
        crop_data.top : (
            crop_data.bottom if crop_data.bottom > 0 else height + crop_data.bottom
        ),
        crop_data.left : (
            crop_data.right if crop_data.right > 0 else width + crop_data.right
        ),
    ]


def crop_from_center(image, crop_data: Rectangle = Rectangle(400, 400, 400, 400)):
    """Crops an image centered around its middle point using the provided offsets

    Args:
        image (np.ndarray): Source image
        crop_data (Rectangle): Offsets from center. Defaults to a 400x400 center crop.

    Returns:
        np.ndarray: Centered cropped image
    """
    height, width, _ = image.shape
    cy, cx = height // 2, width // 2
    return crop_image(
        image=image,
        crop_data=Rectangle(
            top=cy - crop_data.top,
            bottom=cy + crop_data.bottom,
            left=cx - crop_data.left,
            right=cx + crop_data.right,
        ),
    )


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


def merge_images_channels(image_list: list, color_space: list, merge_modes: list):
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


def canny(
    image, color_space, channel, min_thresholf=100, max_threshold=200, aperture=3
):
    """Detects edges in a specific channel of an image using the Canny algorithm

    Args:
        image (np.ndarray): Source image
        color_space (str): Color space to analyze
        channel (str): Channel to use for edge detection
        min_thresholf (int, optional): Lower threshold for Canny. Defaults to 100.
        max_threshold (int, optional): Upper threshold for Canny. Defaults to 200.
        aperture (int, optional): Sobel operator aperture. Defaults to 3.

    Returns:
        np.ndarray: Binary edge map
    """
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
    """Finds candidate circles using the Hough Circle Transform on an edge map

    Args:
        edges (np.ndarray): Binary edge image
        radii (np.ndarray): Array of radii to search for
        max_circles (int, optional): Maximum number of circles to detect. Defaults to 3.

    Returns:
        list: List of detected circles as [accumulator, x, y, radius]
    """
    accus, xs, ys, raddi = hough_circle_peaks(
        hough_circle(edges, radii),
        radii,
        total_num_peaks=max_circles,
        min_xdistance=round(radii.max() * 1.8),
        min_ydistance=round(radii.max() * 1.8),
    )
    return [[a, x, y, r] for a, x, y, r in zip(accus, xs, ys, raddi)]


def filter_circles(circles, img_width, img_height, min_accu: float = 0.15):
    """Filters detected circles based on image boundaries and accumulator strength

    Args:
        circles (list): List of candidate circles [accu, x, y, r]
        img_width (int): Width of the image
        img_height (int): Height of the image
        min_accu (float): Minn accumulator accepted value

    Returns:
        dict: Categories of circles: "accepted", "discarded_position", "discarded_accu"
    """
    accepted, discarded_position, discarded_accu = [], [], []
    for accu, cx, cy, r in circles:
        # Check if circle is outside image boundaries
        if cx + r > img_width or cx - r < 0 or cy + r > img_height or cy - r < 0:
            discarded_position.append([accu, cx, cy, r])
        # Check if accumulator value is too low (not a strong enough circle)
        elif accu < min_accu:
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
    min_accu: float = 0.15,
):
    """Full pipeline to detect and filter circles in an image

    Args:
        image (np.ndarray): Source image
        color_space (str, optional): Color space to use. Defaults to "hsv".
        channel (str, optional): Channel to use. Defaults to "s".
        min_threshold (int, optional): Lower threshold for Canny. Defaults to 100.
        max_threshold (int, optional): Upper threshold for Canny. Defaults to 200.
        aperture (int, optional): Sobel operator aperture. Defaults to 3.
        max_circles (int, optional): Maximum number of circles to detect. Defaults to 3.
        resize_factor (int, optional): Downsample factor. Defaults to 4.
        normalize (bool, optional): Whether to normalize the image. Defaults to True.
        median_blur (int, optional): Median blur kernel size. Defaults to 7.
        radii_data (tuple, optional): (min_radius, max_radius, step). Defaults to (450, 550, 20).
        min_accu (float): Minn accumulator accepted value.

    Returns:
        dict: Detected circles (scaled back to original size) and the edge map used
    """
    # Downsample image for faster circle detection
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
        min_accu=min_accu,
    )
    # Scale coordinates back to original image size
    return {
        k: [
            [a, x * resize_factor, y * resize_factor, r * resize_factor]
            for a, x, y, r in v
        ]
        for k, v in circles.items()
    } | {"edges": edges}


def crop_best_circle(
    image,
    color_space,
    channel,
    min_threshold=100,
    max_threshold=200,
    aperture=3,
    max_circles=3,
    resize_factor=4,
    normalize: bool = True,
    median_blur=7,
    radii_data: tuple = (450, 550, 20),
    min_accu: float = 0.15,
):
    """Tries to detect circles and crop the image around the only accepted circle found

    Args:
        image (np.ndarray): Source image
        color_space (str, optional): Color space to use. Defaults to "hsv".
        channel (str, optional): Channel to use. Defaults to "s".
        min_threshold (int, optional): Lower threshold for Canny. Defaults to 100.
        max_threshold (int, optional): Upper threshold for Canny. Defaults to 200.
        aperture (int, optional): Sobel operator aperture. Defaults to 3.
        max_circles (int, optional): Maximum number of circles to detect. Defaults to 3.
        resize_factor (int, optional): Downsample factor. Defaults to 4.
        normalize (bool, optional): Whether to normalize the image. Defaults to True.
        median_blur (int, optional): Median blur kernel size. Defaults to 7.
        radii_data (tuple, optional): (min_radius, max_radius, step). Defaults to (450, 550, 20).
        min_accu (float): Minn accumulator accepted value.

    Returns:
        np.ndarray: Cropped image if exactly one circle is accepted, otherwise original image
    """
    circles = get_circles(**locals())
    if len(circles["accepted"]) == 1:
        accu, cx, cy, r = circles["accepted"][0]

        # Crop with a small padding (16px) around the circle
        return crop_image(image, Rectangle.from_circle((cx, cy, r + 16)))
    else:
        return image


def resize_with_padding(
    image: np.ndarray,
    max_size: int,
    out_width: int | None = None,
    out_height: int | None = None,
    interpolation: int = cv2.INTER_CUBIC,
) -> np.ndarray:
    """Resize an image to fit max_size and pad it to a target box.

    The image is first scaled so its longest side is max_size, then padded so
    the result is at least out_height x out_width (defaulting to max_size).

    Args:
        image (np.ndarray): Source image.
        max_size (int): Length of the longest side after the longest-max resize.
        out_width (int, optional): Minimum output width after padding. If None,
            max_size is used. Defaults to None.
        out_height (int, optional): Minimum output height after padding. If None,
            max_size is used. Defaults to None.
        interpolation (int, optional): Interpolation for the resize. Defaults to
            cv2.INTER_CUBIC.

    Returns:
        np.ndarray: The resized and padded image.
    """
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


def rotate_image(image, angle):
    """Rotates an image around its center by the given angle (degrees)

    Args:
        image (np.ndarray): Source image
        angle (float | None): Rotation angle. None or 0 results in no rotation.

    Returns:
        np.ndarray: Rotated image
    """
    if angle in [None, 0]:
        return image
    else:
        h, w = image.shape[:2]
        return cv2.warpAffine(
            image, cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0), (w, h)
        )


def find_matches(
    previous_image,
    current_image,
    previous_mask=None,
    current_mask=None,
    safe_ratio: float = 0.5,
):
    """Finds corresponding feature matches between two images using SIFT

    Args:
        previous_image (np.ndarray): First image
        current_image (np.ndarray): Second image
        previous_mask (np.ndarray, optional): Mask for first image. Defaults to None.
        current_mask (np.ndarray, optional): Mask for second image. Defaults to None.
        safe_ratio (float, optional): Ratio to filter matches by distance. Defaults to 0.5.

    Returns:
        tuple: (matches_previous, matches_current) as np.ndarray of keypoints
    """
    desc_extractor = SIFT()
    # Process previous image: mask, grayscale, and histogram equalization
    masked_previous_image = cv2.equalizeHist(
        cv2.cvtColor(
            cv2.bitwise_and(previous_image, previous_image, mask=previous_mask),
            cv2.COLOR_RGB2GRAY,
        )
    )
    desc_extractor.detect_and_extract(masked_previous_image)
    kp_previous = desc_extractor.keypoints
    desc_previous = desc_extractor.descriptors
    # Process current image: mask, grayscale, and histogram equalization
    masked_current_image = cv2.equalizeHist(
        cv2.cvtColor(
            cv2.bitwise_and(current_image, current_image, mask=current_mask),
            cv2.COLOR_RGB2GRAY,
        )
    )
    desc_extractor.detect_and_extract(masked_current_image)
    kp_current = desc_extractor.keypoints
    desc_current = desc_extractor.descriptors
    # Find and filter matches based on cross-check and distance ratio
    matches = match_descriptors(
        desc_previous, desc_current, max_ratio=0.8, cross_check=True
    )
    matches_previous = kp_previous[matches[:, 0]]
    matches_current = kp_current[matches[:, 1]]
    distances = np.array(
        [np.linalg.norm(p1 - p2) for p1, p2 in zip(matches_previous, matches_current)]
    )
    median_dist = np.median(distances)
    if median_dist == 0:
        median_dist = np.median(np.unique(distances))
    matches_filter = (distances <= median_dist / safe_ratio) & (
        distances >= median_dist * safe_ratio
    )
    matches_previous = matches_previous[matches_filter]
    matches_current = matches_current[matches_filter]

    return matches_previous, matches_current


def find_rotation_anlge(
    previous_image,
    current_image,
    previous_mask=None,
    current_mask=None,
    safe_ratio: float = 0.5,
):
    """Estimates the rotation angle between two images using feature match alignment

    Args:
        previous_image (np.ndarray): First image
        current_image (np.ndarray): Second image
        previous_mask (np.ndarray, optional): Mask for first image. Defaults to None.
        current_mask (np.ndarray, optional): Mask for second image. Defaults to None.
        safe_ratio (float, optional): Ratio to filter matches by distance. Defaults to 0.5.

    Returns:
        float: Estimated rotation angle in degrees
    """
    matches_previous, matches_current = find_matches(
        previous_image=previous_image,
        previous_mask=previous_mask,
        current_image=current_image,
        current_mask=current_mask,
        safe_ratio=safe_ratio,
    )
    # Align vectors to find the rotation matrix
    rot, *_ = R.align_vectors(
        np.pad(
            matches_previous - matches_previous.mean(axis=0),
            pad_width=[0, 1],
            mode="constant",
        ),
        np.pad(
            matches_current - matches_current.mean(axis=0),
            pad_width=[0, 1],
            mode="constant",
        ),
        return_sensitivity=True,
    )
    return rot.as_euler("zyx", degrees=True)[0]


def match_previous_rotation(
    previous_image,
    current_image,
    previous_mask=None,
    current_mask=None,
    safe_ratio: float = 0.5,
):
    """Aligns the current image rotation to match the previous image's orientation

    Args:
        previous_image (np.ndarray): First image
        current_image (np.ndarray): Second image
        previous_mask (np.ndarray, optional): Mask for first image. Defaults to None.
        current_mask (np.ndarray, optional): Mask for second image. Defaults to None.
        safe_ratio (float, optional): Ratio to filter matches by distance. Defaults to 0.5.

    Returns:
        np.ndarray: Rotated current image aligned to previous image
    """
    angle = find_rotation_anlge(
        previous_image=previous_image,
        previous_mask=previous_mask,
        current_image=current_image,
        current_mask=current_mask,
        safe_ratio=safe_ratio,
    )
    return rotate_image(current_image, angle=angle)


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
    row_count: int | None = None,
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
    if row_count is not None:
        im_list_2d = np.array_split(im_list_2d, row_count)
    im_list_v = [
        hconcat_resize_min(im_list_h, interpolation=interpolation, height=height)
        for im_list_h in im_list_2d
    ]
    return vconcat_resize_min(im_list_v, interpolation=interpolation, width=width)


def get_external_contours(mask: np.ndarray) -> list:
    """Get the mask's exterior contours

    Args:
        mask (np.ndarray): Source mask

    Returns:
        list: List of external contours
    """
    external_contours = []
    contours, hierarchies = cv2.findContours(
        mask, mode=cv2.RETR_TREE, method=cv2.CHAIN_APPROX_NONE
    )
    if len(contours) == 0:
        return []
    for cnt, hierarchy in zip(contours, hierarchies[0]):
        if hierarchy[-1] == -1:
            external_contours.append(cnt)
    if len(external_contours) == 0:
        return []
    external_contours.sort(key=lambda x: cv2.contourArea(x, oriented=False))
    return external_contours


def get_distance_data(hull, origin, max_dist):
    """
    Calculates distances from origin to contour barycenter,
    also returns surface data
    :param hull:
    :param origin:
    :param max_dist:
    :return: dict
    """
    m = cv2.moments(hull)
    if m["m00"] != 0:
        cx_ = int(m["m10"] / m["m00"])
        cy_ = int(m["m01"] / m["m00"])
        dist_ = math.sqrt(math.pow(cx_ - origin.x, 2) + math.pow(cy_ - origin.y, 2))
        dist_scaled_inverted = 1 - dist_ / max_dist
        res_ = dict(
            dist=dist_,
            cx=cx_,
            cy=cy_,
            dist_scaled_inverted=dist_scaled_inverted,
            area=cv2.contourArea(hull),
            scaled_area=cv2.contourArea(hull) * math.pow(dist_scaled_inverted, 2),
        )
    else:
        res_ = dict(
            dist=0,
            cx=0,
            cy=0,
            dist_scaled_inverted=0,
            area=0,
            scaled_area=0,
        )
    return res_


def filter_contours(mask) -> dict:
    """Reduce a mask to its single most central, largest contour.

    With no contours a zero mask is returned, with one the mask is returned
    unchanged, and with several the external contour that best combines area
    with closeness to the image centre is kept.

    Args:
        mask (np.ndarray): Source mask.

    Returns:
        dict: A mask holding only the selected contour (zero/unchanged/new as
            above).
    """
    contours = get_external_contours(mask)

    if len(contours) == 0:
        return np.zeros_like(mask)
    elif len(contours) == 1:
        return mask
    else:
        # Find the largest contour closer to the center of the image
        root_contour = contours[0]
        h, w = mask.shape
        roi_root = Circle(w // 2, h // 2, max(h, w) // 2)
        dist_max = roi_root.r

        max_area = 0
        for contour in contours:
            morph_dict = get_distance_data(contour, roi_root, dist_max)

            if morph_dict["scaled_area"] > max_area:
                max_area = morph_dict["scaled_area"]
                root_contour = contour

        return cv2.drawContours(np.zeros_like(mask), [root_contour], 0, 255, -1)


def draw_mask(
    image,
    mask,
    foreground_type: str | tuple = "source",
    background_type: str | tuple = "bw",
    draw_contours: bool = True,
    contours_thickness: int = 4,
):
    """Composite a mask over an image with an optional contour overlay.

    The foreground keeps the masked pixels and the background fills the rest;
    either may come from the source image or a fixed colour tuple.

    Args:
        image (np.ndarray): Source image.
        mask (np.ndarray): Mask overlaying the image.
        foreground_type (str | tuple, optional): Foreground source: "source" keeps
            the masked pixels, a 3-tuple fills them with that colour. Defaults to
            "source".
        background_type (str | tuple, optional): Background source: "bw" is a
            dimmed greyscale of the unmasked pixels, "source" keeps them, a
            3-tuple fills them with that colour. Defaults to "bw".
        draw_contours (bool, optional): Overlay the mask's contours in cycling
            colourblind-safe colours. Defaults to True.
        contours_thickness (int, optional): Thickness of the overlayed contours.
            Defaults to 4.

    Returns:
        np.ndarray: The composited image.
    """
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


def get_masked_glcm_data(
    image,
    mask,
    distances=[["d1", 0, 1], ["d10", 1, 10]],
    angles=[["a0", 0, 0], ["api4", 1, np.pi / 4]],
) -> dict:
    """Calculates Haralick grey covariant matrix features for a masked image:
        - Contrast
        - Dissimilarity
        - Homogeneity
        - Energy
        - Correlation
        - Angular Second Moment

    Args:
        row (pd.Series): Target dataframe row
        pt_images (Path): Path to images
        pt_masks (Path): Path to masks
        distances (list, optional): Distances for the Haralick features. Defaults to [["d1", 0, 1], ["d10", 1, 10]].
        angles (list, optional): Angles for the Haralick features. Defaults to [["a0", 0, 0], ["api4", 1, np.pi / 4]].

    Returns:
        dict: Haralick features
    """
    glcm = feature.graycomatrix(
        image=cv2.cvtColor(
            draw_mask(image, mask, draw_contours=False, background_type=C_BLACK),
            cv2.COLOR_BGR2GRAY,
        ),
        distances=[x[2] for x in distances],
        angles=[x[2] for x in angles],
        levels=256,
        symmetric=True,
        normed=False,
    )[1:, 1:, :, :]

    new_data = {}
    for k, v in dict(
        contrast=np.array(feature.graycoprops(glcm, "contrast")),
        dissimilarity=np.array(feature.graycoprops(glcm, "dissimilarity")),
        homogeneity=np.array(feature.graycoprops(glcm, "homogeneity")),
        energy=np.array(feature.graycoprops(glcm, "energy")),
        correlation=np.array(feature.graycoprops(glcm, "correlation")),
        asm=np.array(feature.graycoprops(glcm, "ASM")),
    ).items():
        for distance in distances:
            new_data[f"glcm_{k}_{distance[0]}"] = v[distance[1]].mean()

    return new_data


def get_masked_color_data(
    image,
    mask,
) -> dict:
    """Calculates mean and standard deviation for each channel of the masked image

    Args:
        row (pd.Series): Target dataframe row
        pt_images (Path): Path to images
        pt_masks (Path): Path to masks

    Returns:
        dict: Mean and standard deviation
    """
    new_data = {}
    for color_space, channels in COLOR_SPACES.items():
        for channel in channels:
            mean_std = cv2.meanStdDev(
                src=get_channel(
                    image=image, color_space=color_space, channel=channel
                ).flatten(),
                mask=mask.flatten(),
            )
            new_data[f"cl_{color_space}_{channel}_mean"] = mean_std[0][0][0]
            new_data[f"cl_{color_space}_{channel}_std"] = mean_std[1][0][0]
    return new_data


def object_composition(mask: Any, contours: Any, hierarchy: Any):
    """From PlantCV: Groups objects into a single object, usually done after object filtering.
    Inputs:
    contours = object list
    Returns:
    group    = grouped contours list
    mask     = image mask
    :param img: numpy array
    :param contours: list
    :param hierarchy: list
    :return group: list
    :return mask: numpy array
    """
    out_mask = np.zeros_like(mask)
    stack = np.zeros((len(contours), 1))

    for c, cnt in enumerate(contours):
        if hierarchy[0][c][2] == -1 and hierarchy[0][c][3] > -1:
            stack[c] = 0
        else:
            stack[c] = 1
    ids = np.where(stack == 1)[0]
    if len(ids) > 0:
        return np.vstack([contours[i] for i in ids]), cv2.drawContours(
            out_mask, contours, -1, 255, -1, hierarchy=hierarchy
        )
    else:
        return None, None


def prepare_analysis(mask: Any):
    """Builds objects and mask needed for analysis

    Arguments:
        img {numpy array} -- source image
        mask {numpy array} -- final mask from

    Returns:
        list -- contour objects
        numpy array -- mask
    """
    id_objects, obj_hierarchy = cv2.findContours(
        mask.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )[-2:]

    return object_composition(mask, id_objects, obj_hierarchy)


def get_morph_data(image, mask) -> dict:
    """Extracts morphology data from the masked image
        - Area
        - Bounding rectangle area
        - Shape extend
        - Perimeter
        - Convex hull area
        - Solidity
        - Minimum enclosing circle radius

    Args:
        row (pd.Series): Target dataframe row
        pt_images (Path): Path to images
        pt_masks (Path): Path to masks

    Returns:
        dict: Morphology data
    """
    new_data = {}
    obj, mask = prepare_analysis(mask)
    hull = cv2.convexHull(obj)
    area = cv2.contourArea(obj)

    *_, w, h = cv2.boundingRect(obj)
    new_data["morph_area"] = area
    new_data["morph_bounding_rect_area"] = w * h
    new_data["morph_extent"] = float(area) / w * h
    new_data["morph_perimeter"] = cv2.arcLength(obj, True)

    hull_area = cv2.contourArea(hull)
    new_data["morph_hull_area"] = hull_area
    new_data["morph_solidity"] = area / hull_area

    (cx, cy), radius = cv2.minEnclosingCircle(obj)
    new_data["morph_mec_radius"] = radius
    new_data["morph_mec_ratio"] = (
        cv2.circle(np.zeros_like(mask), (int(cx), int(cy)), int(radius), 1, -1).sum()
        / area
    )
    circle_image = Circle(cx, cy, radius).draw(np.zeros_like(mask), 255, -1)
    mask[mask != 0] = 1
    mask = mask.astype(bool)
    circle_image[circle_image != 0] = 1
    circle_image = circle_image.astype(bool)
    overlap = mask * circle_image  # Logical AND
    union = mask + circle_image  # Logical OR
    new_data["morph_iou"] = overlap.sum() / float(union.sum())
    new_data["morph_mec_ratio_solidity"] = (
        new_data["morph_mec_ratio"] - new_data["morph_solidity"]
    )

    return new_data


def get_mask(image):
    """Build a binary mask from the brightest channel of an image.

    Args:
        image (np.ndarray): Source RGB image.

    Returns:
        np.ndarray: A binary mask (0/255) of the image's non-background pixels.
    """
    r, g, b = cv2.split(image)
    mask = np.maximum(r, np.maximum(g, b))
    mask[mask != 0] = 255
    return mask


def get_image_data(
    row: pd.Series,
    distances: list = [["d1", 0, 1], ["d10", 1, 10]],
    angles: list = [["a0", 0, 0], ["api4", 1, np.pi / 4]],
    root_path: Path = PT_DS_SEGMENTED,
    flat_tree: bool = False,
) -> dict:
    """Get morphological, color, and GLCM data for the image in the selected row

    Args:
        row (pd.Series): Selected row
        pt_images (Path): Path to images
        pt_masks (Path): Path to masks
        key_column (str, optional): Row column containing the image name. Defaults to "image_name".
        distances (list, optional): List of distances for the GLCM. Defaults to [["d1", 0, 1], ["d10", 1, 10]].
        angles (list, optional): List of angles for the GLCM. Defaults to [["a0", 0, 0], ["api4", 1, np.pi / 4]].

    Returns:
        dict: Image data
    """
    try:
        image = (
            load_image(root_path.joinpath(row.file_name).with_suffix(".png"))
            if flat_tree
            else load_image(
                root_path.joinpath(row.exp, f"I{row.inoc}")
                .joinpath(row.file_name)
                .with_suffix(".png")
            )
        )
        mask = get_mask(image)
        result = (
            {"file_name": row.file_name}
            | get_morph_data(image=image, mask=mask)
            | get_masked_color_data(image=image, mask=mask)
            | get_masked_glcm_data(
                image=image, mask=mask, distances=distances, angles=angles
            )
        )
    except Exception as e:
        print(f"{row.file_name}: {str(e)}")
        return None
    else:
        return result


def embed_image_data(
    df: pd.DataFrame,
    distances: list = [["d1", 0, 1], ["d10", 1, 10]],
    angles: list = [["a0", 0, 0], ["api4", 1, np.pi / 4]],
    n_jobs: int = 10,
    parallelize: bool = True,
    root_path: Path = PT_DS_SEGMENTED,
    flat_tree: bool = False,
    progress_func=None,
) -> pd.DataFrame:
    """Extract image data from masked images in dataframe

    Args:
        df (pd.DataFrame): Source dataframe
        distances (list, optional): List of distances for the GLCM. Defaults to [["d1", 0, 1], ["d10", 1, 10]].
        angles (list, optional): List of angles for the GLCM. Defaults to [["a0", 0, 0], ["api4", 1, np.pi / 4]].
        n_jobs (int, optional): Number of jobs when using the parallelize option. Defaults to 10.
        parallelize (bool, optional): Use multiprocessing. Defaults to True.

    Returns:
        pd.DataFrame: Dataframe with embedded data
    """
    if parallelize is True:
        data = Parallel(n_jobs=n_jobs)(
            delayed(get_image_data)(row, distances, angles, root_path, flat_tree)
            for row in tqdm([r[1] for r in df.iterrows()], desc="Extracting image data")
        )
    else:
        data = []
        for i, row in df.reset_index(drop=True).iterrows():
            if progress_func is not None:
                progress_func(i, len(df))
            data.append(
                get_image_data(
                    row=row,
                    distances=distances,
                    angles=angles,
                    root_path=root_path,
                    flat_tree=flat_tree,
                )
            )
    image_data = defaultdict(list)
    for item in data:
        if not item:
            continue
        for key, value in item.items():
            image_data[key].append(value)

    return (
        pd.merge(
            left=df, right=pd.DataFrame(data=image_data), on="file_name", how="left"
        )
        .dropna(subset=["morph_area"])
        .reset_index(drop=True)
    )


# MARK: Morphologer
class Morphologer:
    def __init__(
        self,
        op: MorphOp = MorphOp.NONE,
        kernel_size: int = 3,
        proc_count: int = 1,
        kernel: int = cv2.MORPH_RECT,
    ) -> None:
        """Creates Morphologer object

        Args:
            op (MorphOp, optional): Morphology operation. Defaults to MorphOp.NONE.
            kernel_size (int, optional): Kernel size, odd values only. Defaults to 3.
            proc_count (int, optional): Number of times to perform the operation. Defaults to 1.
            kernel (int, optional): Selected kernel. Defaults to cv2.MORPH_RECT.
        """
        self.op = op
        self.kernel_size = kernel_size
        self.proc_count = proc_count
        self.kernel = kernel

    def __call__(self, mask) -> np.ndarray:
        """Perform morphology operation

        Args:
            mask (np.array): Source mask

        Raises:
            NotImplementedError: Check morphology operation is supported

        Returns:
            np.array: Processed mask
        """
        return self.process(mask=mask)

    def __repr__(self) -> str:
        """Return a compact string of the morphologer's operation."""
        return f"{self.op}|ks{self.kernel_size}|pc{self.proc_count}|k{self.kernel}"

    def to_json(self) -> dict:
        """Serialize to JSON standard

        Returns:
            dict: JSON data
        """
        return self.__dict__

    @classmethod
    def from_json(cls, d: dict):
        """Deserialize from JSON data

        Args:
            d (dict): JSON data

        Returns:
            Morphologer: morphologer object
        """
        out = cls()
        for k, v in d.items():
            setattr(out, k, v)
        return out

    def process(self, mask: np.array) -> np.array:
        """Perform morphology operation

        Args:
            mask (np.array): Source mask

        Raises:
            NotImplementedError: Check morphology operation is supported

        Returns:
            np.array: Processed mask
        """
        if self.kernel_size > 2:
            match self.op:
                case MorphOp.ERODE:
                    op = cv2.MORPH_ERODE
                case MorphOp.DILATE:
                    op = cv2.MORPH_DILATE
                case MorphOp.OPEN:
                    op = cv2.MORPH_OPEN
                case MorphOp.CLOSE:
                    op = cv2.MORPH_CLOSE
                case MorphOp.NONE:
                    return mask
                case _:
                    raise NotImplementedError(f"Unknown operator: {self.op}")

            for _ in range(self.proc_count):
                mask = cv2.morphologyEx(
                    mask,
                    op=op,
                    kernel=cv2.getStructuringElement(
                        shape=self.kernel, ksize=(self.kernel_size, self.kernel_size)
                    ),
                )
        return mask


# MARK: Thresholds
class Thresholder:
    def __init__(
        self, color_space: str = "hsv", channel: str = "h", min: int = 0, max: int = 255
    ) -> None:
        """Create thresholder object to threshold images

        Args:
            color_space (str, optional): Color space. Defaults to "hsv".
            channel (str, optional): channel. Defaults to "h".
            min (int, optional): Min allowed value. Defaults to 0.
            max (int, optional): Max allowed value. Defaults to 255.
        """
        self.color_space = color_space
        self.channel = channel
        self.min = min
        self.max = max

    def __repr__(self) -> str:
        """Return a compact string of the thresholder's settings."""
        return f"{self.color_space}|{self.channel}|{self.min}|{self.max}"

    def __str__(self) -> str:
        """Return a human-readable string of the thresholder's settings."""
        return f"{self.color_space},{self.channel}: {self.min}->{self.max}"

    def to_json(self) -> dict:
        """Serialize to JSON standard

        Returns:
            dict: JSON data
        """
        return self.__dict__

    @classmethod
    def from_json(cls, d: dict):
        """Deserialize from JSON data

        Args:
            d (dict): JSON data

        Returns:
            Thresholder: Thresholder object
        """
        out = cls()
        for k, v in d.items():
            setattr(out, k, v)
        return out

    def threshold(self, image: np.ndarray) -> np.ndarray:
        """Apply threshold to image

        Args:
            image (np.ndarray): Source image

        Returns:
            np.ndarray: Output mask
        """
        channel = get_channel(
            image=image, color_space=self.color_space, channel=self.channel
        )
        return cv2.inRange(channel, self.min, self.max)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Apply threshold to image

        Args:
            image (np.ndarray): Source image

        Returns:
            np.ndarray: Output mask
        """
        return self.threshold(image=image)


def get_external_contours(mask):
    """Return the external (top-level) contours of a mask, sorted by area.

    Args:
        mask (np.ndarray): Source mask.

    Returns:
        list: The external contours sorted ascending by area, or [] when the
            mask has no external contours.
    """
    external_contours = []
    contours, hierarchys = cv2.findContours(
        mask, mode=cv2.RETR_TREE, method=cv2.CHAIN_APPROX_NONE
    )
    if len(contours) == 0:
        return []
    for cnt, hier in zip(contours, hierarchys[0]):
        if hier[-1] == -1:
            external_contours.append(cnt)
    if len(external_contours) == 0:
        return []
    external_contours.sort(key=lambda x: cv2.contourArea(x, oriented=False))
    return external_contours


def clean_mask(mask, morphologer: Morphologer):
    """Morphologically clean a mask and keep only its largest external contour.

    Args:
        mask (np.ndarray): Source mask.
        morphologer (Morphologer): Morphology applied to the mask first.

    Returns:
        np.ndarray: The cleaned mask (the largest contour when more than one is
            present, otherwise the morphologed mask).
    """
    mask = morphologer(mask)
    contours = get_external_contours(mask)

    if len(contours) in [0, 1]:
        return mask

    cnt = sorted(contours, key=lambda x: cv2.contourArea(x), reverse=True)[0]
    return cv2.drawContours(
        np.zeros_like(mask), [cnt], contourIdx=0, color=255, thickness=-1
    )

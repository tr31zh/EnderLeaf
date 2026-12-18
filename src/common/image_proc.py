from pathlib import Path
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

from src.common.consts import COLOR_SPACES, PT_DS_SEGMENTED, C_BLACK
from src.common.enums import MorphOp
from src.common.image_color import get_channels, get_channel
from src.common.utils_shape import Rectangle, Circle
from src.common.utils_file import row_to_path
from src.common.image_draw import draw_mask, annotate_image
# Base image conversions/geometry live in image_base (no src dependency).
# Re-exported here so existing `from src.common.image_proc import ...` sites keep
# resolving.
from src.common.image_base import (
    to_pil,
    to_cv,
    to_uint8,
    resize,
    match_size,
    safe_pil_resize,
)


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
    rgb: bool = True,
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
        rgb (bool, optional): If True, converts BGR to RGB. Defaults to True.
        colour (tuple, optional): Colour of the annotation text. Defaults to
            (255, 255, 255).

    Returns:
        np.ndarray: The loaded (and optionally annotated) image.
    """
    image = load_image(row_to_path(row, root_path=root), rgb=rgb)
    if annotation is not None:
        image = annotate_image(
            image=image,
            row=row,
            columns=annotation,
            font_scale=font_scale,
            text_color=colour,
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


# get_channels / get_channel / equalize_hist now live in image_color and are
# imported at the top of this module (get_channel/get_channels are still used
# internally by canny / get_masked_color_data / Thresholder).


# to_pil / to_cv / to_uint8 / resize / match_size now live in image_base and are
# imported at the top of this module.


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


# safe_pil_resize now lives in image_base and is imported at the top of this module.

# merge_images / merge_images_channels now live in image_color and are imported
# from there where needed by consumers (image_color itself imports get_channel).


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


def get_masked_color_data(image, mask) -> dict:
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


def get_image_features(
    row: pd.Series,
    distances: list = [["d1", 0, 1], ["d10", 1, 10]],
    angles: list = [["a0", 0, 0], ["api4", 1, np.pi / 4]],
    root_path: Path = PT_DS_SEGMENTED,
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
        image = load_image(row_to_path(row, root_path=root_path))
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


def extract_image_features(
    df: pd.DataFrame,
    distances: list = [["d1", 0, 1], ["d10", 1, 10]],
    angles: list = [["a0", 0, 0], ["api4", 1, np.pi / 4]],
    n_jobs: int = 10,
    parallelize: bool = True,
    root_path: Path = PT_DS_SEGMENTED,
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
            delayed(get_image_features)(row, distances, angles, root_path)
            for row in tqdm([r[1] for r in df.iterrows()], desc="Extracting image data")
        )
    else:
        data = []
        for i, row in df.reset_index(drop=True).iterrows():
            if progress_func is not None:
                progress_func(i, len(df))
            data.append(
                get_image_features(
                    row=row, distances=distances, angles=angles, root_path=root_path
                )
            )
    image_features = defaultdict(list)
    for item in data:
        if not item:
            continue
        for key, value in item.items():
            image_features[key].append(value)

    return (
        pd.merge(
            left=df, right=pd.DataFrame(data=image_features), on="file_name", how="left"
        )
        .dropna(subset=["morph_area"])
        .reset_index(drop=True)
    )


async def async_extract_image_features(
    df: pd.DataFrame,
    distances: list = [["d1", 0, 1], ["d10", 1, 10]],
    angles: list = [["a0", 0, 0], ["api4", 1, np.pi / 4]],
    root_path: Path = PT_DS_SEGMENTED,
    progress_func=None,
) -> pd.DataFrame:
    """Extract image data from masked images in dataframe.

    This is the async version of extract_image_features

    Args:
        df (pd.DataFrame): Source dataframe
        distances (list, optional): List of distances for the GLCM. Defaults to [["d1", 0, 1], ["d10", 1, 10]].
        angles (list, optional): List of angles for the GLCM. Defaults to [["a0", 0, 0], ["api4", 1, np.pi / 4]].
        progress_func (function): Progress call back function. Defaults to None.

    Returns:
        pd.DataFrame: Dataframe with embedded data
    """
    data = []
    stop_requested = False
    for i, row in df.reset_index(drop=True).iterrows():
        if progress_func is not None:
            stop_requested = await progress_func(step=i + 1, total=len(df))
            if stop_requested:
                return None
        data.append(
            get_image_features(
                row=row, distances=distances, angles=angles, root_path=root_path
            )
        )
    image_features = defaultdict(list)
    for item in data:
        if not item:
            continue
        for key, value in item.items():
            image_features[key].append(value)

    return (
        pd.merge(
            left=df, right=pd.DataFrame(data=image_features), on="file_name", how="left"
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


# MARK: Contour smoothing
def _resample_closed_contour(points: np.ndarray, n: int) -> np.ndarray:
    """Resample a closed contour to n equally spaced points.

    The contour is walked along its arc length and re-sampled at ``n`` evenly
    spaced positions, turning an irregular vertex list into one with a uniform
    spacing. Uniform spacing is what lets a single smoothing kernel act evenly
    along the whole loop.

    Args:
        points (np.ndarray): Contour vertices as an ``N x 2`` float array; the
            first and last point need not coincide.
        n (int): Number of output points.

    Returns:
        np.ndarray: An ``n x 2`` float array of equally spaced points.
    """
    if len(points) == 0 or n < 3:
        return points.astype(np.float64, copy=True)
    dist = np.sqrt(((points - np.roll(points, 1, axis=0)) ** 2).sum(axis=1))
    cum = np.concatenate([[0.0], np.cumsum(dist)])
    total = cum[-1]
    if total == 0:
        # Degenerate (zero-length) contour: repeat the available points.
        return np.resize(points.astype(np.float64), (n, 2))
    # Close the loop so the cumulative lengths and the (x, y) samples align:
    # the final cumulative point (total) maps back to the first vertex.
    closed = np.vstack([points, points[:1]])
    target = np.linspace(0.0, total, n, endpoint=False)
    x = np.interp(target, cum, closed[:, 0])
    y = np.interp(target, cum, closed[:, 1])
    return np.column_stack((x, y))


def _smooth_closed_points(points: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth a closed contour with a periodic (circular) Gaussian.

    Smoothing the ``(x, y)`` coordinate arrays with a 1-D Gaussian kernel that
    wraps around the loop keeps the curve closed and, crucially, is
    area-preserving: on a closed loop the smoothing is zero-mean, so the
    boundary's centre and enclosed area are barely moved -- unlike a
    morphological erode/dilate, which translates the whole boundary and changes
    the disc size.

    Args:
        points (np.ndarray): An ``n x 2`` float array of contour vertices.
        sigma (float): Gaussian standard deviation, in points. Larger values
            smooth more.

    Returns:
        np.ndarray: The smoothed ``n x 2`` float array.
    """
    n = len(points)
    if n < 3 or sigma <= 0:
        return points
    # A 3-sigma window captures essentially all of the Gaussian weight.
    pad = max(1, int(np.ceil(3 * sigma)))
    kernel = np.exp(-(np.arange(-pad, pad + 1) ** 2) / (2 * sigma**2))
    kernel /= kernel.sum()
    # Wrap the loop so the Gaussian does not create a seam at the start/end.
    padded = np.concatenate([points[-pad:], points, points[:pad]])
    smoothed = np.empty_like(points)
    for c in range(2):
        # 'same' keeps the middle ``n`` samples aligned with the original points.
        smoothed[:, c] = np.convolve(padded[:, c], kernel, mode="same")[pad : pad + n]
    return smoothed


class SmoothContour:
    """Smooth a binary mask's contour boundary with minimal area change.

    The mask's external contours are resampled to a uniform arc-length spacing
    and smoothed with a periodic Gaussian, then re-filled. Because the smoothing
    acts on the closed loop and is area-preserving, it removes the blocky /
    jagged boundary (the "pixelated contours" seen at low training scales) and
    cleans the small high-frequency errors (the "small segmentation errors" at
    high scales) without shifting the disc boundary the way erode/dilate would --
    so segmentation precision is preserved.
    """

    def __init__(
        self,
        samples: int | None = None,
        sigma: float = 3.0,
        proc_count: int = 1,
        approx: float | None = None,
    ) -> None:
        """Create a contour smoother.

        Args:
            samples (int | None, optional): Number of equally spaced points to
                resample each contour to. If None, it is derived from the
                contour perimeter (one point per 4 pixels). Defaults to None.
            sigma (float, optional): Smoothing strength, the Gaussian standard
                deviation in points. Larger values smooth more. Defaults to 3.0.
            proc_count (int, optional): Number of smoothing passes, applied
                sequentially. Defaults to 1.
            approx (float | None, optional): Optional ``cv2.approxPolyDP``
                simplification, as a fraction of the contour perimeter. Drops
                residual noise vertices; ``None`` disables it. Defaults to None.
        """
        self.samples = samples
        self.sigma = sigma
        self.proc_count = proc_count
        self.approx = approx

    def __call__(self, mask: np.ndarray) -> np.ndarray:
        """Smooth the mask's contour boundaries.

        Args:
            mask (np.ndarray): Source binary mask.

        Returns:
            np.ndarray: The mask with its contour boundaries smoothed.
        """
        return self.process(mask)

    def __repr__(self) -> str:
        """Return a compact string of the smoother's settings."""
        return (
            f"SmoothContour|n{self.samples}|sig{self.sigma}|"
            f"pc{self.proc_count}|ap{self.approx}"
        )

    def to_json(self) -> dict:
        """Serialize to JSON standard.

        Returns:
            dict: JSON data.
        """
        return self.__dict__

    @classmethod
    def from_json(cls, d: dict) -> "SmoothContour":
        """Deserialize from JSON data.

        Args:
            d (dict): JSON data.

        Returns:
            SmoothContour: Smoother object.
        """
        out = cls()
        for k, v in d.items():
            setattr(out, k, v)
        return out

    def process(self, mask: np.ndarray) -> np.ndarray:
        """Smooth the mask's contour boundaries.

        External contours are optionally hole-closed, resampled, circularly
        smoothed for ``proc_count`` passes, optionally simplified, and re-filled.

        Args:
            mask (np.ndarray): Source binary mask.

        Returns:
            np.ndarray: The mask with its contour boundaries smoothed.
        """
        contours = get_external_contours(mask)
        if not contours:
            return np.zeros_like(mask)

        out = np.zeros_like(mask)
        for contour in contours:
            perim = cv2.arcLength(contour, True)
            # Uniform spacing: one resampled point per 4 px by default.
            n = self.samples if self.samples is not None else max(3, int(perim // 4))
            pts = _resample_closed_contour(contour.reshape(-1, 2).astype(np.float64), n)
            for _ in range(self.proc_count):
                pts = _smooth_closed_points(pts, self.sigma)
            # Drop residual high-frequency vertices without moving the mean curve.
            if self.approx is not None:
                pts = cv2.approxPolyDP(
                    pts.astype(np.float32), self.approx * perim, True
                )
            out = cv2.drawContours(
                out,
                [pts.astype(np.int32)],
                contourIdx=-1,
                color=255,
                thickness=-1,
            )
        return out

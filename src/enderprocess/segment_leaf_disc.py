import math

import numpy as np
import cv2

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from segment_anything import sam_model_registry, SamPredictor

from src.consts import PT_CHECKPOINTS
from src.ml_utils import get_device
from src.tools import Circle
from src.image import draw_mask, draw_seeds


def get_predictor():
    sam = sam_model_registry["vit_h"](
        checkpoint=PT_CHECKPOINTS.joinpath("sam_vit_h_4b8939.pth")
    )
    sam.to(device=get_device())

    return SamPredictor(sam)


def get_negative_prompts(size):
    b = int((size * (2**0.5 - 1)) / (4 * (2**0.5)))
    return [[b, b], [size - b, size - b], [b, size - b], [size - b, b]]


def get_positive_prompts(size, b_factor: float = 3):
    b = int((size * (2**0.5 - 1)) / (4 * (2**0.5))) * b_factor
    center = size // 2
    return [
        [center + b, center + b],
        [center - b, center + b],
        [center + b, center - b],
        [center - b, center - b],
    ]


def get_seeds(image):
    _, width = image.shape[:2]
    pos_p = get_negative_prompts(width)
    return np.array(pos_p), np.array([1 for _ in range(len(pos_p))])


def predict_image(predictor, image, multimask_output: bool = True):
    predictor.set_image(image)
    input_points, input_labels = get_seeds(image)

    masks, scores, logits = predictor.predict(
        point_coords=input_points,
        point_labels=input_labels,
        multimask_output=multimask_output,
    )
    return masks, scores, logits, np.argmax(scores)


def to_mask(mask, keep_background: bool = True):
    mask = np.where(mask.astype(int) == 0, 0, 255).astype(np.uint8)
    if keep_background is True:
        mask = 255 - mask
    return mask

def to_bool(mask, keep_background: bool = True):
    mask = np.where(mask == 0, False, True).astype(np.bool)
    if keep_background is True:
        mask = 255 - mask
    return mask


def predict_mask(
    predictor, image, keep_background: bool = True, multimask_output: bool = True
):
    masks, scores, logits, best_index = predict_image(
        predictor, image, multimask_output=multimask_output
    )
    return to_mask(masks[best_index], keep_background=keep_background)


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


def demo_prediction(image, masks, scores, logits, best_index):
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

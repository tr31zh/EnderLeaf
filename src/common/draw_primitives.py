import random
import base64

import numpy as np
import cv2
import pandas as pd

from src.common.consts import C_CBF_RED, C_CBF_GREEN, C_CBF_BLUE, C_WHITE


# MARK: Color helpers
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


# MARK: Drawing primitives
def annotate_image(
    image,
    row: pd.Series,
    columns: list | None,
    font_scale: float = 1,
    text_color: tuple = C_WHITE,
):
    """Stack a set of ``column:value`` labels down the left edge of an image.

    One label per entry in ``columns`` is written, stacked vertically below a
    fixed top margin; the value is read from ``row`` and floats are rendered
    with three decimals while every other value keeps its default string form.

    Args:
        image (np.ndarray): Image to annotate (modified in place).
        row (pd.Series): Row of values the labels are read from, indexed by
            column name.
        columns (list | None): Column names to print, in top-to-bottom order.
            If None, the image is returned unchanged.
        font_scale (float, optional): Scale of the font. Defaults to 1.
        text_color (tuple, optional): Colour of the text. Defaults to C_WHITE.

    Returns:
        np.ndarray: The annotated image.
    """
    if columns is not None:
        y_offset = 60
        font_name = cv2.FONT_HERSHEY_SIMPLEX
        font_thickness = 3
        for col in columns:
            # Floats get three decimals; any other value uses its default form.
            text = (
                f"{col}:{row[col]:.3f}"
                if pd.api.types.is_float(row[col])
                else f"{col}:{row[col]}"
            )
            cv2.putText(
                image,
                text,
                (0, y_offset),
                font_name,
                font_scale,
                text_color,
                font_thickness,
                cv2.LINE_AA,
            )
            # Drop to the next line by the height of the text just drawn.
            y_offset += cv2.getTextSize(text, font_name, font_scale, font_thickness)[0][
                1
            ]
    return image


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
    import albumentations as A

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


# MARK: Base 64
def generate_frame(
    width=1280,
    height=720,
    color: tuple | list | None = None,
    text: str | None = None,
    font_scale: float = 1,
    font_color: tuple | str = (255, 255, 255),
    font_thickness: int = 1,
) -> bytes:
    """Render a solid-colour frame, optionally stamped with centred text, as PNG.

    The frame is filled with a single colour, then optionally has ``text``
    centred on it, and is finally encoded to a base64 PNG string. Useful for
    producing placeholder or status frames without reading or writing an image
    file.

    Args:
        width (int, optional): Frame width in pixels. Defaults to 1280.
        height (int, optional): Frame height in pixels. Defaults to 720.
        color (tuple | list | None, optional): (R, G, B) fill colour. If None,
            a random colour is used. Defaults to None.
        text (str | None, optional): Text to centre on the frame. If None, no
            text is drawn. Defaults to None.
        font_scale (float, optional): Scale of the font. Defaults to 1.
        font_color (tuple | str, optional): Colour of the text, or "auto" to
            derive a contrasting colour from the background. Defaults to
            (255, 255, 255).
        font_thickness (int, optional): Thickness of the font. Defaults to 1.

    Returns:
        bytes: The frame as a base64-encoded PNG string.
    """
    # No colour requested: fall back to a random RGB fill.
    color = (
        color
        if color is not None
        else (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
    )
    frame = np.full(shape=(height, width, 3), dtype=np.uint8, fill_value=color)
    if text:
        # "auto" picks the colour complementary to the background for contrast.
        if font_color == "auto":
            font_color = [255 - c for c in color]
        font_name = cv2.FONT_HERSHEY_SIMPLEX
        textsize = cv2.getTextSize(text, font_name, font_scale, font_thickness)[0]
        # Centre the text by offsetting half of the free space on each axis.
        cv2.putText(
            frame,
            text,
            ((frame.shape[1] - textsize[0]) // 2, (frame.shape[0] + textsize[1]) // 2),
            font_name,
            font_scale,
            font_color,
            font_thickness,
            cv2.LINE_AA,
        )

    # Encode to PNG bytes, then base64 so it can be carried over the UI/socket
    # layer without a separate file.
    _, im_enc = cv2.imencode(".png", frame)
    im_b64 = base64.b64encode(im_enc)
    return im_b64.decode("utf-8")

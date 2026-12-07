import numpy as np
import pandas as pd
from pathlib import Path

import cv2

from src.common.consts import PT_NODE_PROCESSED, TIME_FORMAT, PT_NODE_VALIDATED
from src.common.enums import ExpDataPath, MorphOp, ImageMergeMethod
from src.common.utils_shape import Rectangle
from src.common.image_proc import (
    load_row,
    to_pil,
    concat_tile_resize,
    merge_images_channels,
    get_circles,
    crop_image,
    filter_contours,
    embed_image_data,
    Morphologer,
)
from src.common.draw_primitives import draw_mask, draw_circles
from src.common.utils_file import (
    read_dataframe,
    write_dataframe,
    ensure_folder,
    row_to_path,
)
from src.enderprocess.utils_exp import fix_indexing
from src.enderprocess.utils_ml import get_device


def load_plate_df(csv_file, fix_inddexing: bool = False) -> pd.DataFrame:
    """Load and normalize a plate metadata dataframe

    Strips the ``I``/``P`` prefixes from the ``inoc``/``plate`` columns and
    builds a ``plate_id`` of the form ``exp#inoc#plate#job_ts`` so that every
    image of the same plate can be grouped together.

    Args:
        csv_file (str | Path): Path to the plate metadata CSV.
        fix_inddexing (bool, optional): Whether to run ``fix_indexing`` to swap
            the raw ``row``/``col`` columns first. Defaults to False.

    Returns:
        pd.DataFrame: The normalized metadata dataframe.
    """
    df = read_dataframe(csv_file)
    if fix_inddexing:
        df = fix_indexing(df)
    df = (
        df.assign(inoc=lambda x: x.inoc.str.replace("I", ""))
        .assign(plate=lambda x: x.plate.str.replace("P", ""))
        .assign(
            plate_id=lambda x: x.exp
            + "#"
            + x.inoc
            + "#"
            + x.plate
            + "#"
            + x.job_ts.astype(str).str.replace("II", "I")
        )
    )
    return df


def get_data_path(data_type: ExpDataPath, exp: str, plate_id: str):
    """Build the processed-data output path for a given data type and plate.

    Args:
        data_type (ExpDataPath): The kind of processed data (e.g. metadata,
            images, image data).
        exp (str): Experiment name.
        plate_id (str): Plate identifier of the form ``exp#inoc#plate#job_ts``.

    Returns:
        Path: The ``.csv`` path under the processed-data root for this plate.
    """
    return (
        data_type.folder_path(root_path=PT_NODE_PROCESSED, exp_name=exp)
        .joinpath(f"{plate_id}")
        .with_suffix(".csv")
    )


def process_leaf_disc(
    df_leaf_disc,
    segmentation_model,
    debug: bool = False,
    morph_op: MorphOp = MorphOp.ERODE,
    morph_kernel_size=11,
    merge_method: ImageMergeMethod = ImageMergeMethod.RGB,
    color_space: str = "hsv",
    channel: str = "s",
    resize_factor: int = 4,
    min_accu: float = 0.10,
) -> np.ndarray | dict:
    """Process one leaf-disc's four light-cycle images into a segmented image.

    Loads the disc's images, merges them per channel, detects a single accepted
    disc circle via Hough transform, crops and segments it with the given model
    and morphological operation, and rebuilds a clean metadata dataframe for the
    disc. When no single accepted circle is found the merged image is kept as-is
    and flagged as ``discarded``.

    Args:
        df_leaf_disc (pd.DataFrame): Metadata for the four images of one disc.
        segmentation_model (DiscSegmenterNet): Segmentation model used to
            produce the disc mask.
        debug (bool, optional): Whether to also return the intermediate images.
            Defaults to False.
        morph_op (MorphOp, optional): Morphological operation applied to the
            predicted mask. Defaults to MorphOp.ERODE.
        morph_kernel_size (int, optional): Morphological kernel size. Defaults
            to 11.
        merge_method (ImageMergeMethod, optional): Channel-merge method.
            Defaults to ImageMergeMethod.RGB.
        color_space (str, optional): Color space for circle detection. Defaults
            to "hsv".
        channel (str, optional): Channel for circle detection. Defaults to "s".
        resize_factor (int, optional): Downsample factor for circle detection.
            Defaults to 4.
        min_accu (float, optional): Minimum Hough accumulator for an accepted
            circle. Defaults to 0.10.

    Returns:
        np.ndarray | dict: A dict with the segmented image and metadata, and —
            when ``debug`` is True — the intermediate images as well.
    """
    leaf_disc_images = [
        load_row(r[1], root=PT_NODE_VALIDATED) for r in df_leaf_disc.iterrows()
    ]

    merged_image = merge_images_channels(
        image_list=leaf_disc_images,
        color_space=merge_method.value[0],
        merge_modes=merge_method.value[1],
    )

    circles = get_circles(
        merged_image,
        color_space=color_space,
        channel=channel,
        resize_factor=resize_factor,
        min_accu=min_accu,
    )
    discarded = len(circles["accepted"]) != 1
    if discarded:
        cropped_image = merged_image
        mask = np.full_like(cropped_image[:, :, 0], fill_value=255, dtype=np.uint8)
        segmented_image = merged_image
    else:
        _, cx, cy, r = circles["accepted"][0]
        cropped_image = crop_image(
            image=merged_image,
            crop_data=Rectangle.from_circle((cx, cy, 512), ensure_bound=True),
        )

        mask = Morphologer(
            op=morph_op,
            kernel_size=morph_kernel_size,
            kernel=cv2.MORPH_ELLIPSE,
        )(filter_contours(segmentation_model.predict(cropped_image, binary_mode=False)))

        segmented_image = draw_mask(
            image=cropped_image,
            mask=mask,
            background_type=(0, 0, 0),
            draw_contours=False,
        )

    frist_row = df_leaf_disc.iloc[0]
    file_name = f"{frist_row.exp}#I{frist_row.inoc}#P{frist_row.plate}#{frist_row.row}#{frist_row.col}#{int(frist_row.cycle_id)}"
    df_metadata = (
        df_leaf_disc.drop(
            [
                "date_time",
                "file_name",
                "date",
                "year",
                "month",
                "day",
                "time",
                "hour",
                "minute",
                "second",
                "north",
                "east",
                "west",
                "south",
                "light_cycle",
                "center_on_leaf",
                "crop_top",
                "crop_bottom",
                "crop_left",
                "crop_right",
                "card_count",
                "file_ok",
                "leaf_id",
                "leaf_pos",
                "kind",
                "accu",
                "cx",
                "cy",
                "radius",
                "path_to_images",
            ],
            axis=1,
            errors="ignore",
        )
        .groupby(["exp", "inoc", "plate", "plate_id", "row", "col", "cycle_id"])
        .mean()
        .reset_index()
        .assign(file_name=file_name)
    )
    date_time = pd.to_datetime(df_metadata.cycle_id.astype(str), format=TIME_FORMAT)
    df_metadata.insert(6, "second", date_time.dt.second)
    df_metadata.insert(6, "minute", date_time.dt.minute)
    df_metadata.insert(6, "hour", date_time.dt.hour)
    df_metadata.insert(6, "time", date_time.dt.time)
    df_metadata.insert(6, "day", date_time.dt.day)
    df_metadata.insert(6, "month", date_time.dt.month)
    df_metadata.insert(6, "year", date_time.dt.year)
    df_metadata.insert(6, "date", date_time.dt.date)
    df_metadata.insert(6, "date_time", date_time)
    df_metadata.insert(6, "discarded", discarded)

    if debug:
        return {
            "src_images": leaf_disc_images,
            "merged_image": merged_image,
            "circles": circles,
            "cropped_image": cropped_image,
            "mask": mask,
            "segmented_image": segmented_image,
            "metadata": df_metadata,
        }
    else:
        return {"segmented_image": segmented_image, "metadata": df_metadata}


def review_leaf_disc(df, cycle_id):
    """Render a debug review tile for a single leaf disc.

    Runs ``process_leaf_disc`` in debug mode for the given cycle and lays out
    the source images, merged image, cropped image, mask, and segmented result
    in a single tiled image for visual inspection.

    Args:
        df (pd.DataFrame): Full plate metadata dataframe.
        cycle_id (int): The cycle id of the disc to review.

    Returns:
        PIL.Image: A Pillow image tiling the intermediate processing stages.
    """
    df_leaf_disc = fix_indexing(df[df.cycle_id == cycle_id])
    result = process_leaf_disc(df_leaf_disc=df_leaf_disc, debug=True)

    return (
        to_pil(
            concat_tile_resize(
                [
                    result["src_images"],
                    [
                        result["merged_image"],
                        draw_circles(result["merged_image"], result["circles"]),
                        result["cropped_image"],
                    ],
                    [
                        result["mask"],
                        draw_mask(image=result["cropped_image"], mask=result["mask"]),
                        result["segmented_image"],
                    ],
                ]
            )
        )
        if "cropped_image" in result
        else to_pil(
            concat_tile_resize(
                [
                    result["src_images"],
                    [
                        result["merged_image"],
                        draw_circles(result["merged_image"], result["circles"]),
                    ],
                ]
            )
        )
    )


def extract_plate_leaf_discs(
    df: pd.DataFrame, segmentation_model, overwrite: bool = False
) -> dict:
    """Process every leaf disc of a plate and persist the results.

    Loops over each cycle of the plate, runs ``process_leaf_disc`` on it, writes
    the segmented image to the processed-data image folder, and accumulates the
    per-disc metadata. Existing outputs are reused unless ``overwrite`` is set.
    Per-cycle exceptions are collected rather than raised.

    Args:
        df (pd.DataFrame): Plate metadata dataframe.
        segmentation_model (DiscSegmenterNet): Segmentation model.
        overwrite (bool, optional): Whether to recompute and overwrite existing
            outputs. Defaults to False.

    Returns:
        dict: ``{"metadata": pd.DataFrame, "errors": list}`` with the
            accumulated metadata and a list of ``(cycle_id, message)`` errors.
    """
    first_row = df.iloc[0]
    dst = get_data_path(
        data_type=ExpDataPath.METADATA, exp=first_row.exp, plate_id=first_row.plate_id
    )
    if dst.is_file() and not overwrite:
        return {"metadata": read_dataframe(dst), "errors": []}

    metadata = pd.DataFrame()
    errors = []
    for cycle_id in df.cycle_id.unique():
        try:
            result = process_leaf_disc(
                df[df.cycle_id == cycle_id], segmentation_model=segmentation_model
            )
            dst_file = (
                ExpDataPath.IMAGES.folder_path(
                    root_path=PT_NODE_PROCESSED, exp_name=result["metadata"].iloc[0].exp
                )
                .joinpath(result["metadata"].iloc[0].file_name)
                .with_suffix(".png")
            )
            ensure_folder(dst_file.parent)
            cv2.imwrite(
                filename=str(dst_file),
                img=cv2.cvtColor(result["segmented_image"], cv2.COLOR_RGB2BGR),
            )
        except Exception as e:
            errors.append((cycle_id, str(e)))
        else:
            metadata = pd.concat([metadata, result["metadata"]])
    ensure_folder(dst.parent)
    write_dataframe(metadata, path=dst)
    return {"metadata": metadata, "errors": errors}


def check_src_metadata(df: pd.DataFrame) -> Path:
    """Assert that the processed metadata for a plate exists on disk.

    Args:
        df (pd.DataFrame): Plate metadata dataframe.

    Returns:
        Path: The path to the plate's processed metadata CSV.

    Raises:
        AssertionError: If the metadata file does not exist.
    """
    first_row = df.iloc[0]
    src = get_data_path(
        data_type=ExpDataPath.METADATA, exp=first_row.exp, plate_id=first_row.plate_id
    )
    assert src.is_file(), f"Missing source file: '{str(src)}'"
    return src


def check_dst_needed(
    df: pd.DataFrame, edp: ExpDataPath, overwrite: bool = False
) -> pd.DataFrame | Path:
    """Resolve the destination for a processed-data output.

    Returns the existing output as a dataframe when it is present on disk and
    ``overwrite`` is False, so the caller can skip recomputation; otherwise
    returns the destination path to write to.

    Args:
        df (pd.DataFrame): Plate metadata dataframe.
        edp (ExpDataPath): The kind of processed data to resolve.
        overwrite (bool, optional): Whether to recompute existing outputs.
            Defaults to False.

    Returns:
        pd.DataFrame | Path: The existing output dataframe when it is present and
            not being overwritten, otherwise the destination path.
    """
    first_row = df.iloc[0]
    dst = get_data_path(data_type=edp, exp=first_row.exp, plate_id=first_row.plate_id)
    return read_dataframe(dst) if dst.is_file() and not overwrite else dst


def embed_plate_image_data(df: pd.DataFrame, overwrite: bool = False) -> pd.DataFrame:
    """Compute and persist image-embedding features for a plate's discs.

    Extracts latent image features for each processed disc image and writes them
    to the processed-data image-data path, reusing existing output unless
    ``overwrite`` is set.

    Args:
        df (pd.DataFrame): Plate metadata dataframe.
        overwrite (bool, optional): Whether to recompute existing outputs.
            Defaults to False.

    Returns:
        pd.DataFrame: The image-embedding dataframe (existing when present,
            otherwise the freshly written one).
    """
    check_src_metadata(df=df)
    if isinstance(
        dst := check_dst_needed(df, ExpDataPath.IMAGE_DATA, overwrite), pd.DataFrame
    ):
        return dst
    ensure_folder(dst.parent)
    return write_dataframe(
        df=embed_image_data(
            df[["exp", "file_name"]],
            n_jobs=10,
            root_path=PT_NODE_PROCESSED,
            parallelize=False,
        ),
        path=dst,
    )


def embed_plate_model_data(
    df: pd.DataFrame, oiv_model, add_latent_space: bool = True, overwrite: bool = False
) -> pd.DataFrame:
    """Compute and persist model predictions for a plate's discs.

    Runs ``oiv_model`` over each processed disc image (optionally including the
    latent-space embedding) and writes the result to the processed-data
    predicted-data path, reusing existing output unless ``overwrite`` is set.

    Args:
        df (pd.DataFrame): Plate metadata dataframe.
        oiv_model (OivModel): Resistance model producing the predictions.
        add_latent_space (bool, optional): Whether to also embed the latent
            space via ``oiv_model.embed_data``. Defaults to True.
        overwrite (bool, optional): Whether to recompute existing outputs.
            Defaults to False.

    Returns:
        pd.DataFrame: The predicted-data dataframe (existing when present,
            otherwise the freshly written one).
    """
    check_src_metadata(df=df)
    if isinstance(
        dst := check_dst_needed(df, ExpDataPath.PREDICTED_DATA, overwrite), pd.DataFrame
    ):
        return dst
    df = df[["exp", "file_name"]].copy()
    df["image_path"] = df.apply(
        lambda x: row_to_path(x, root_path=PT_NODE_PROCESSED), axis=1
    )
    result = oiv_model.predict_data(data=df, device=get_device(), predicted_vars=[])
    if add_latent_space:
        result = oiv_model.embed_data(
            data=result, device=get_device(), predicted_vars=[]
        )
    ensure_folder(dst.parent)
    return write_dataframe(df=result.drop("image_path", axis=1), path=dst)

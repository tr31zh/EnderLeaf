from pathlib import Path

from tqdm import tqdm

import pandas as pd

import cv2
import albumentations as A

from matplotlib.figure import Figure

import panel as pn

from src.common.consts import PT_DS_SEGMENTED, PT_DS_CROPPED, COLOR_SPACES, TIME_FORMAT
from src.common.enums import ImageMergeMethod
from src.common.image_proc import (
    load_row,
    load_image,
    crop_image,
    to_pil,
    merge_images_channels,
    get_circles,
    prepare_analysis,
    filter_contours,
)
from src.common.utils_shape import Rectangle
from src.common.utils_file import ensure_folder, write_dataframe, read_dataframe
from src.enderprocess.exp_data_tools import fix_indexing
from src.enderprocess.segment_leaf_disc import get_predictor, predict_mask


def is_file_ok(path_to_images, file_name):
    """Check that an image file exists in an images folder.

    Args:
        path_to_images: The images folder.
        file_name (str): The image file name.

    Returns:
        bool: True when the file exists.
    """
    return Path(path_to_images).joinpath(file_name).is_file()


def get_metadata(src_path: str, inoc: list | None = None) -> pd.DataFrame:
    """Load and clean job-data metadata for one or more inocula.

    Args:
        src_path (str): The job_data source folder.
        inoc (list | None, optional): Inocula to keep. Defaults to None.

    Returns:
        pd.DataFrame: The cleaned, sorted metadata dataframe.
    """
    # Load data
    df = (
        pd.concat(
            [
                read_dataframe(f).assign(
                    path_to_images=Path(str(f.parent).replace("job_data", "images"))
                )
                for f in src_path.rglob("*.csv")
            ]
        )
        .sort_values(["plate", "row", "col"])
        .dropna(subset="north")
        .assign(inoc=lambda x: x.inoc.astype(str).str.replace("I", "").astype(int))
        .assign(
            plate=lambda x: x.plate.astype(str)
            .str.replace("P0", "")
            .str.replace("P", "")
            .astype(int)
        )
    )
    if inoc:
        df = df[df.inoc.astype(int).isin(inoc)]

    # Check file presence
    df["file_ok"] = df.apply(
        lambda x: is_file_ok(x.path_to_images, x.file_name), axis=1
    )
    bad_files_count = len(df[df.file_ok == False])
    if bad_files_count > 0:
        print(f"{bad_files_count} files missing")

    # Clean data
    return df[~((df.row == 1) & (df.col.isin(["A", "B", "C"])))].sort_values(
        ["exp", "inoc", "plate", "date", "row", "col"]
    )


def add_leaf_disc(
    df_leaf_disc: pd.DataFrame,
    merge_method=ImageMergeMethod.RGB,
    color_space="hsv",
    channel="s",
    resize_factor=4,
    min_accu=0.10,
    fall_back: dict = dict(
        color_space="yiq", channel="y", resize_factor=8, min_accu=0.10
    ),
    debug: bool = False,
):
    """Merge a cycle's images and crop the leaf disc.

    Args:
        df_leaf_disc (pd.DataFrame): The four rows of one leaf disc cycle.
        merge_method (ImageMergeMethod, optional): Merge method.
            Defaults to RGB.
        color_space (str, optional): Colour space for circle detection.
            Defaults to "hsv".
        channel (str, optional): Channel to use for detection. Defaults to "s".
        resize_factor (int, optional): Detection downscale factor.
            Defaults to 4.
        min_accu (float, optional): Minimum detection accuracy.
            Defaults to 0.10.
        fall_back (dict, optional): Fallback detection parameters.
            Defaults to yiq/y, resize 8.
        debug (bool, optional): Collect debug data. Defaults to False.

    Returns:
        The cropped image, mean metadata, and debug data; or an error string.
    """
    try:
        frist_row = df_leaf_disc.iloc[0]
        file_name = f"{frist_row.exp}#I{frist_row.inoc}#P{frist_row.plate}#R{frist_row.row}#C{frist_row.col}#{int(frist_row.cycle_id)}"
        image_paths = [
            Path(row[1].path_to_images).joinpath(row[1].file_name)
            for row in df_leaf_disc.iterrows()
        ]
        assert len(image_paths) == 4, f"Wrong image quantity {len(image_paths)}"
        assert (
            len(set(image_paths)) == 4
        ), f"Some rows point to the same image {len(image_paths)}"
        image_list = [load_image(image_path) for image_path in image_paths]
        debug_data = {}
        if debug is True:
            debug_data["src_images"] = image_list
        merged_image = merge_images_channels(
            image_list=image_list,
            color_space=merge_method.value[0],
            merge_modes=merge_method.value[1],
        )
        if debug is True:
            debug_data["merged_image"] = merged_image
        circles = get_circles(
            merged_image,
            color_space=color_space,
            channel=channel,
            resize_factor=resize_factor,
            min_accu=min_accu,
        )
        if len(circles["accepted"]) == 1:
            _, cx, cy, r = circles["accepted"][0]
        else:
            circles = get_circles(merged_image, **fall_back)
            if len(circles["accepted"]) == 1:
                _, cx, cy, r = circles["accepted"][0]
            else:
                return f"Failed to find main circle"
        if debug is True:
            debug_data["circles"] = circles
        cropped_image = crop_image(
            image=merged_image,
            crop_data=Rectangle.from_circle((cx, cy, 512), ensure_bound=True),
        )

        df_means = (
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
            .groupby(["exp", "inoc", "plate", "row", "col", "cycle_id"])
            .mean()
            .reset_index()
            .assign(file_name=file_name)
        )
        date_time = pd.to_datetime(df_means.cycle_id, format=TIME_FORMAT)
        df_means.insert(6, "second", date_time.dt.second)
        df_means.insert(6, "minute", date_time.dt.minute)
        df_means.insert(6, "hour", date_time.dt.hour)
        df_means.insert(6, "time", date_time.dt.time)
        df_means.insert(6, "day", date_time.dt.day)
        df_means.insert(6, "month", date_time.dt.month)
        df_means.insert(6, "year", date_time.dt.year)
        df_means.insert(6, "date", date_time.dt.date)
        df_means.insert(6, "date_time", date_time)
    except Exception as e:
        return f"Exception {str(e)}"
    else:
        return (cropped_image, df_means, debug_data)


def create_leaf_discs(
    metadata: pd.DataFrame, path_to_csv: Path, segment_images: bool = True
) -> dict:
    """Merge, crop, and segment every leaf disc cycle in the metadata.

    Args:
        metadata (pd.DataFrame): The metadata with one row per image.
        path_to_csv (Path): Output CSV for the segmented data.
        segment_images (bool, optional): Run segmentation. Defaults to True.

    Returns:
        dict: The segmented data and a dataframe of errors.
    """
    errors = {"error": [], "file_name": [], "cycle_id": [], "step": []}
    predictor = get_predictor()

    # Create output CSV file
    df_segmented_data = (
        read_dataframe(path_to_csv) if path_to_csv.is_file() is True else pd.DataFrame()
    )
    print(len(df_segmented_data))

    for cycle_id in tqdm(metadata.cycle_id.unique()):
        df_leaf_disc = metadata[metadata.cycle_id == cycle_id]
        frist_row = df_leaf_disc.iloc[0]
        file_name = f"{frist_row.exp}#I{frist_row.inoc}#P{frist_row.plate}#R{frist_row.row}#C{frist_row.col}#{int(frist_row.cycle_id)}"
        segmented_target_folder = PT_DS_SEGMENTED.joinpath(
            frist_row.exp, f"I{frist_row.inoc}"
        )
        segmented_file_full_path = segmented_target_folder.joinpath(
            file_name
        ).with_suffix(".png")
        cropped_target_folder = PT_DS_CROPPED.joinpath(
            frist_row.exp, f"I{frist_row.inoc}"
        )
        cropped_file_full_path = cropped_target_folder.joinpath(file_name).with_suffix(
            ".png"
        )
        if (
            "file_name" in df_segmented_data
            and file_name in df_segmented_data.file_name.values
            and segmented_file_full_path.is_file() is True
            and cropped_file_full_path.is_file() is True
        ):
            # Leaf disc has already been successfully handled
            continue

        # Merge and crop images
        try:
            result = add_leaf_disc(df_leaf_disc=df_leaf_disc)
        except Exception as e:
            errors["error"].append(str(e))
            errors["file_name"].append(file_name)
            errors["cycle_id"].append(cycle_id)
            errors["step"].append("Add leaf disc")
        if isinstance(result, tuple):
            image, data, _ = result
        else:
            errors["error"].append(result)
            errors["file_name"].append(file_name)
            errors["cycle_id"].append(cycle_id)
            errors["step"].append("Add leaf disc")
            continue

        try:
            ensure_folder(cropped_target_folder)
            cv2.imwrite(
                filename=str(cropped_file_full_path),
                img=cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            )
        except Exception as e:
            errors["error"].append(str(e))
            errors["file_name"].append(file_name)
            errors["cycle_id"].append(cycle_id)
            errors["step"].append("Copy cropped image")

        # Predict mask
        if segmented_file_full_path.is_file() is False and segment_images is True:
            try:
                mask = filter_contours(
                    predict_mask(predictor, image, multimask_output=False)
                )
                segmented_image = cv2.copyTo(image, mask)
                obj, mask = prepare_analysis(mask)
                segmented_image = crop_image(
                    segmented_image,
                    Rectangle(
                        top=obj[obj[:, :, 1].argmin()][0][1],
                        bottom=obj[obj[:, :, 1].argmax()][0][1],
                        left=obj[obj[:, :, 0].argmin()][0][0],
                        right=obj[obj[:, :, 0].argmax()][0][0],
                    ),
                )

                # Save data
                ensure_folder(segmented_target_folder)
                cv2.imwrite(
                    filename=str(segmented_file_full_path),
                    img=cv2.cvtColor(segmented_image, cv2.COLOR_RGB2BGR),
                )
            except Exception as e:
                errors["error"].append(str(e))
                errors["file_name"].append(file_name)
                errors["cycle_id"].append(cycle_id)
                errors["step"].append("Segmentation")
                continue
        df_segmented_data = pd.concat([df_segmented_data, data])
        write_dataframe(df=df_segmented_data, path=path_to_csv)

    df_errors = pd.DataFrame(errors)
    if len(df_errors) > 0:
        df_errors = (
            pd.concat(
                [df_errors, df_errors.file_name.str.split("#", expand=True)], axis=1
            )
            .rename(
                columns={
                    0: "exp",
                    1: "inoc",
                    2: "plate",
                    3: "row",
                    4: "col",
                    5: "timestamp",
                }
            )
            .assign(
                inoc=lambda x: x.inoc.str[1:],
                plate=lambda x: x.plate.str[1:],
                col=lambda x: x.col.str[1:],
                row=lambda x: x.row.str[1:],
            )
        )
        df_errors = df_errors[
            ~((df_errors.row == "1") & (df_errors.col.isin(["A", "B", "C"])))
        ]

    return {
        "segmented_data": df_segmented_data,
        "errors": df_errors,
    }


def get_inocs(df, exp):
    """List the inocula of an experiment.

    Args:
        df: The metadata dataframe.
        exp: The experiment name.

    Returns:
        list: The sorted unique inocula.
    """
    return list(df[df.exp == exp].inoc.sort_values().unique())


def get_dates(df, exp, inoc):
    """List the dates of an experiment and inoculum.

    Args:
        df: The metadata dataframe.
        exp: The experiment name.
        inoc: The inoculum.

    Returns:
        list: The sorted unique dates.
    """
    return list(df[(df.exp == exp) & (df.inoc == inoc)].date.sort_values().unique())


def get_plates(df, exp, inoc, date):
    """List the plates of an experiment, inoculum, and date.

    Args:
        df: The metadata dataframe.
        exp: The experiment name.
        inoc: The inoculum.
        date: The date.

    Returns:
        list: The sorted unique plates.
    """
    return list(
        df[(df.exp == exp) & (df.inoc == inoc) & (df.date == date)]
        .plate.sort_values()
        .unique()
    )


def draw_circles(image, circles, thickness=12):
    """Overlay accepted and discarded circles on an image.

    Args:
        image: The source image.
        circles: The circle detection result.
        thickness (int, optional): Outline thickness. Defaults to 12.

    Returns:
        np.ndarray: The image with circles drawn.
    """
    out = image.copy()
    for _, cx, cy, r in circles["accepted"]:
        out = cv2.circle(out, (cx, cy), r, (0, 0, 0), thickness=thickness)
    for _, cx, cy, r in circles["discarded_position"]:
        out = cv2.circle(out, (cx, cy), r, (255, 0, 0), thickness=thickness // 2)
    for accu, cx, cy, r in circles["discarded_accu"]:
        _ = cv2.circle(out, (cx, cy), r, (255, 0, 255), thickness=thickness // 2)
    return out


def get_leaf_disc_reviewer(
    df: pd.DataFrame,
    fix_index: bool = True,
    color_space="hsv",
    channel="s",
    resize_factor=4,
    min_accu=0.10,
) -> pn.Column:
    """Build a Panel reviewer widget for inspecting leaf discs.

    Args:
        df (pd.DataFrame): The metadata dataframe.
        fix_index (bool, optional): Swap raw ``row``/``col``. Defaults to True.
        color_space (str, optional): Detection colour space. Defaults to "hsv".
        channel (str, optional): Detection channel. Defaults to "s".
        resize_factor (int, optional): Detection downscale factor.
            Defaults to 4.
        min_accu (float, optional): Minimum detection accuracy.
            Defaults to 0.10.

    Returns:
        pn.Column: The reviewer column widget.
    """
    if fix_index is True:
        row = df.col
        col = df.row
        df = df.assign(col=col, row=row)

    sel_exp = pn.widgets.Select(
        name="Experiment", options=list(df.exp.unique()), width=150
    )
    sel_inoc = pn.widgets.Select(
        name="Inoc", options=get_inocs(df, sel_exp.value), width=150
    )
    sel_date = pn.widgets.Select(
        name="Date", options=get_dates(df, sel_exp.value, sel_inoc.value), width=150
    )
    sel_plate = pn.widgets.Select(
        name="Plate",
        options=get_plates(df, sel_exp.value, sel_inoc.value, sel_date.value),
        width=150,
    )
    sel_row = pn.widgets.Select(
        name="Row", options=list(df.row.sort_values().unique()), width=100, value="C"
    )
    sel_col = pn.widgets.Select(
        name="Col", options=list(df.col.sort_values().unique()), width=100, value=2
    )

    sel_color_space = pn.widgets.Select(
        name="Color space",
        options=list(COLOR_SPACES.keys()),
        value=color_space,
        width=100,
    )
    sel_channel = pn.widgets.Select(
        name="Channel",
        options=COLOR_SPACES[sel_color_space.value],
        value=channel,
        width=100,
    )
    ii_factor = pn.widgets.IntInput(
        name="Resize factor", start=1, end=20, step=1, value=resize_factor, width=100
    )
    fi_min_accu = pn.widgets.FloatInput(
        name="Min accumulation", start=0, end=1, step=0.01, value=min_accu
    )

    tb_cycle = pn.pane.DataFrame(sizing_mode="scale_width")
    tb_circles = pn.pane.DataFrame()
    img_cycle_id = pn.GridBox(ncols=4)

    @pn.depends(sel_color_space.param.value, watch=True)
    def on_color_space_changed(cs):
        """Update the channel options when the colour space changes.

        Args:
            cs: The selected colour space.
        """
        sel_channel.options = COLOR_SPACES[cs]
        sel_channel.value = COLOR_SPACES[cs][0]

    @pn.depends(
        *[
            w.param.value
            for w in [
                sel_exp,
                sel_inoc,
                sel_date,
                sel_plate,
                sel_row,
                sel_col,
                sel_color_space,
                sel_channel,
                fi_min_accu,
                ii_factor,
            ]
        ],
        watch=True,
    )
    def on_cycle_change(
        exp,
        inoc,
        date,
        plate,
        row,
        col,
        color_space,
        channel,
        min_accu,
        factor,
    ):
        """Rebuild the cycle preview when any selection changes.

        Args:
            exp: The selected experiment.
            inoc: The selected inoculum.
            date: The selected date.
            plate: The selected plate.
            row: The selected row.
            col: The selected column.
            color_space: The selected detection colour space.
            channel: The selected detection channel.
            min_accu: The minimum detection accuracy.
            factor: The detection resize factor.
        """
        df_ = df[
            (df.exp == exp)
            & (df.inoc == inoc)
            & (df.plate == plate)
            & (df.date == date)
            & (df.row == row)
            & (df.col == col)
        ]
        img_cycle_id.clear()
        result = add_leaf_disc(
            df_leaf_disc=df_,
            color_space=color_space,
            channel=channel,
            resize_factor=factor,
            min_accu=min_accu,
            debug=True,
        )
        if isinstance(result, str):
            img_cycle_id.append(result)
        else:
            cropped_image, df_means, debug = result
            img_cycle_id.extend(
                pn.pane.Image(to_pil(image), sizing_mode="scale_width")
                for image in debug["src_images"]
            )
            merged_image = debug["merged_image"]
            circles = debug["circles"]

            tb_circles.object = pd.concat(
                [
                    pd.DataFrame(circles[k], columns=["accu", "cx", "cy", "r"]).assign(
                        result=k
                    )
                    for k in ["accepted", "discarded_position", "discarded_accu"]
                ]
            )

            _, cx, cy, r = circles["accepted"][0]
            img_cycle_id.extend(
                pn.pane.Image(
                    to_pil(
                        crop_image(
                            image, crop_data=Rectangle.from_circle((cx, cy, 512))
                        )
                    ),
                    sizing_mode="scale_width",
                )
                for image in debug["src_images"]
            )

            img_cycle_id.append(
                pn.pane.Image(to_pil(merged_image), sizing_mode="scale_width")
            )
            img_cycle_id.append(
                pn.pane.Image(
                    to_pil(draw_circles(merged_image, circles=circles)),
                    sizing_mode="scale_width",
                )
            )
            img_cycle_id.append(
                pn.pane.Image(to_pil(cropped_image), sizing_mode="scale_width")
            )

    on_cycle_change(
        sel_exp.value,
        sel_inoc.value,
        sel_date.value,
        sel_plate.value,
        sel_row.value,
        sel_col.value,
        sel_color_space.value,
        sel_channel.value,
        fi_min_accu.value,
        ii_factor.value,
    )

    return pn.Column(
        pn.layout.FlexBox(
            sel_exp,
            sel_inoc,
            sel_date,
            sel_plate,
            sel_row,
            sel_col,
            sel_color_space,
            sel_channel,
            fi_min_accu,
            ii_factor,
        ),
        tb_cycle,
        tb_circles,
        img_cycle_id,
    )


def get_plate(
    df: pd.DataFrame,
    exp: str | None = None,
    inoc: int | None = None,
    date: str | None = None,
    plate_number: int | None = None,
    fix_index: bool = True,
):
    """Filter a metadata dataframe down to a single plate.

    Args:
        df (pd.DataFrame): The metadata dataframe.
        exp (str | None, optional): Experiment to filter by. Defaults to None.
        inoc (int | None, optional): Inoculum to filter by. Defaults to None.
        date (str | None, optional): Date to filter by. Defaults to None.
        plate_number (int | None, optional): Plate to filter by.
            Defaults to None.
        fix_index (bool, optional): Swap raw ``row``/``col``. Defaults to True.

    Returns:
        pd.DataFrame: The filtered dataframe.
    """
    if exp is not None:
        df = df[df.exp == exp]
    if inoc is not None:
        df = df[df.inoc == inoc]
    if date is not None:
        df = df[df.date == date]
    if plate_number is not None:
        df = df[df.plate == plate_number]
    if fix_index is True:
        df = fix_indexing(df)
    return df


def draw_plate(df: pd.DataFrame, kind: str, fig_size=(18, 18), font_size=12):
    """Draw a 9×9 plate grid figure from a metadata dataframe.

    Args:
        df (pd.DataFrame): The plate metadata rows.
        kind (str): "raw" or "segmented" image source.
        fig_size (tuple, optional): Figure size. Defaults to (18, 18).
        font_size (int, optional): Label font size. Defaults to 12.

    Returns:
        Figure: The plate grid figure.
    """
    fig = Figure(figsize=fig_size)
    axii = fig.subplots(nrows=9, ncols=9)
    padder = A.PadIfNeeded(min_height=1024, min_width=1024)

    for _, line in df.iterrows():
        row = line.row
        col = line.col
        if isinstance(row, str):
            row = ord(row) - 64
        if isinstance(col, str):
            col = ord(col) - 64
        row -= 1
        col -= 1
        ax = axii[row, col]
        ax.imshow(
            # cv2.rotate(
            padder(
                image=load_row(
                    row=line,
                    root=PT_DS_CROPPED if kind == "raw" else PT_DS_SEGMENTED,
                )
            )["image"]
            #     cv2.ROTATE_90_CLOCKWISE,
            # )
        )
        t = ax.text(
            0,
            0,
            f"{line.row}, {line.col}",
            ha="left",
            va="top",
            fontsize=font_size,
            color="white",
        )
        t.set_bbox(dict(facecolor="black", alpha=1, edgecolor="red"))

    for ax in axii.flat:
        ax.set_axis_off()

    fig.tight_layout()
    fig.subplots_adjust(wspace=0, hspace=0)
    return fig


def save_plates(
    df: pd.DataFrame, dst_path: Path, kind: str = "raw", fig_size=(18, 18), font_size=12
):
    """Save one plate grid figure per job timestamp.

    Args:
        df (pd.DataFrame): The metadata dataframe with a ``job_ts`` column.
        dst_path (Path): Output folder for the figures.
        kind (str, optional): "raw" or "segmented" image source.
            Defaults to "raw".
        fig_size (tuple, optional): Figure size. Defaults to (18, 18).
        font_size (int, optional): Label font size. Defaults to 12.
    """
    ensure_folder(dst_path)
    for job_ts in tqdm(df.job_ts.unique()):
        df_plate = df[df.job_ts == job_ts]
        info = df_plate.iloc[0]
        draw_plate(df_plate, kind, fig_size, font_size).savefig(
            dst_path.joinpath(
                f"{info.exp}#{info.inoc}#{info.date}#{info.plate}"
            ).with_suffix(".png")
        )


def get_plate_reviewer(df) -> pn.Column:
    """Build a Panel reviewer widget for inspecting plate grids.

    Args:
        df (pd.DataFrame): The metadata dataframe.

    Returns:
        pn.Column: The plate reviewer column widget.
    """
    sel_pv_exp = pn.widgets.Select(
        name="Experiment", options=list(df.exp.unique()), width=150
    )
    sel_pv_inoc = pn.widgets.Select(
        name="Inoc", options=get_inocs(df, sel_pv_exp.value), width=150
    )
    sel_pv_date = pn.widgets.Select(
        name="Date",
        options=get_dates(df, sel_pv_exp.value, sel_pv_inoc.value),
        width=150,
    )
    sel_pv_plate = pn.widgets.Select(
        name="Plate",
        options=get_plates(df, sel_pv_exp.value, sel_pv_inoc.value, sel_pv_date.value),
        width=150,
    )
    sel_pv_draw_mode = pn.widgets.Select(
        name="Drawing mode", options=["raw", "segmented"], width=150
    )
    plt_pv_fixed_plate = pn.pane.Matplotlib(sizing_mode="scale_width")
    ls_pv_working = pn.indicators.LoadingSpinner(
        value=True, size=40, label="Working...", color="primary"
    )

    @pn.depends(sel_pv_exp.param.value, watch=True)
    def on_exp_changed(exp):
        """Refresh the inoc, date, and plate options when the experiment changes.

        Args:
            exp: The selected experiment.
        """
        sel_pv_inoc.options = get_inocs(df, exp)
        sel_pv_date.options = get_dates(df, exp, sel_pv_inoc.value)
        sel_pv_plate.options = get_plates(df, exp, sel_pv_inoc.value, sel_pv_date.value)

    @pn.depends(sel_pv_inoc.param.value, watch=True)
    def on_inoc_changed(inoc):
        """Refresh the date and plate options when the inoculum changes.

        Args:
            inoc: The selected inoculum.
        """
        sel_pv_date.options = get_dates(df, sel_pv_exp.value, inoc)
        sel_pv_plate.options = get_plates(df, sel_pv_exp.value, inoc, sel_pv_date.value)

    @pn.depends(sel_pv_date.param.value, watch=True)
    def on_date_changed(date):
        """Refresh the plate options when the date changes.

        Args:
            date: The selected date.
        """
        sel_pv_plate.options = get_plates(df, sel_pv_exp.value, sel_pv_inoc.value, date)

    @pn.depends(sel_pv_plate.param.value, sel_pv_draw_mode.param.value, watch=True)
    def on_plate_changed(plate, draw_mode):
        """Redraw the plate grid when the plate or draw mode changes.

        Args:
            plate: The selected plate.
            draw_mode: The selected drawing mode ("raw" or "segmented").
        """
        ls_pv_working.visible = True
        try:
            plt_pv_fixed_plate.object = draw_plate(
                get_plate(
                    df=df,
                    exp=sel_pv_exp.value,
                    inoc=sel_pv_inoc.value,
                    date=sel_pv_date.value,
                    plate_number=sel_pv_plate.value,
                    fix_index=True,
                ),
                kind=draw_mode,
            )
        finally:
            ls_pv_working.visible = False

    on_plate_changed(sel_pv_plate.value, sel_pv_draw_mode.value)

    return pn.Column(
        pn.FlexBox(
            sel_pv_exp,
            sel_pv_inoc,
            sel_pv_date,
            sel_pv_plate,
            sel_pv_draw_mode,
            ls_pv_working,
        ),
        pn.Row(plt_pv_fixed_plate),
    )

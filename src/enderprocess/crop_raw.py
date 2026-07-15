from pathlib import Path

from joblib import Parallel, delayed
from tqdm import tqdm

import cv2
import pandas as pd

from src.consts import ImageMergeMethod, TIME_FORMAT, PT_DI_CROPPED
from src.file_utils import read_dataframe, write_dataframe, ensure_folder
from src.image import (
    load_image,
    crop_image,
    Rectangle,
    merge_images_channels,
    get_circles,
)


def add_leaf_disc(
    df_leaf_disc: pd.DataFrame,
    merge_method=ImageMergeMethod.RGB,
    debug: dict | None = None,
):
    try:
        frist_row = df_leaf_disc.iloc[0]
        file_name = f"{frist_row.exp}#I{frist_row.inoc}#P{frist_row.plate}#R{frist_row.row}#C{frist_row.col}#{int(frist_row.cycle_id)}"
        merged_image = merge_images_channels(
            image_list=[
                load_image(Path(row[1].path_to_images).joinpath(row[1].file_name))
                for row in df_leaf_disc.iterrows()
            ],
            color_space=merge_method.value[0],
            merge_modes=merge_method.value[1],
        )
        if debug is not None:
            debug["merged_image"] = merged_image
        circles = get_circles(
            merged_image, color_space="hsv", channel="s", resize_factor=4, min_accu=0.10
        )
        if len(circles["accepted"]) == 1:
            _, cx, cy, r = circles["accepted"][0]
        else:
            circles = get_circles(
                merged_image,
                color_space="yiq",
                channel="y",
                resize_factor=8,
                min_accu=0.10,
            )
            if len(circles["accepted"]) == 1:
                _, cx, cy, r = circles["accepted"][0]
            else:
                return f"Failed to find main circle {file_name}"
        if debug is not None:
            debug["circles"] = circles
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
        return f"Exception {str(e)} while processing {file_name}"
    else:
        return (cropped_image, df_means, debug)


def is_file_ok(path_to_images, file_name):
    return Path(path_to_images).joinpath(file_name).is_file()


def parse_images(path_to_data: Path, n_jobs: int = 10, experiments: list = []):
    df = (
        pd.concat(
            [
                read_dataframe(f).assign(
                    path_to_images=Path(str(f.parent).replace("job_data", "images"))
                )
                for f in path_to_data.rglob("*.csv")
            ]
        )
        .sort_values(["plate", "row", "col"])
        .dropna(subset="north")
    )
    if experiments:
        df = df[df.exp.isin(experiments)]
    df["card_count"] = df[["north", "east", "west", "south"]].astype(int).sum(axis=1)
    df = df[df.card_count == 1]
    df["file_ok"] = df.apply(
        lambda x: is_file_ok(x.path_to_images, x.file_name), axis=1
    )
    print(df[df.file_ok == False].shape)
    df = df[df.file_ok == True]
    df["leaf_id"] = df.plate.astype(str) + df.row.astype(str) + df.col.astype(str)
    df = df.assign(
        plate=lambda x: x.plate.astype(str)
        .str.replace("P0", "")
        .str.replace("P", "")
        .astype(int)
    ).assign(inoc=lambda x: x.inoc.astype(str).str.replace("I", "").astype(int))

    for exp in df.exp.unique():
        ensure_folder(PT_DI_CROPPED.joinpath(exp))
    path_to_csv = PT_DI_CROPPED.joinpath(f"cropped_data").with_suffix(".csv")
    df_final = (
        read_dataframe(path_to_csv) if path_to_csv.is_file() is True else pd.DataFrame()
    )
    data = Parallel(n_jobs=n_jobs)(
        delayed(add_leaf_disc)(
            df[df.cycle_id == cycle_id],
            df_final,
            PT_DI_CROPPED,
        )
        for cycle_id in tqdm(df.cycle_id.unique())
    )
    errors = [e for e in data if isinstance(e, str)]
    for e in errors:
        print(e)
    return write_dataframe(
        pd.concat([df_final] + [d for d in data if isinstance(d, pd.DataFrame)]),
        path=path_to_csv,
    )

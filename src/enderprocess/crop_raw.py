from pathlib import Path

from joblib import Parallel, delayed
from tqdm import tqdm

import cv2
import pandas as pd

from src.enderprocess.consts import TIME_FORMAT, PT_DI_CROPPED
from src.enderprocess.enums import ImageMergeMethod
from src.enderprocess.file_utils import read_dataframe, write_dataframe, ensure_folder
from src.enderprocess.image import (
    load_image,
    crop_image,
    Rectangle,
    merge_images_channels,
    get_circles,
)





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

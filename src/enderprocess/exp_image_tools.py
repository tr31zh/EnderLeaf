from pathlib import Path

import pandas as pd

from src.file_utils import read_dataframe


def is_file_ok(path_to_images, file_name):
    return Path(path_to_images).joinpath(file_name).is_file()


def get_metadata(src_path: str) -> pd.DataFrame:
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
    )

    # Check file presence
    df["file_ok"] = df.apply(
        lambda x: is_file_ok(x.path_to_images, x.file_name), axis=1
    )
    bad_files_count = len(df[df.file_ok == False])
    if bad_files_count > 0:
        print(f"{bad_files_count} files missing")

    # Clean data
    df = df.assign(
        plate=lambda x: x.plate.astype(str)
        .str.replace("P0", "")
        .str.replace("P", "")
        .astype(int)
    ).assign(inoc=lambda x: x.inoc.astype(str).str.replace("I", "").astype(int))

    return df[~((df.row == 1) & (df.col.isin(["A", "B", "C"])))].sort_values(
        ["exp", "inoc", "plate", "date", "row", "col"]
    )

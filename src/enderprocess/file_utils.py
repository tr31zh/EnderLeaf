from pathlib import Path

import pandas as pd


def ensure_folder(forced_path: Path, return_string: bool = False) -> str | Path:
    """Ensures that forced_path exists

    Args:
        forced_path (Path): Target path
        return_string (bool, optional): If true return path to folder as string if not as Path. Defaults to False.

    Returns:
        str | Path: Path to created folder
    """
    if forced_path.is_dir() is False:
        forced_path.mkdir(parents=True, exist_ok=True)
    return str(forced_path) if return_string is True else forced_path


def read_dataframe(path: Path, sep: str = ";") -> pd.DataFrame:
    """Read dataframe from disc

    Args:
        path (Path): Path to dataframe
        sep (str, optional): Separator. Defaults to ";".

    Returns:
        pd.DataFrame: Read dataframe
    """
    return pd.read_csv(filepath_or_buffer=str(path), sep=sep)


def write_dataframe(df: pd.DataFrame, path: Path, sep: str = ";") -> pd.DataFrame:
    """Write dataframe to disc

    Args:
        df (pd.DataFrame): Dataframe
        path (Path): Path
        sep (str, optional): Separator. Defaults to ";".

    Returns:
        pd.DataFrame: Written dataframe
    """
    ensure_folder(path.parent)
    df.to_csv(path_or_buf=path, sep=sep, index=False)
    return df


def row_to_path(row: pd.Series, root_path: Path) -> Path:
    exp = row.exp if "exp" in row else row.experiment
    inoc = (
        row.inoc
        if isinstance(row.inoc, str) and row.inoc.startswith("I")
        else f"I{row.inoc}"
    )
    return root_path.joinpath(exp, inoc).joinpath(row.file_name).with_suffix(".png")

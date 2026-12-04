import os
from pathlib import Path
import psutil
import stat
from collections import defaultdict

import paramiko

import pandas as pd


def ensure_folder(forced_path: Path | str, return_string: bool = False) -> str | Path:
    """Ensures that forced_path exists

    Args:
        forced_path (Path): Target path
        return_string (bool, optional): If true return path to folder as string if not as Path. Defaults to False.

    Returns:
        str | Path: Path to created folder
    """
    if isinstance(forced_path, str):
        forced_path = Path(forced_path)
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


def get_available_hd() -> float:
    """Return the free disk space in the current directory

    Returns:
        float: Available hard-disk space in gibibytes (GiB).
    """
    return psutil.disk_usage(".").free / 1024**3


def list_remote_files(sftp: paramiko.sftp_client.SFTPClient, path: str) -> list[Path]:
    """Recursively list the regular files under a remote SFTP path

    Args:
        sftp (paramiko.sftp_client.SFTPClient): Open SFTP client.
        path (str): Remote path to list.

    Returns:
        list[Path]: Paths of all regular files found under path.
    """
    result = []
    for item in sftp.listdir_attr(path):
        if stat.S_ISREG(item.st_mode):
            result.append(Path(path).joinpath(item.filename))
        elif stat.S_ISDIR(item.st_mode):
            result.extend(
                list_remote_files(
                    sftp=sftp, path=str(Path(path).joinpath(item.filename))
                )
            )
        else:
            pass
    return result


def split_file_list(files: list[Path]) -> defaultdict:
    """Group a list of files by their suffix

    Args:
        files (list[Path]): Files to group.

    Returns:
        defaultdict: Mapping of file suffix to the list of files with that suffix.
    """
    result = defaultdict(list)
    for file in files:
        result[file.suffix].append(file)
    return result


def list_remote_folders(sftp: paramiko.sftp_client.SFTPClient, path: str) -> list[Path]:
    """Recursively list the folders under a remote SFTP path

    Args:
        sftp (paramiko.sftp_client.SFTPClient): Open SFTP client.
        path (str): Remote path to list.

    Returns:
        list[Path]: Paths of all folders found under path (including path itself).
    """
    result = [Path(path)]
    for item in sftp.listdir_attr(path):
        if stat.S_ISDIR(item.st_mode):
            result.extend(
                list_remote_folders(
                    sftp=sftp, path=str(Path(path).joinpath(item.filename))
                )
            )

    return result


def fsync_dir(path: Path | str):
    """Flush a directory entry, making a create/rename inside it durable.

    Directory metadata (a new file or a rename) is not guaranteed on disk until
    the directory itself is synced. This is required so that a validated copy
    survives a power loss that happens between writing it and deleting the
    remote source.

    Args:
        path (Path | str): The directory to flush.
    """
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def validate_file_content(path: Path | str):
    """Validate that a downloaded file holds readable content of its type.

    CSV files are parsed and image files are decoded; an undecodable or
    unparseable file raises so the caller can discard it instead of promoting
    it to the validated folder.

    Args:
        path (Path | str): Path to the downloaded file to validate.

    Raises:
        ValueError: When the file cannot be decoded/parsed or its type is not
            handled.
    """
    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        read_dataframe(path)
    elif suffix in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        # Imported lazily to avoid a tools -> image import cycle at module load.
        from src.common.image_proc import load_image

        image = load_image(path)
        # A failed decode returns None rather than raising, so treat None as a
        # hard error.
        if image is None:
            raise ValueError(f"Failed to decode image '{path}'")
    else:
        raise ValueError(f"Unrecognised file type '{suffix}' for '{path}'")


def atomic_move(from_path: Path | str, to_path: Path | str):
    """Move a file to a new location and make the move durable.

    Performs an atomic rename followed by a directory sync so the destination
    path is guaranteed to exist on stable storage before the caller proceeds
    (for example, before deleting the remote source).

    Args:
        from_path (Path | str): The file to move.
        to_path (Path | str): The destination path.
    """
    os.replace(str(from_path), str(to_path))
    fsync_dir(to_path.parent)


def row_to_path(row: pd.Series, root_path: Path, enforce_parent_folder:bool=False) -> Path:
    """Build an image path from a metadata row.

    The experiment and inoculum columns are read off the row (accepting either
    exp/experiment and an inoc value with or without a leading "I"), and combined
    with the row's file_name to form root_path / <exp> / <inoc> / <file_name>.png.

    Args:
        row (pd.Series): Metadata row holding the exp/experiment, inoc, and
            file_name columns.
        root_path (Path): Root the image path is built under.
        enforce_parent_folder (bool, optional): Create the parent folder if
            missing. Defaults to False.

    Returns:
        Path: The reconstructed image path.
    """
    exp = row.exp if "exp" in row else row.experiment
    inoc = (
        row.inoc
        if isinstance(row.inoc, str) and row.inoc.startswith("I")
        else f"I{row.inoc}"
    )
    result = root_path.joinpath(exp, inoc).joinpath(row.file_name).with_suffix(".png")
    if enforce_parent_folder:
        ensure_folder(result.parent)
    return result

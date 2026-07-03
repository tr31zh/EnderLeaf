from pathlib import Path
import os
import shutil
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd

from tqdm import tqdm

from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression

from src.consts import PT_DI_CSVS

INCONSISTENT_SHEETS = PT_DI_CSVS.joinpath("inconsistent_sheets.csv")
CLEAN_MERGED = PT_DI_CSVS.joinpath("clean_merged.csv")
MILDIOU_EXTRACTED_CSVS_PATH = PT_DI_CSVS.joinpath("mildiou_extracted_csvs")
RAW_MERGED = PT_DI_CSVS.joinpath("raw_merged.csv")

ODD_NUMBERS = [1, 3, 5, 7, 9]
NEEDED_COLUMNS = ["photo", "oiv", "s", "sq", "n", "fn", "tn", "ligne", "colonne"]


def check_list_in_list(required_columns, available_columns):
    failures = []
    for rc in required_columns:
        if rc not in available_columns:
            failures.append(rc)

    return True if len(failures) == 0 else failures


def get_common_columns(csv_files):
    common_columns = set(read_dataframe(csv_files[0]).columns.to_list())
    columns_occ = {}
    for filepath in csv_files:
        cu_columns = read_dataframe(filepath).columns.to_list()
        for c in cu_columns:
            if c in columns_occ:
                columns_occ[c] += 1
            else:
                columns_occ[c] = 1
        common_columns = common_columns.intersection(set(cu_columns))

    common_columns = list(common_columns)

    for var in reversed(
        [
            "experiment",
            "sheet",
            "gen",
            "cpm",
            "plaque",
            "image_name",
            "colonne",
            "ligne",
            "oiv",
            "sporulation",
            "densite_sporulation",
            "necrose",
            "taille_necrose",
            "surface_necrosee",
        ]
    ):
        if var in common_columns:
            common_columns.remove(var)
            common_columns = [var] + common_columns

    return common_columns


def _lower_dataframe(df: pd.DataFrame):
    try:
        df.columns = (
            df.columns.str.lower()
            .str.replace(" ", "")
            .str.replace("/", "")
            .str.replace(".", "")
            # Remove accents
            .str.normalize("NFKD")
            .str.encode("ascii", errors="ignore")
            .str.decode("utf-8")
        )
        if "photo" in df:
            df = df.dropna(subset="photo")
        df = df.rename(
            columns={
                "COLONNESECT".lower(): "colonne",
                "LIGNEnum".lower(): "ligne",
                "FEUILLEINFLOR".lower(): "feuille",
                "codeplantemere": "cpm",
                "nomlocalintroduction": "gen",
            }
        )
        danger_columns = [
            "photo",
            "colonne",
            "oiv",
            "s",
            "sq",
            "n",
            "fn",
            "tn",
            "tube",
            "x",
            "y",
            "dpi",
        ]
        for c in df.columns:
            if c not in danger_columns and df[c].dtype == object:
                try:
                    df[c] = df[c].str.lower().str.replace(" ", "")
                except:
                    pass
    except Exception as e:
        return str(e)
    else:
        return df


consistency_checks_list = [
    "sporulation_oob",
    "sporulation_ds_inc",
    "densite_sporulation_oob",
    "necrose_oob",
    "necrose_sn_inc",
    "necrose_tn_inc",
    "taille_necrose_oob",
    "surface_necrosee_oob",
    "oiv_oob",
    "oiv_s_inc",
    "ligne_oob",
]


def ensure_folder(forced_path, return_string: bool = True):
    path = forced_path.parent
    if path.is_dir() is False:
        path.mkdir(parents=True, exist_ok=True)
    return str(forced_path) if return_string is True else forced_path


def read_dataframe(path, sep=";") -> pd.DataFrame:
    try:
        return pd.read_csv(filepath_or_buffer=str(path), sep=sep)
    except:
        return None


def write_dataframe(df: pd.DataFrame, path, sep=";") -> pd.DataFrame:
    df.to_csv(path_or_buf=ensure_folder(path, return_string=True), sep=sep, index=False)
    return df


def consistency_checks(df_src):
    return {
        "sporulation_oob": df_src.sporulation.isin([0, 1]),
        "sporulation_ds_inc": (
            ((df_src.sporulation == 0) & df_src.densite_sporulation.isna())
            | ((df_src.sporulation == 1) & ~df_src.densite_sporulation.isna())
        ),
        "densite_sporulation_oob": (
            df_src.densite_sporulation.isin(ODD_NUMBERS)
            | df_src.densite_sporulation.isna()
        ),
        "necrose_oob": df_src.necrose.isin([0, 1]),
        "necrose_sn_inc": (
            ((df_src.necrose == 1) & ~df_src.surface_necrosee.isna())
            | ((df_src.necrose == 0) & df_src.surface_necrosee.isna())
        ),
        "necrose_tn_inc": (
            ((df_src.necrose == 1) & ~df_src.taille_necrose.isna())
            | ((df_src.necrose == 0) & df_src.taille_necrose.isna())
        ),
        "taille_necrose_oob": (
            df_src.taille_necrose.isin(ODD_NUMBERS) | df_src.taille_necrose.isna()
        ),
        "surface_necrosee_oob": (
            df_src.surface_necrosee.isin(ODD_NUMBERS) | df_src.surface_necrosee.isna()
        ),
        "oiv_oob": df_src.oiv.isin(ODD_NUMBERS),
        "oiv_s_inc": (
            ((df_src.oiv == 9) & df_src.sporulation == 0)
            | ((df_src.oiv != 9) & df_src.sporulation == 1)
        ),
        "ligne_oob": df_src.ligne.notna(),
    }


def build_inconsistencies_dataframe(df_source):
    if INCONSISTENT_SHEETS.is_file():
        return read_dataframe(INCONSISTENT_SHEETS)
    else:
        checks = consistency_checks(df_src=df_source)
        df_inconsistent = (
            pd.concat([df_source[~v].assign(because=k) for k, v in checks.items()])[
                ["experiment", "sheet", "because"]
            ]
            .sort_values(["experiment", "sheet", "because"])
            .drop_duplicates()
            .reset_index(drop=True)
        )
        df_inconsistent = (
            df_inconsistent.assign(
                sporulation_oob=np.where(
                    df_inconsistent.because == "sporulation_oob", 1, 0
                ),
                sporulation_ds_inc=np.where(
                    df_inconsistent.because == "sporulation_ds_inc", 1, 0
                ),
                densite_sporulation_oob=np.where(
                    df_inconsistent.because == "densite_sporulation_oob", 1, 0
                ),
                necrose_oob=np.where(df_inconsistent.because == "necrose_oob", 1, 0),
                necrose_sn_inc=np.where(
                    df_inconsistent.because == "necrose_sn_inc", 1, 0
                ),
                necrose_tn_inc=np.where(
                    df_inconsistent.because == "necrose_tn_inc", 1, 0
                ),
                taille_necrose_oob=np.where(
                    df_inconsistent.because == "taille_necrose_oob", 1, 0
                ),
                surface_necrosee_oob=np.where(
                    df_inconsistent.because == "surface_necrosee_oob", 1, 0
                ),
                oiv_oob=np.where(df_inconsistent.because == "oiv_oob", 1, 0),
                oiv_s_inc=np.where(df_inconsistent.because == "oiv_s_inc", 1, 0),
                ligne_oob=np.where(df_inconsistent.because == "ligne_oob", 1, 0),
            )
            .drop(["because"], axis=1)
            .groupby(["experiment", "sheet"])
            .agg("sum")
            .reset_index(drop=False)
            .drop_duplicates()
        )

        return write_dataframe(df=df_inconsistent, path=INCONSISTENT_SHEETS)


def clean_merged_dataframe(df_source):
    if CLEAN_MERGED.is_file():
        return read_dataframe(CLEAN_MERGED)
    else:
        checks = consistency_checks(df_src=df_source)
        df_clean_merged = (
            df_source[
                (
                    checks["sporulation_oob"]
                    & checks["sporulation_ds_inc"]
                    & checks["densite_sporulation_oob"]
                    & checks["necrose_oob"]
                    & checks["necrose_sn_inc"]
                    & checks["necrose_tn_inc"]
                    & checks["taille_necrose_oob"]
                    & checks["surface_necrosee_oob"]
                    & checks["oiv_oob"]
                    & checks["oiv_s_inc"]
                    & checks["ligne_oob"]
                )
            ]
            .assign(
                colonne=lambda x: x.colonne.astype("Int64"),
                necrose=lambda x: x.necrose.astype("Int64"),
                oiv=lambda x: x.oiv.astype("Int64"),
                sporulation=lambda x: x.sporulation.astype("Int64"),
                surface_necrosee=lambda x: x.surface_necrosee.astype("Int64"),
                densite_sporulation=lambda x: x.densite_sporulation.astype("Int64"),
                taille_necrose=lambda x: x.taille_necrose.astype("Int64"),
            )
            .drop_duplicates()
        )
        return write_dataframe(df=df_clean_merged, path=CLEAN_MERGED)


def get_sheet_result(
    file,
    sheet,
    outcome,
    comment="success",
    csv_file_name=np.nan,
):
    return pd.DataFrame(
        data={
            "file_name": [file.name],
            "sheet": [sheet],
            "outcome": [outcome],
            "comment": [comment],
            "csv_file_name": [csv_file_name],
        }
    )


def handle_sheet(
    excel_file,
    sheet_name: str,
    excel_file_path,
    path_to_csvs: Path,
    overwrite: bool = False,
):
    exp_name = excel_file_path.stem
    csv_file_name = f"{exp_name}_{sheet_name}.csv"

    if path_to_csvs.joinpath(csv_file_name).is_file() is True and overwrite is False:
        return get_sheet_result(
            file=excel_file_path,
            sheet=sheet_name,
            outcome=True,
            csv_file_name=csv_file_name,
        )

    df = _lower_dataframe(df=excel_file.parse(sheet_name=sheet_name))
    if isinstance(df, str) is True:
        return get_sheet_result(
            file=excel_file_path,
            sheet=sheet_name,
            outcome=False,
            comment=df,
        )

    for tag in ["numinc", "num", "rep"]:
        if tag in df.columns.to_list():
            df = _lower_dataframe(df.iloc[:, df.columns.get_loc(tag) :])
            break
        header_loc = (
            lambda x, y: (x[x == y].dropna(axis=1, how="all").dropna(how="all"))
        )(df, tag)
        if header_loc.shape != (0, 0):
            df = _lower_dataframe(
                df=excel_file.parse(
                    sheet_name,
                    skiprows=header_loc.index.item() + 1,
                    na_values=["", "NA", "na"],
                )
            )
            break
    else:
        return get_sheet_result(
            file=excel_file_path, sheet=sheet_name, outcome=False, comment="No header"
        )
    if df is False:
        return get_sheet_result(
            file=excel_file_path,
            sheet=sheet_name,
            outcome=False,
            comment="Corrupted dataframe",
        )
    if (
        res := check_list_in_list(
            required_columns=NEEDED_COLUMNS, available_columns=df.columns.to_list()
        )
    ) is True:
        df = df.assign(exp=exp_name, sheet=sheet_name)
        if df.shape[0] > 0:
            write_dataframe(
                df=df.rename(
                    columns={
                        "exp": "experiment",
                        "sheet": "sheet",
                        "oiv": "oiv",
                        "photo": "image_name",
                        "s": "sporulation",
                        "fn": "surface_necrosee",
                        "n": "necrose",
                        "sq": "densite_sporulation",
                        "tn": "taille_necrose",
                    }
                ),
                path=path_to_csvs.joinpath(csv_file_name),
            )
            return get_sheet_result(
                file=excel_file_path,
                sheet=sheet_name,
                outcome=True,
                csv_file_name=csv_file_name,
            )
        else:
            return get_sheet_result(
                file=excel_file_path,
                sheet=sheet_name,
                outcome=False,
                comment="Corrupted dataframe, failed to retrieve photos",
            )
    else:
        return get_sheet_result(
            file=excel_file_path,
            sheet=sheet_name,
            outcome=False,
            comment=f"Missing columns: {res}",
        )


def handle_excel(file_path: Path, path_to_csvs: Path, overwrite: bool = False):
    try:
        excel_file = pd.ExcelFile(file_path)
        return pd.concat(
            [
                handle_sheet(
                    excel_file=excel_file,
                    sheet_name=sheet_name,
                    excel_file_path=file_path,
                    path_to_csvs=path_to_csvs,
                    overwrite=overwrite,
                )
                for sheet_name in excel_file.sheet_names
            ]
        )
    except Exception as e:
        return get_sheet_result(
            file=file_path,
            sheet="",
            outcome=False,
            comment=f"Failed to read: {str(e)}",
        )


def build_raw_merged(lcl_csv_files):
    if os.path.isfile(RAW_MERGED):
        return read_dataframe(RAW_MERGED)
    else:
        common_columns = get_common_columns(lcl_csv_files)
        return write_dataframe(
            df=pd.concat(
                [read_dataframe(filepath)[common_columns] for filepath in lcl_csv_files]
            ),
            path=RAW_MERGED,
        )


def sample_on_q(df: pd.DataFrame, sample_column: str, q: int, n: int) -> pd.DataFrame:
    df_ = df.copy()
    q_count = n // (q + 1)
    q_rest = (n - (q_count * q)) // 2

    smalls = df_.nsmallest(n=q_rest, columns=sample_column).assign(quantile="min")
    bigs = df_.nlargest(n=q_rest, columns=sample_column).assign(quantile="zmax")

    labels = [f"q{qn + 1}" for qn in range(q)]
    try:
        df_["quantile"] = pd.qcut(df_[sample_column], q=q, labels=labels)
        df_mids = df_.copy()
    except:
        df_mids = pd.concat(
            df_[df_[sample_column] == val].assign(quantile=f"q{val + 1}")
            for val in df_[sample_column].unique()
        )

    df_mids = df_mids[
        (df_mids.file_name.isin(smalls.file_name.unique()))
        & (df_mids.file_name.isin(bigs.file_name.unique()))
    ]

    mids = pd.DataFrame()
    for label in labels:
        cdf = df_mids[df_mids["quantile"] == label]
        mids = pd.concat([mids, cdf.sample(n=min(q_count, cdf.shape[0]))])

    smpl = pd.concat([smalls, mids, bigs])
    if smpl.shape[0] < n:
        df_mids = df_mids[df_mids.file_name.isin(smpl.file_name.unique())]
        smpl = pd.concat(
            [smpl, df_mids.sample(n=min(n - smpl.shape[0], df_mids.shape[0]))]
        ).drop_duplicates()

    return smpl


def sample_dataframe(df, sample_column, sample_count, sort_column):
    df_ = df.copy()
    if sample_column is None:
        if df_.shape[0] > sample_count:
            smpl = df_.sample(n=min(sample_count, df_.shape[0]))
        else:
            smpl = df_
    elif sample_column is not None and sample_count == df_.shape[0]:
        if "quantile" in df_:
            return df_
        else:
            smpl = df_.copy().assign(quantile=None).sort_values(sample_column)
    else:
        smpl = sample_on_q(
            df=df_,
            sample_column=sample_column,
            q=min(4, len(df_[sample_column].unique())),
            n=sample_count,
        )
        smpl = smpl.sort_values("quantile")

    if sort_column is not None and sample_column is None:
        smpl = smpl.sort_values(sort_column)

    return smpl

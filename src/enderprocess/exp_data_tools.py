from pathlib import Path
from dataclasses import dataclass

from tqdm import tqdm

import numpy as np
import pandas as pd

from src.enderprocess.consts import ODD_NUMBERS, NEEDED_COLUMNS, RENAMED_COLUMNS, METABOLITES_SHORT
from src.enderprocess.enums import MonotonicDirection
from src.enderprocess.file_utils import read_dataframe, write_dataframe
from src.enderprocess.draw import plot_rejected_hist


@dataclass
class ExperiemntData:
    extracted_csvs_data: pd.DataFrame
    csv_files: list
    df_raw_merged: pd.DataFrame
    inconsistent_rows: pd.DataFrame
    inconsistencies: pd.DataFrame
    result: pd.DataFrame

    def plot_result(self):
        return plot_rejected_hist(self.extracted_csvs_data)

    def show_inconsistencies_count(self):
        cols = [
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

        return pd.DataFrame(
            data={
                "Inconsistency type count": [
                    build_inconsistencies_dataframe(self.df_raw_merged)[col].sum()
                    for col in cols
                ]
            },
            index=cols,
        )

    def save_result(self, path: Path):
        return write_dataframe(df=self.result, path=path)


@dataclass
class ImageExpData:
    annotations: pd.DataFrame
    annotated_images: pd.DataFrame
    all_images: pd.DataFrame

    def errors(self):
        df_errors = pd.DataFrame(
            self.annotations[
                [
                    "leaf_id",
                    "gen",
                    "cpm",
                    "type",
                    "plante",
                    "souche",
                    "tube",
                    "x",
                    "validation",
                    "bloc",
                    "plvt",
                    "ordre",
                    "y",
                ]
            ]
            .drop_duplicates()
            .leaf_id.value_counts()
        )
        return self.annotations[
            self.annotations.leaf_id.isin(
                df_errors[df_errors["count"] > 1].reset_index().leaf_id
            )
        ].sort_values(["leaf_id", "sheet"])


def fix_indexing(df) -> pd.DataFrame:
    row = df.col
    col = df.row
    return df.assign(col=col, row=row)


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


def get_inconsistencies(df_source) -> pd.DataFrame:
    return pd.concat(
        [
            df_source[~v].assign(because=k)
            for k, v in consistency_checks(df_src=df_source).items()
        ]
    )


def build_inconsistencies_dataframe(df_source) -> pd.DataFrame:
    df_inconsistent = (
        get_inconsistencies(df_source)[["experiment", "sheet", "because"]]
        .sort_values(["experiment", "sheet", "because"])
        .drop_duplicates()
        .reset_index(drop=True)
    )
    return (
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
            necrose_sn_inc=np.where(df_inconsistent.because == "necrose_sn_inc", 1, 0),
            necrose_tn_inc=np.where(df_inconsistent.because == "necrose_tn_inc", 1, 0),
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


def clean_merged_dataframe(df_source):
    checks = consistency_checks(df_src=df_source)
    return (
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


def handle_sheet(excel_file, sheet_name: str, excel_file_path, path_to_csvs: Path):
    exp_name = excel_file_path.stem
    csv_file_name = f"{exp_name}_{sheet_name}.csv"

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


def handle_excel(file_path: Path, path_to_csvs: Path):
    try:
        excel_file = pd.ExcelFile(file_path)
        return pd.concat(
            [
                handle_sheet(
                    excel_file=excel_file,
                    sheet_name=sheet_name,
                    excel_file_path=file_path,
                    path_to_csvs=path_to_csvs,
                )
                for sheet_name in excel_file.sheet_names
            ]
        ).sort_values(["file_name", "sheet"])
    except Exception as e:
        return get_sheet_result(
            file=file_path,
            sheet="",
            outcome=False,
            comment=f"Failed to read: {str(e)}",
        )


def build_raw_merged(lcl_csv_files: list, exclude_pattern: str | None = None):
    common_columns = get_common_columns(lcl_csv_files)
    return pd.concat(
        [
            read_dataframe(filepath)[common_columns]
            for filepath in lcl_csv_files
            if exclude_pattern is None or exclude_pattern not in filepath.stem
        ]
    )


def handle_experiment(src_path, dst_path: Path) -> ExperiemntData:
    df_result = pd.concat(
        handle_excel(lef, path_to_csvs=dst_path)
        for lef in tqdm(list(src_path.rglob("*.xlsx")), desc="Filtering Escel sheets")
        if lef.stem.startswith("~") is False
    )
    csv_files = list(dst_path.glob("*.csv"))
    df_raw_merged = build_raw_merged(csv_files, exclude_pattern="_all")

    index_columns = RENAMED_COLUMNS
    df_inc = (
        get_inconsistencies(df_raw_merged)[index_columns + ["because"]]
        .sort_values(["inoc", "sheet", "plaque", "ligne", "colonne"])
        .drop_duplicates()
    )
    causes = df_inc.because.unique()

    return ExperiemntData(
        extracted_csvs_data=df_result,
        csv_files=csv_files,
        df_raw_merged=df_raw_merged,
        inconsistent_rows=pd.concat(
            [df_inc[df_inc.because == cause].assign(**{cause: 1}) for cause in causes]
        )
        .drop(["because", "image_name"], axis=1)
        .groupby(
            ["experiment", "inoc", "sheet", "plaque", "ligne", "colonne"], dropna=False
        )
        .sum()
        .reset_index()
        .assign(**{cause: lambda x: x[cause].astype(bool) for cause in causes}),
        inconsistencies=build_inconsistencies_dataframe(df_raw_merged),
        result=clean_merged_dataframe(df_raw_merged)
        .rename(columns={"plaque": "plate", "ligne": "row", "colonne": "col"})
        .drop(["image_name"], axis=1)
        .sort_values(["experiment", "inoc", "plate", "date", "row", "col"]),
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


def add_leaf_id(df, col_name: str = "leaf_id"):
    return df.assign(
        **{
            col_name: lambda x: x.exp.astype(str).str.replace("exp", "E", case=False)
            + "I"
            + x.inoc.astype(str)
            + "P"
            + x.plate.astype(str)
            + "R"
            + x.row.astype(str)
            + "C"
            + x.col.astype(str)
        }
    ).assign(**{col_name: lambda x: x[col_name].str.lower().str.replace("-", "")})


def merge_data(
    path_to_annotations: Path,
    path_to_image_data: Path,
    fix_indexing: bool,
    exp_name: str,
    path_to_exp_data: Path | None = None,
):
    df_annotations = add_leaf_id(read_dataframe(path_to_annotations))
    df_image_data = read_dataframe(path_to_image_data)
    df_image_data = df_image_data[df_image_data.exp == exp_name]
    if fix_indexing is True:
        row = df_image_data.row
        col = df_image_data.col
        df_image_data = df_image_data.assign(col=row, row=col.str.lower())
    df_image_data = add_leaf_id(df_image_data)

    df_annotated_images = pd.merge(
        df_annotations,
        df_image_data,
        on=["leaf_id", "inoc", "date", "plate", "col", "row"],
        suffixes=["", "_tbd"],
        how="left",
    )
    df_annotated_images = (
        pd.concat(
            [
                df_annotated_images,
                df_image_data[
                    df_image_data.leaf_id.isin(df_annotated_images.leaf_id)
                    & ~df_image_data.cycle_id.isin(df_annotated_images.cycle_id)
                ]
                .merge(
                    df_annotations[
                        [
                            "leaf_id",
                            "gen",
                            "cpm",
                            "type",
                            "plante",
                            "souche",
                            "feuille",
                            "num",
                        ]
                    ],
                    on="leaf_id",
                    how="left",
                )
                .drop_duplicates(),
            ]
        )
        .drop(
            [
                "experiment",
                "sheet",
                "dpi",
                "tube",
                "x",
                "validation",
                "bloc",
                "plvt",
                "ordre",
                "y",
            ],
            axis=1,
        )
        .sort_values(["leaf_id", "date"])
        .reset_index(drop=True)
        .assign(oiv=lambda x: x.oiv.fillna(9))
        .assign(sporulation=lambda x: x.sporulation.fillna(0))
        .assign(necrose=lambda x: x.necrose.fillna(0))
        .assign(
            dpi=lambda x: (
                pd.to_datetime(x.date)
                - pd.to_datetime(x.groupby("leaf_id").date.transform("min"))
            ).dt.days
        )
    )

    if path_to_exp_data is not None:
        df_image_exp_info = pd.merge(
            df_image_data,
            read_dataframe(path_to_exp_data)
            .drop(["Unnamed: 0", "experience", "ligne"], axis=1)
            .rename(columns={"plaque": "plate", "alpha_line": "row", "colonne": "col"})
            .assign(row=lambda x: x.row.str.lower()),
            on=["plate", "col", "row"],
            suffixes=["", "_tbd"],
            how="left",
        ).sort_values(["inoc", "plate", "date", "row", "col"])
    else:
        df_image_exp_info = df_image_data

    return ImageExpData(
        annotations=df_annotations,
        annotated_images=df_annotated_images,
        all_images=df_image_exp_info,
    )


def get_non_monotonic(
    df: pd.DataFrame, column: str, start_dpi: int, direction: MonotonicDirection
) -> pd.DataFrame:
    s = (
        df[df.dpi >= start_dpi][["leaf_id", "dpi", column]]
        .sort_values(["leaf_id", "dpi"])
        .set_index(["leaf_id", "dpi"])
        .groupby(level=0)[column]
    )
    s = (
        s.is_monotonic_decreasing
        if direction == MonotonicDirection.DECREASING
        else s.is_monotonic_increasing
    )
    return pd.DataFrame(data={"leaf_id": list(s[~s].index), column: 1})


def get_ts_errors(df: pd.DataFrame, start_dpi: int = 3) -> pd.DataFrame:
    df = df[~df.ignore_errors]
    return (
        pd.concat(
            [
                get_non_monotonic(
                    df=df,
                    column="sporulation",
                    start_dpi=start_dpi,
                    direction=MonotonicDirection.INCREASING,
                ),
                get_non_monotonic(
                    df=df,
                    column="densite_sporulation",
                    start_dpi=start_dpi,
                    direction=MonotonicDirection.DECREASING,
                ),
                get_non_monotonic(
                    df=df,
                    column="necrose",
                    start_dpi=start_dpi,
                    direction=MonotonicDirection.INCREASING,
                ),
                get_non_monotonic(
                    df=df,
                    column="surface_necrosee",
                    start_dpi=start_dpi,
                    direction=MonotonicDirection.DECREASING,
                ),
                get_non_monotonic(
                    df=df,
                    column="taille_necrose",
                    start_dpi=start_dpi,
                    direction=MonotonicDirection.DECREASING,
                ),
                get_non_monotonic(
                    df=df,
                    column="oiv",
                    start_dpi=start_dpi,
                    direction=MonotonicDirection.DECREASING,
                ),
            ]
        )
        .groupby("leaf_id")
        .sum()
        .reset_index()
        .assign(err_count=lambda x: x.sum(axis=1, numeric_only=True).astype(int))
        .assign(sporulation=lambda x: x.sporulation.astype(bool))
        .assign(densite_sporulation=lambda x: x.densite_sporulation.astype(bool))
        .assign(necrose=lambda x: x.necrose.astype(bool))
        .assign(surface_necrosee=lambda x: x.surface_necrosee.astype(bool))
        .assign(taille_necrose=lambda x: x.taille_necrose.astype(bool))
        .assign(oiv=lambda x: x.oiv.astype(bool))
        .sort_values("leaf_id")
    )


def balance_dataset(data: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    result = pd.concat(
        [
            data[data.oiv.isin([1, 3, 5, 7])],
            data[data.necrose == 1],
            data[(data.oiv == 9) & (data.dpi.isin([5, 6, 7]))],
        ]
    ).drop_duplicates()
    return pd.concat(
        [
            result,
            data[(data.oiv == 9) & (~data.date_time.isin(result.date_time))].sample(
                n=result.oiv.value_counts().max() - len(result[result.oiv == 9]),
                random_state=random_state,
            ),
        ]
    )


def balance_metabolites_dataset(
    df: pd.DataFrame,
    bin_count: int,
    metabolites: list[str] = METABOLITES_SHORT,
    sample_factor: int = 20,
):
    df_ = df.copy()
    # df_[metabolites] = df_[metabolites] / df_[metabolites].max()
    df["sum_var"] = df_[metabolites].sum(axis=1)
    df = df.sort_values("sum_var")
    transformed_var, bins = pd.qcut(
        df.sum_var, q=bin_count, duplicates="drop", labels=False, retbins=True
    )
    # return transformed_var, bins
    new_var = "sum_var_cat"
    df[new_var] = transformed_var
    sample_count = df[new_var].value_counts().min()
    result = pd.DataFrame()
    for val in df[new_var].unique():
        df_ = df[df[new_var] == val]
        result = pd.concat(
            [result, df_.sample(n=min(sample_count * sample_factor, len(df_)))]
        )
    return result
    return pd.concat(
        [df[df[new_var] == cat].sample(n=sample_count) for cat in df[new_var].unique()]
    )


def rebuild_path(root_patth: Path, exp: str, inoc: int, file_name: str) -> Path:
    return (
        root_patth.joinpath(exp)
        .joinpath(f"I{inoc}")
        .joinpath(file_name)
        .with_suffix(".png")
        .resolve()
    )


def is_file_ok(file_path: Path) -> bool:
    return file_path.is_file() is True

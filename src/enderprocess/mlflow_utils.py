from pathlib import Path

import pandas as pd

import mlflow

from src.enums import PredictionMode
from src.file_utils import read_dataframe


def get_experiments() -> list:
    """Get experiments list

    Returns:
        list: List of available experiments
    """
    return mlflow.search_experiments()


def get_exp_names() -> list[str]:
    return [e.name for e in get_experiments()]


def get_runs(
    experiment_names: list = [PredictionMode.REGRESSION],
    order_by: str = "metrics.validation mon_loss",
    ascending: bool = True,
) -> pd.DataFrame:
    """Get runs related to the target experiments

    Args:
        experiment_names (list, optional): Experiment names. Defaults to [PredictionMode.REGRESSION].
        order_by (str, optional): Order by.... Defaults to "metrics.validation mon_loss".
        filter_string (str, optional): Filter string. Defaults to "".

    Returns:
        pd.DataFrame: Dataframe with selected runs
    """
    return mlflow.search_runs(
        search_all_experiments=True,
        experiment_names=[
            (
                PredictionMode.to_exp_name(pm=en, suffix="OIV")
                if isinstance(PredictionMode.ORDINAL_REGRESSION, PredictionMode)
                else en
            )
            for en in experiment_names
        ],
        order_by=[f"`{order_by}` {'ASC' if ascending else 'DESC'}"],
    )


def get_run_data(run_id: str, experiment_names: list = ["OIV_REGRESSION"]) -> pd.Series:
    """Get run data

    Args:
        run_id (str): Run id
        experiment_names (list, optional): Filter experiments. Defaults to ["OIV_REGRESSION"].

    Returns:
        pd.Series: Run data
    """
    runs = get_runs(experiment_names=experiment_names)
    return runs[runs.run_id == run_id].iloc[0]


def get_value(run_id: str, key: str) -> str:
    """Get key value from run_id

    Args:
        run_id (str): Unique run Id
        key (str): value key

    Returns:
        str: Value
    """
    return get_run_data(run_id=run_id)[key]


def get_dataset(run_id: str, name: str) -> pd.DataFrame:
    """Get one of the available run's dataset

    Args:
        run_id (str): Run id
        name (str): Dataset name

    Returns:
        pd.DataFrame: Dataset
    """
    if name not in [
        Path(d.path).stem
        for d in mlflow.artifacts.list_artifacts(
            run_id=run_id, artifact_path="datasets"
        )
    ]:
        return None

    return read_dataframe(
        mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path=f"datasets/{name}.csv"
        )
    )


def get_val_results(run_id: str) -> pd.DataFrame:
    return get_dataset(run_id, "val_res")

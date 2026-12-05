from pathlib import Path

import pandas as pd

import mlflow

from src.common.enums import PredictionMode, PredictedVariable, ExpStatus
from src.common.utils_file import read_dataframe


def get_experiments() -> list:
    """Get experiments list

    Returns:
        list: List of available experiments
    """
    return mlflow.search_experiments()


def get_exp_names() -> list[str]:
    """Return the names of all MLflow experiments in the store.

    Returns:
        list[str]: Experiment names.
    """
    return [e.name for e in get_experiments()]


def get_runs(
    experiment_names: list[PredictionMode] = [PredictionMode.REGRESSION],
    exp_suuffix: str = "OIV",
    order_by: str | list[str] | None = "metrics.final_oiv_loss",
    ascending: bool = True,
    target_vars: list[PredictedVariable] | None = None,
    status: list[ExpStatus] | None = [ExpStatus.FINISHED],
) -> pd.DataFrame:
    """Filter runs from the target experiments

    Args:
        experiment_names (list[PredictionMode], optional): List of experiments named for their main predicted variable.
        Defaults to [PredictionMode.REGRESSION].
        exp_suuffix (str, optional): Experiment suffix when using PredictionMode experiment_names. Defaults to "OIV".
        order_by (str | list[str] | None, optional): Sort values?. Defaults to "metrics.final_oiv_loss".
        ascending (bool, optional): Sort ascending or descinding. Defaults to True.
        target_vars (list[PredictedVariable] | None, optional): Filter by target variables. Defaults to None.

    Returns:
        pd.DataFrame: Dataframe with selected runs
    """
    df = mlflow.search_runs(
        search_all_experiments=True,
        experiment_names=[
            (
                en.to_exp_name(suffix=exp_suuffix)
                if isinstance(en, PredictionMode)
                else en
            )
            for en in experiment_names
        ],
    )
    if status:
        df = df[df.status.isin([es.value for es in status])]
    if order_by is not None:
        df = df.sort_values(order_by, ascending=ascending)
    if target_vars is not None and "params.short_targets" in df:
        df = df[df["params.short_targets"] == PredictedVariable.abridge(target_vars)]

    return df


def get_run_data(
    run_id: str, experiment_names: list = [PredictionMode.REGRESSION]
) -> pd.Series:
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
    """Load the validation-results dataset from a run.

    Args:
        run_id (str): The MLflow run identifier.

    Returns:
        pd.DataFrame: The ``val_res`` dataset, or ``None`` if absent.
    """
    return get_dataset(run_id, "val_res")

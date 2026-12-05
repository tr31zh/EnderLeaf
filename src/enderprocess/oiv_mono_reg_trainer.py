import gc
from collections.abc import Sequence

import pandas as pd

from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import StepLR

import albumentations as A

import ignite
from ignite.engine import Engine, Events
from ignite.metrics import (
    Metric,
    Loss,
    RunningAverage,
    RootMeanSquaredError,
    MeanSquaredError,
    Accuracy,
)
from ignite.metrics.metric import reinit__is_reduced, sync_all_reduce
from ignite.handlers import ModelCheckpoint, EarlyStopping
from ignite.contrib.handlers import global_step_from_engine
from ignite.handlers.tqdm_logger import ProgressBar
import ignite.handlers.mlflow_logger as mlflow_logger
from ignite.handlers.param_scheduler import LRScheduler

from coral_pytorch.losses import corn_loss
from coral_pytorch.dataset import corn_label_from_logits

import mlflow
from mlflow.models import infer_signature
from mlflow.pytorch import log_model
from mlflow.entities import RunStatus

from src.common.enums import (
    ModelBackbone,
    PredictionMode,
    LogPrintMode,
    AugKind,
    PredictedVariable,
    get_dst_mode,
)
from src.common.consts import PT_TMP_CHK_IGNITE, TMP_IGNITE_CHKPT_NAME, PT_ROOT
from src.enderprocess.ml_utils import get_device
from src.common.utils_file import write_dataframe
from src.common.utils_train import lcl_print
from src.enderprocess.oiv_models import OivModel, OivDataset

LOG_PRINT_MODE = LogPrintMode.PRINT


class IndividualRmse(Metric):
    """Per-dimension root mean squared error metric."""

    _state_dict_all_req_keys = ("_sum_of_squared_errors", "_num_examples")

    @reinit__is_reduced
    def update(self, output: Sequence[torch.Tensor]) -> None:
        """Accumulate squared errors for a batch.

        Args:
            output (Sequence[torch.Tensor]): The (predictions, targets) tensors.
        """
        y_pred, y = output[0].detach(), output[1].detach()
        squared_errors = torch.pow(y_pred - y.view_as(y_pred), 2)
        batch_sum = torch.sum(squared_errors, dim=0).to(self._device)
        if self._sum_of_squared_errors is None:
            self._sum_of_squared_errors = torch.zeros_like(batch_sum)
        self._sum_of_squared_errors += torch.sum(squared_errors, dim=0).to(self._device)
        self._num_examples += y.shape[0]

    @sync_all_reduce("_sum_of_squared_errors", "_num_examples")
    def compute(self):
        """Compute the per-dimension RMSE.

        Returns:
            torch.Tensor: The RMSE per output dimension.
        """
        # Calculate RMSE for each dimension separately
        return torch.sqrt(self._sum_of_squared_errors / self._num_examples)

    @reinit__is_reduced
    def reset(self) -> None:
        """Reset the accumulated state."""
        self._sum_of_squared_errors = None
        self._num_examples = 0


def raw_score_function(engine):
    """Return the current RMSE as the checkpoint score.

    Args:
        engine: The ignite engine to read metrics from.

    Returns:
        float: The current RMSE metric value.
    """
    return engine.state.metrics["rmse"]


def invert_score_function(engine):
    """Return the negated RMSE as the checkpoint score.

    Args:
        engine: The ignite engine to read metrics from.

    Returns:
        float: The negated RMSE metric value.
    """
    return -engine.state.metrics["rmse"]


def prepare_trainer(
    model: OivModel,
    optimizer,
    val_loader,
    log_interval: int,
    log_progress: bool,
    device: str,
):
    """Build the training and validation ignite engines for monotonic OIV.

    Args:
        model (OivModel): The model to train.
        optimizer: The optimizer.
        val_loader: Validation dataloader.
        log_interval (int): Logging interval in iterations.
        log_progress (bool): Whether to show progress bars.
        device (str): Target device.

    Returns:
        tuple: The trainer and validation evaluator engines.
    """
    lcl_print("Adding loops...")

    criterion = torch.nn.MSELoss()
    val_metrics = {"rmse": RootMeanSquaredError(), "mse": MeanSquaredError()}

    def train_step(engine, batch):
        """Run a single training step.

        Args:
            engine: The ignite training engine.
            batch: The image and label batch.

        Returns:
            float: The training loss value.
        """
        model.train()
        optimizer.zero_grad()
        x, y = batch["image"].to(device), batch["label"].to(device)
        y_pred = model(x)
        loss = torch.sqrt(criterion(y_pred, y))
        loss.backward()

        optimizer.step()

        return loss.item()

    trainer = Engine(train_step)
    RunningAverage(output_transform=lambda x: x).attach(trainer, "loss")

    def validation_step(engine, batch):
        """Run a single validation step.

        Args:
            engine: The ignite validation engine.
            batch: The image and label batch.

        Returns:
            tuple: The predictions and targets.
        """
        model.eval()
        with torch.no_grad():
            x, y = batch["image"].to(device), batch["label"].to(device)
            y_pred = model(x)
        return y_pred, y

    val_evaluator = Engine(validation_step)

    # Attach metrics to the evaluator
    for name, metric in val_metrics.items():
        metric.attach(val_evaluator, name)

    lcl_print("Adding events...", log_print_mode=LOG_PRINT_MODE)

    if log_interval > 0:

        @trainer.on(Events.ITERATION_COMPLETED(every=log_interval))
        def log_training_loss(engine):
            """Log the training loss every log_interval iterations.

            Args:
                engine: The ignite training engine.
            """
            lcl_print(
                f"Epoch[{engine.state.epoch}], Iter[{engine.state.iteration}] Loss: {engine.state.output:.3f}",
                log_print_mode=LOG_PRINT_MODE,
            )

    @trainer.on(Events.EPOCH_COMPLETED)
    def log_validation_results(trainer):
        """Run validation and log the epoch metrics.

        Args:
            trainer: The training engine.
        """
        val_evaluator.run(val_loader)
        val_string = "Validation"
        val_string += f" results [Epoch:{trainer.state.epoch}] Metrics: "
        val_string += ", ".join(
            f"{k}:{val_evaluator.state.metrics[k]:.3f}" for k in val_metrics.keys()
        )
        lcl_print(val_string, log_print_mode=LOG_PRINT_MODE)

    if log_progress is True:
        ProgressBar().attach(trainer, ["loss"])
        ProgressBar().attach(val_evaluator)

    return trainer, val_evaluator


def log_csv(df, name, folder_name):
    """Write a dataframe to a CSV and log it as a MLflow artifact.

    Args:
        df (pd.DataFrame): The dataframe to write.
        name (str): Base file name.
        folder_name (str): MLflow artifact subfolder.
    """
    write_dataframe(df=df, path=PT_TMP_CHK_IGNITE.joinpath(name + ".csv"))
    mlflow.log_artifact(PT_TMP_CHK_IGNITE.joinpath(name + ".csv"), folder_name)


def log_list(lst, name, folder_name):
    """Write a list of paths to a text file and log it as a MLflow artifact.

    Args:
        lst: A list of paths to log.
        name (str): Base file name.
        folder_name (str): MLflow artifact subfolder.
    """
    with open(PT_TMP_CHK_IGNITE.joinpath(name + ".txt"), "w") as outfile:
        outfile.write("\n".join([str(l.relative_to(PT_ROOT)) for l in lst]))
    mlflow.log_artifact(PT_TMP_CHK_IGNITE.joinpath(name + ".txt"), folder_name)


def add_logger(
    model,
    trainer,
    logged_params,
    optimizer,
    train: pd.DataFrame,
    train_dataset: OivDataset,
    val: pd.DataFrame,
    val_dataset: OivDataset,
    evaluator,
):
    """Create and attach the MLflow logger to the engines.

    Args:
        model: The OivModel being trained.
        trainer: The training engine.
        logged_params: Experiment parameters to log.
        optimizer: The optimizer.
        train (pd.DataFrame): Training dataframe.
        train_dataset (OivDataset): Training dataset.
        val (pd.DataFrame): Validation dataframe.
        val_dataset (OivDataset): Validation dataset.
        evaluator: The validation evaluator.

    Returns:
        MLflowLogger: The configured MLflow logger.
    """
    lcl_print("Creating logger...", log_print_mode=LOG_PRINT_MODE)
    # Set experiment
    mlflow.set_experiment(
        PredictionMode.REGRESSION.to_exp_name(PredictedVariable.OIV.value.upper())
    )

    # Define a Tensorboard logger
    mlf_logger = mlflow_logger.MLflowLogger()
    # Log experiment parameters:
    mlf_logger.log_params(logged_params)

    # Log CSVs
    for ds, name in zip([train, val], ["train", "val"]):
        log_csv(ds, name, folder_name="datasets")

    # Log Augmetations
    def extract_augs(aug_compose):
        """Return the list of transforms of an augmentation compose.

        Args:
            aug_compose: An albumentations Compose.

        Returns:
            list: The list of transforms.
        """
        return [t for t in aug_compose]

    for dataset, name in zip([train_dataset, val_dataset], ["train", "val"]):
        mlf_logger.log_params(
            {f"{name}_aug_kinds": [k.value for k in dataset.transform.kinds]}
        )
        dataset.transform.save(PT_TMP_CHK_IGNITE.joinpath(name + ".json"))
        mlflow.log_artifact(PT_TMP_CHK_IGNITE.joinpath(name + ".json"), "augmentations")

    # Attach the logger to the trainer to log training loss at each iteration
    mlf_logger.attach_output_handler(
        trainer,
        event_name=Events.ITERATION_COMPLETED,
        tag="training",
        output_transform=lambda loss: {"batch_loss": loss},
    )

    # Attach the logger to the evaluator on the validation dataset and log NLL, Accuracy metrics after
    # each epoch. We setup `global_step_transform=global_step_from_engine(trainer)` to take the epoch of the
    # `trainer` instead of `evaluator`.
    mlf_logger.attach_output_handler(
        evaluator,
        event_name=Events.EPOCH_COMPLETED,
        tag="validation",
        metric_names="all",
        global_step_transform=global_step_from_engine(trainer),
    )

    # Attach the logger to the trainer to log optimizer's parameters, e.g. learning rate at each iteration
    mlf_logger.attach_opt_params_handler(
        trainer,
        event_name=Events.ITERATION_STARTED,
        optimizer=optimizer,
        param_name="lr",  # optional
    )

    # Log learning rate
    @trainer.on(Events.ITERATION_COMPLETED)
    def log_learning_rate(engine):
        """Log the current learning rate after each iteration.

        Args:
            engine: The ignite training engine.
        """
        mlflow.log_metric(
            key="learning_rate",
            value=optimizer.param_groups[0]["lr"],
            step=engine.state.epoch,
        )

    return mlf_logger


def upload_model_to_logger(
    model: OivModel, val: pd.DataFrame, val_dataset, batch_size: int, device: str
):
    """Evaluate the model and upload it, predictions, and signature to MLflow.

    Args:
        model (OivModel): The trained model.
        val (pd.DataFrame): Validation dataframe.
        val_dataset: Validation dataset.
        batch_size (int): Batch size for prediction.
        device (str): Target device.
    """
    lcl_print("Uploading model...", log_print_mode=LOG_PRINT_MODE)

    # Load best model
    lcl_print(f"  - Loading best model", log_print_mode=LOG_PRINT_MODE)
    state_dict = torch.load(PT_TMP_CHK_IGNITE.joinpath(TMP_IGNITE_CHKPT_NAME))
    model.load_state_dict(state_dict)

    # Store validation dataset predictions
    lcl_print(f"  - Predicting validation dataset", log_print_mode=LOG_PRINT_MODE)
    log_csv(
        model.predict_data(data=val, device=device, batch_size=batch_size),
        "val_res",
        folder_name="datasets",
    )

    # Upload model
    lcl_print(f"  - Uploading model with signature", log_print_mode=LOG_PRINT_MODE)
    test_batch = val_dataset[0]["image"]
    test_batch = test_batch.unsqueeze(0)
    signature = infer_signature(
        model_input=test_batch.numpy(),
        model_output=model(test_batch.to(device))[0].detach().cpu().numpy(),
    )
    log_model(model, "model", signature=signature)


def get_model(run_id) -> OivModel:
    """Load a trained OIV model from a MLflow run.

    Args:
        run_id: The MLflow run id.

    Returns:
        OivModel: The loaded model.
    """
    return mlflow.pytorch.load_model(f"runs:/{run_id}/model")


def train_model(
    batch_size: int,
    max_epochs: int,
    data: pd.DataFrame,
    backbone: ModelBackbone = ModelBackbone.SWIN_T_224,
    log_interval: int = 20,
    learning_rate: float = 1.5e-4,
    model_run_id: str | None = None,
    early_stoper_patience: int = 4,
    early_stoper_threshold: float = 0.01,
    lr_scheduler_step: int = -1,
    lr_scheduler_gamma: float = 0.9,
    log_progress: bool = True,
    upload_model: bool = True,
    target_exp: str = "OIV",
    stratify_column: str = "strat_col",
    sample_count: int | None = None,
    device: str | None = None,
):
    """Train a monotonic OIV regression model and log the run to MLflow.

    Args:
        batch_size (int): Batch size for training and validation.
        max_epochs (int): Maximum number of training epochs.
        data (pd.DataFrame): The dataset to train on.
        backbone (ModelBackbone, optional): Model backbone.
            Defaults to SWIN_T_224.
        log_interval (int, optional): Logging interval in iterations.
            Defaults to 20.
        learning_rate (float, optional): Optimizer learning rate.
            Defaults to 1.5e-4.
        model_run_id (str | None, optional): Resume from a run id.
            Defaults to None.
        early_stoper_patience (int, optional): Early-stopping patience.
            Defaults to 4.
        early_stoper_threshold (float, optional): Early-stopping threshold.
            Defaults to 0.01.
        lr_scheduler_step (int, optional): LR scheduler step. Use -1 to disable.
            Defaults to -1.
        lr_scheduler_gamma (float, optional): LR scheduler gamma.
            Defaults to 0.9.
        log_progress (bool, optional): Enable progress bars. Defaults to True.
        upload_model (bool, optional): Upload the model to MLflow.
            Defaults to True.
        target_exp (str, optional): Target experiment name. Defaults to "OIV".
        stratify_column (str, optional): Column used for stratified split.
            Defaults to "strat_col".
        sample_count (int | None, optional): Sample a subset of the data.
            Defaults to None.
        device (str | None, optional): Target device. Auto-detected if None.

    Returns:
        str: The MLflow run id.
    """
    arguments = locals()
    device = get_device() if device is None else device
    lcl_print("Train arguments:", log_print_mode=LOG_PRINT_MODE)
    for k, v in arguments.items():
        if isinstance(v, pd.DataFrame):
            continue
        lcl_print(f"  - {k}: {v}", log_print_mode=LOG_PRINT_MODE)

    lcl_print(
        "Build Datasets, Dalaloaders & Augmentations...", log_print_mode=LOG_PRINT_MODE
    )
    if sample_count is not None:
        data = data.sample(n=sample_count)
    train, val = train_test_split(
        data,
        test_size=0.1,
        random_state=42,
        stratify=data.strat_col if stratify_column in data else data.oiv,
    )
    train_dataset = OivDataset(
        data=train,
        aug_kinds=[
            AugKind.RESIZE,
            AugKind.GEOMETRIC,
            AugKind.COLOR,
            AugKind.NORMALIZE,
            AugKind.TO_TENSOR,
        ],
        image_size=backbone.image_size,
    )
    val_dataset = OivDataset(
        data=val,
        aug_kinds=[AugKind.RESIZE, AugKind.NORMALIZE, AugKind.TO_TENSOR],
        image_size=backbone.image_size,
    )

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        pin_memory=device != "mps",
        shuffle=True,
    )
    val_loader = DataLoader(
        dataset=val_dataset, batch_size=batch_size, pin_memory=device != "mps"
    )
    lcl_print(f"  - Train dataset size: {len(train)}", log_print_mode=LOG_PRINT_MODE)
    lcl_print(f"  - Val dataset size: {len(val)}", log_print_mode=LOG_PRINT_MODE)

    lcl_print("Creating model...", log_print_mode=LOG_PRINT_MODE)
    lcl_print(f"  - Device used: {device}", log_print_mode=LOG_PRINT_MODE)
    if model_run_id is not None:
        model = get_model(run_id=model_run_id).to(device)
    else:
        model = OivModel(backbone=backbone).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    trainer, val_evaluator = prepare_trainer(
        model=model,
        optimizer=optimizer,
        val_loader=val_loader,
        log_interval=log_interval,
        log_progress=log_progress,
        device=device,
    )

    lcl_print("Configuring checkpoint saving...", log_print_mode=LOG_PRINT_MODE)
    # Checkpoint to store n_saved best models wrt score function
    PT_TMP_CHK_IGNITE.joinpath(TMP_IGNITE_CHKPT_NAME).unlink(missing_ok=True)
    model_checkpoint = ModelCheckpoint(
        PT_TMP_CHK_IGNITE,
        n_saved=1,
        filename_pattern=TMP_IGNITE_CHKPT_NAME,
        score_function=invert_score_function,
        global_step_transform=global_step_from_engine(
            trainer
        ),  # helps fetch the trainer's state
        require_empty=False,
    )
    # Save the model after every epoch of val_evaluator is completed
    val_evaluator.add_event_handler(
        Events.COMPLETED, model_checkpoint, {"model": model}
    )

    lcl_print("Configuring early stopper...", log_print_mode=LOG_PRINT_MODE)
    early_stopper = EarlyStopping(
        patience=early_stoper_patience,
        score_function=invert_score_function,
        threshold=early_stoper_threshold,
        trainer=trainer,
        mode="min",
    )
    val_evaluator.add_event_handler(Events.COMPLETED, early_stopper)

    if lr_scheduler_step > 0:
        lcl_print("Configuring LR scheduler...", log_print_mode=LOG_PRINT_MODE)
        trainer.add_event_handler(
            Events.EPOCH_COMPLETED,
            LRScheduler(
                StepLR(optimizer, step_size=lr_scheduler_step, gamma=lr_scheduler_gamma)
            ),
        )
    else:
        lcl_print("Skipping LR scheduler", log_print_mode=LOG_PRINT_MODE)

    # try:
    # Add logger
    mlf_logger = add_logger(
        model=model,
        trainer=trainer,
        logged_params={
            "batch_size": batch_size,
            "model": model.__class__.__name__,
            "model_run_id": model_run_id,
            "pytorch version": torch.__version__,
            "ignite version": ignite.__version__,
            "cuda version": torch.version.cuda,
            "mlflow version": mlflow.__version__,
            "max epochs": max_epochs,
            "learning_rate": learning_rate,
            "early_stoper_patience": early_stoper_patience,
            "early_stoper_threshold": early_stoper_threshold,
            "lr_scheduler_step": lr_scheduler_step,
            "lr_scheduler_gamma": lr_scheduler_gamma,
            "optimizer": type(optimizer).__name__,
            "log_progress": log_progress,
            "upload_model": upload_model,
            "prediction_mode": PredictionMode.REGRESSION,
            "image_size": backbone.image_size,
            "backbone": backbone,
            "predicted_vars": [PredictedVariable.OIV.value],
            "short_targets": PredictedVariable.abridge([PredictedVariable.OIV.value]),
            "prediction_mode": PredictionMode.REGRESSION,
            "var_transform": get_dst_mode(
                prediction_mode=PredictionMode.REGRESSION,
                predicted_vars=[PredictedVariable.OIV],
            ),
            "log_interval": log_interval,
            "train_size": len(train),
            "val_size": len(val),
        },
        optimizer=optimizer,
        train=train,
        train_dataset=train_dataset,
        val=val,
        val_dataset=val_dataset,
        evaluator=val_evaluator,
    )

    # Train model
    lcl_print("Training model...", log_print_mode=LOG_PRINT_MODE)
    trainer.run(train_loader, max_epochs=max_epochs)

    # Upload model
    if upload_model is True:
        upload_model_to_logger(
            model=model,
            val=val,
            val_dataset=val_dataset,
            batch_size=batch_size,
            device=device,
        )
    # except Exception as e:
    #     run_id = None
    #     try:
    #         mlflow.log_params({"failure_class": type(e).__name__})
    #         mlflow.log_params({"failure_message": str(e)})
    #     except:
    #         pass
    #     lcl_print(f"failure_class: {type(e).__name__}", log_print_mode=LOG_PRINT_MODE)
    #     lcl_print(f"failure_message: {str(e)}", log_print_mode=LOG_PRINT_MODE)
    #     if mlflow.active_run() is not None:
    #         mlflow.end_run(status=RunStatus.to_string(RunStatus.FAILED))
    # else:
    run_id = mlflow.active_run().info.run_id
    mlflow.end_run(status=RunStatus.to_string(RunStatus.FINISHED))
    lcl_print("--> Training ended", log_print_mode=LOG_PRINT_MODE)
    # finally:
    del model
    del trainer
    gc.collect()
    if device == "mps" and torch.backends.mps.is_built() is True:
        torch.mps.empty_cache()

    return run_id

import gc
from collections.abc import Sequence

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error, accuracy_score

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import StepLR

import albumentations as A

import ignite
from ignite.engine import Engine, Events
from ignite.metrics import (
    Metric,
    RunningAverage,
    RootMeanSquaredError,
    MeanSquaredError,
    MeanAbsoluteError,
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
    PredictionMode,
    ModelBackbone,
    LogPrintMode,
    AugKind,
    PredictedVariable,
    VarMode,
    LossFn,
    get_dst_mode,
)
from src.common.consts import PT_TMP_CHK_IGNITE, TMP_IGNITE_CHKPT_NAME, PT_ROOT
from src.enderprocess.ml_utils import get_device, RMSE
from src.common.utils_file import write_dataframe
from src.common.utils_train import lcl_print
from src.enderprocess.oiv_models import OivModel, OivDataset

LOG_PRINT_MODE = LogPrintMode.PRINT


class IndividualRmse(Metric):

    _state_dict_all_req_keys = ("_sum_of_squared_errors", "_num_examples")

    @reinit__is_reduced
    def update(self, output: Sequence[torch.Tensor]) -> None:
        y_pred, y = output[0].detach(), output[1].detach()
        squared_errors = torch.pow(y_pred - y.view_as(y_pred), 2)
        batch_sum = torch.sum(squared_errors, dim=0).to(self._device)
        if self._sum_of_squared_errors is None:
            self._sum_of_squared_errors = torch.zeros_like(batch_sum)
        self._sum_of_squared_errors += torch.sum(squared_errors, dim=0).to(self._device)
        self._num_examples += y.shape[0]

    @sync_all_reduce("_sum_of_squared_errors", "_num_examples")
    def compute(self):
        # Calculate RMSE for each dimension separately
        return torch.sqrt(self._sum_of_squared_errors / self._num_examples)

    @reinit__is_reduced
    def reset(self) -> None:
        self._sum_of_squared_errors = None
        self._num_examples = 0


def raw_score_function(engine):
    return engine.state.metrics[engine.mon_loss]


def invert_score_function(engine):
    return -engine.state.metrics[engine.mon_loss]


def prepare_trainer(
    model: OivModel,
    loss_fn: LossFn,
    optimizer,
    val_loader,
    log_interval: int,
    log_progress: bool,
    device: str,
):
    lcl_print("Adding loops...")

    match model.prediction_mode:
        case PredictionMode.REGRESSION | PredictionMode.FULL_RANGE_REGRESSION:
            match loss_fn:
                case LossFn.MSE:
                    criterion = torch.nn.MSELoss()
                case LossFn.RMSE:
                    criterion = RMSE()
                case LossFn.MAE:
                    criterion = nn.L1Loss()
                case _:
                    raise NotImplementedError(f"Unknown loss '{loss_fn}'")
            val_metrics = {
                "rmse": RootMeanSquaredError(),
                "mse": MeanSquaredError(),
                "mae": MeanAbsoluteError(),
            }
            if len(model.predicted_vars) > 1:
                val_metrics["individual_rmse"] = IndividualRmse()
        case PredictionMode.ORDINAL_REGRESSION:
            criterion = corn_loss
            val_metrics = {"rmse": RootMeanSquaredError(), "mse": MeanSquaredError()}
        case PredictionMode.CLASSIFICATION:
            criterion = torch.nn.CrossEntropyLoss()
            val_metrics = {"accuracy": Accuracy()}
        case _:
            raise NotImplementedError(
                f"Unknwon mrediction mode {model.prediction_mode}"
            )

    def train_step(engine, batch):
        model.train()
        optimizer.zero_grad()
        x, y = batch["image"].to(device), batch["label"].to(device)
        y_pred = model(x)
        match model.prediction_mode:
            case PredictionMode.REGRESSION | PredictionMode.FULL_RANGE_REGRESSION:
                loss = criterion(y_pred, y)
            case PredictionMode.ORDINAL_REGRESSION:
                loss = criterion(y_pred, y, model.num_classes)
            case PredictionMode.CLASSIFICATION:
                loss = criterion(y_pred, y)
            case _:
                raise NotImplementedError(
                    f"Unknwon mrediction mode {model.prediction_mode}"
                )
        loss.backward()

        optimizer.step()

        return loss.item()

    trainer = Engine(train_step)
    RunningAverage(output_transform=lambda x: x).attach(trainer, "loss")

    def validation_step(engine, batch):
        model.eval()
        with torch.no_grad():
            x, y = batch["image"].to(device), batch["label"].to(device)
            y_pred = model(x)
            match model.prediction_mode:
                case PredictionMode.REGRESSION | PredictionMode.FULL_RANGE_REGRESSION:
                    pass
                case PredictionMode.ORDINAL_REGRESSION:
                    y_pred = corn_label_from_logits(y_pred).type(torch.float32)
                    y = y.type(torch.float32)
                case PredictionMode.CLASSIFICATION:
                    pass
                case _:
                    raise NotImplementedError(
                        f"Unknwon mrediction mode {model.prediction_mode}"
                    )
        return y_pred, y

    val_evaluator = Engine(validation_step)
    val_evaluator.mon_loss = (
        "rmse"
        if model.prediction_mode
        in [
            PredictionMode.REGRESSION,
            PredictionMode.FULL_RANGE_REGRESSION,
            PredictionMode.ORDINAL_REGRESSION,
        ]
        else "accuracy"
    )
    # RunningAverage(output_transform=lambda x: x).attach(val_evaluator, "loss")

    # Attach metrics to the evaluator
    for name, metric in val_metrics.items():
        metric.attach(val_evaluator, name)

    lcl_print("Adding events...", log_print_mode=LOG_PRINT_MODE)

    if log_interval > 0:

        @trainer.on(Events.ITERATION_COMPLETED(every=log_interval))
        def log_training_loss(engine):
            lcl_print(
                f"Epoch[{engine.state.epoch}], Iter[{engine.state.iteration}] Loss: {engine.state.output:.3f}",
                log_print_mode=LOG_PRINT_MODE,
            )

    @trainer.on(Events.EPOCH_COMPLETED)
    def log_validation_results(trainer):
        val_evaluator.run(val_loader)
        val_string = (
            "Global validation"
            if model.prediction_mode
            in [PredictionMode.REGRESSION, PredictionMode.FULL_RANGE_REGRESSION]
            and len(model.predicted_vars) > 1
            else "Validation"
        )
        val_string += f" results [Epoch:{trainer.state.epoch}] Metrics: "
        val_string += ", ".join(
            f"{k}:{val_evaluator.state.metrics[k]:.3f}"
            for k in val_metrics.keys()
            if k != "individual_rmse"
        )
        lcl_print(val_string, log_print_mode=LOG_PRINT_MODE)

        if (
            model.prediction_mode
            in [PredictionMode.REGRESSION, PredictionMode.FULL_RANGE_REGRESSION]
            and len(model.predicted_vars) > 1
        ):
            ind_rmse = val_evaluator.state.metrics["individual_rmse"]
            val_string = (
                f"Global validation results [Epoch:{trainer.state.epoch}] Variables: "
            )
            val_string += ", ".join(
                f"{var.value}:{ind_rmse[i]:.3f}"
                for i, var in enumerate(model.predicted_vars)
            )
            lcl_print(val_string, log_print_mode=LOG_PRINT_MODE)
            for i, var in enumerate(model.predicted_vars):
                mlflow.log_metric(
                    key=f"rmse_{var.value}", value=ind_rmse[i], step=trainer.state.epoch
                )

    @trainer.on(Events.EPOCH_COMPLETED)
    def memory_fixes(trainer):
        # lcl_print(
        #     f"End of epoch allocated memory: {torch.mps.current_allocated_memory()}",
        #     log_print_mode=LOG_PRINT_MODE,
        # )
        # if trainer.state.epoch % 5 == 0:
        # lcl_print("Clearing memory caches", log_print_mode=LOG_PRINT_MODE)
        if device == "mps" and torch.backends.mps.is_built() is True:
            torch.mps.empty_cache()
            # lcl_print(
            #     f"After MPS empty_cache allocated memory: {torch.mps.current_allocated_memory()}",
            #     log_print_mode=LOG_PRINT_MODE,
            # )
        # torch.clear_autocast_cache()
        # lcl_print(
        #     f"After clear_autocast_cache allocated memory: {torch.mps.current_allocated_memory()}",
        #     log_print_mode=LOG_PRINT_MODE,
        # )

    if log_progress is True:
        ProgressBar().attach(trainer, ["loss"])
        ProgressBar().attach(val_evaluator)

    return trainer, val_evaluator


def log_csv(df, name, folder_name):
    write_dataframe(df=df, path=PT_TMP_CHK_IGNITE.joinpath(name + ".csv"))
    mlflow.log_artifact(PT_TMP_CHK_IGNITE.joinpath(name + ".csv"), folder_name)


def log_list(lst, name, folder_name):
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
    target_exp: str,
    prediction_mode: PredictionMode = PredictionMode.REGRESSION,
):
    lcl_print("Creating logger...", log_print_mode=LOG_PRINT_MODE)
    # Set experiment
    lcl_print(
        f"  - Adding run to experiment '{prediction_mode}' with suffix '{target_exp}', named: {prediction_mode.to_exp_name(target_exp)}.",
        log_print_mode=LOG_PRINT_MODE,
    )
    mlflow.set_experiment(prediction_mode.to_exp_name(target_exp))

    # Define a Tensorboard logger
    mlf_logger = mlflow_logger.MLflowLogger()
    # Log experiment parameters:
    mlf_logger.log_params(logged_params)

    # Log CSVs
    for ds, name in zip([train, val], ["train", "val"]):
        log_csv(ds, name, folder_name="datasets")

    # Log Augmetations
    def extract_augs(aug_compose):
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
        metric_names=(
            ["loss", "rmse", "mse"]
            if (
                model.prediction_mode
                in [PredictionMode.REGRESSION, PredictionMode.FULL_RANGE_REGRESSION]
                and len(model.predicted_vars) > 1
            )
            else "all"
        ),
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
        mlflow.log_metric(
            key="learning_rate",
            value=optimizer.param_groups[0]["lr"],
            step=engine.state.epoch,
        )

    return mlf_logger


def upload_model_to_logger(
    model: OivModel,
    val: pd.DataFrame,
    val_dataset,
    batch_size: int,
    device: str,
    logger: mlflow_logger.MLflowLogger,
):
    lcl_print("Uploading model...", log_print_mode=LOG_PRINT_MODE)

    # Load best model
    lcl_print(f"  - Loading best model", log_print_mode=LOG_PRINT_MODE)
    state_dict = torch.load(PT_TMP_CHK_IGNITE.joinpath(TMP_IGNITE_CHKPT_NAME))
    model.load_state_dict(state_dict)

    # Store validation dataset predictions
    lcl_print(f"  - Predicting validation dataset", log_print_mode=LOG_PRINT_MODE)
    predicted_data = model.predict_data(data=val, device=device, batch_size=batch_size)
    log_csv(predicted_data, "val_res", folder_name="datasets")
    for var in model.predicted_vars:
        y_true = var.transform(
            predicted_data[var.value],
            src=VarMode.SOURCE,
            dst=get_dst_mode(
                prediction_mode=model.prediction_mode,
                predicted_vars=model.predicted_vars,
            ),
        )
        y_pred = var.transform(
            predicted_data[var.pred],
            src=VarMode.SOURCE,
            dst=get_dst_mode(
                prediction_mode=model.prediction_mode,
                predicted_vars=model.predicted_vars,
            ),
        )
        match model.prediction_mode:
            case PredictionMode.REGRESSION | PredictionMode.FULL_RANGE_REGRESSION:
                logger.log_metric(
                    f"final_{var.value}_loss", root_mean_squared_error(y_true, y_pred)
                )
            case PredictionMode.ORDINAL_REGRESSION:
                logger.log_metric(
                    f"final_{var.value}_loss", accuracy_score(y_true, y_pred)
                )
            case PredictionMode.CLASSIFICATION:
                logger.log_metric(
                    f"final_{var.value}_loss", accuracy_score(y_true, y_pred)
                )
            case _:
                raise NotImplementedError(
                    f"Unknwon mrediction mode {model.prediction_mode}"
                )

    # Upload model
    lcl_print(f"  - Uploading model with signature", log_print_mode=LOG_PRINT_MODE)
    test_batch = val_dataset[0]["image"]
    test_batch = test_batch.unsqueeze(0)
    log_model(
        pytorch_model=model,
        name="model",
        signature=infer_signature(
            model_input=test_batch.numpy(),
            model_output=model(test_batch.to(device))[0].detach().cpu().numpy(),
        ),
        input_example=test_batch.to(device),
        serialization_format="pickle",
    )


def get_model(run_id) -> OivModel:
    return mlflow.pytorch.load_model(f"runs:/{run_id}/model")


def train_model(
    batch_size: int,
    max_epochs: int,
    data: pd.DataFrame,
    backbone: ModelBackbone = ModelBackbone.SWIN_T_224,
    loss_fn: LossFn = LossFn.MSE,
    predicted_vars: list[PredictedVariable] = [PredictedVariable.OIV],
    log_interval: int = -1,
    learning_rate: float = 1.5e-4,
    model_run_id: str | None = None,
    early_stoper_patience: int = 10,
    early_stoper_threshold: float = 0.01,
    lr_scheduler_step: int = -1,
    lr_scheduler_gamma: float = 0.9,
    log_progress: bool = True,
    upload_model: bool = True,
    prediction_mode: PredictionMode = PredictionMode.REGRESSION,
    target_exp: str = "OIV",
    stratify_column: str = "strat_col",
    sample_count: int | None = None,
    random_state: int | None = 42,
    device: str | None = None,
):
    if sample_count is not None:
        target_exp += f"_S{sample_count}"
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
        random_state=random_state,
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
        prediction_mode=prediction_mode,
        predicted_vars=predicted_vars,
    )
    val_dataset = OivDataset(
        data=val,
        aug_kinds=[AugKind.RESIZE, AugKind.NORMALIZE, AugKind.TO_TENSOR],
        image_size=backbone.image_size,
        prediction_mode=prediction_mode,
        predicted_vars=predicted_vars,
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
        model = OivModel(
            backbone=backbone,
            predicted_vars=predicted_vars,
            prediction_mode=prediction_mode,
        ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    trainer, val_evaluator = prepare_trainer(
        model=model,
        loss_fn=loss_fn,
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
        score_function=(
            raw_score_function
            if prediction_mode == PredictionMode.CLASSIFICATION
            else invert_score_function
        ),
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
        score_function=(
            invert_score_function
            if prediction_mode == PredictionMode.CLASSIFICATION
            else raw_score_function
        ),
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

    try:
        # Add logger
        mlf_logger = add_logger(
            model=model,
            trainer=trainer,
            logged_params={
                "batch_size": batch_size,
                "model": model.__class__.__name__,
                "loss_fn": loss_fn,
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
                "prediction_mode": prediction_mode,
                "image_size": backbone.image_size,
                "backbone": backbone,
                "predicted_vars": [p.value for p in predicted_vars],
                "short_targets": PredictedVariable.abridge(predicted_vars),
                "prediction_mode": prediction_mode,
                "var_transform": get_dst_mode(
                    prediction_mode=prediction_mode, predicted_vars=predicted_vars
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
            target_exp=target_exp,
            prediction_mode=prediction_mode,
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
                logger=mlf_logger,
            )
    except Exception as e:
        run_id = None
        try:
            mlflow.log_params({"failure_class": type(e).__name__})
            mlflow.log_params({"failure_message": str(e)})
        except:
            pass
        lcl_print(f"failure_class: {type(e).__name__}", log_print_mode=LOG_PRINT_MODE)
        lcl_print(f"failure_message: {str(e)}", log_print_mode=LOG_PRINT_MODE)
        if mlflow.active_run() is not None:
            mlflow.end_run(status=RunStatus.to_string(RunStatus.FAILED))
    else:
        run_id = mlflow.active_run().info.run_id
        mlflow.end_run(status=RunStatus.to_string(RunStatus.FINISHED))
    finally:
        del model
        del trainer
        gc.collect()
        if device == "mps" and torch.backends.mps.is_built() is True:
            torch.mps.empty_cache()
        lcl_print("--> Training ended", log_print_mode=LOG_PRINT_MODE)

    return run_id

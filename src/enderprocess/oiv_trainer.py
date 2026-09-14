import pandas as pd

from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import StepLR

import albumentations as A

import ignite
from ignite.engine import Engine, Events
from ignite.metrics import (
    Loss,
    RunningAverage,
    RootMeanSquaredError,
    MeanSquaredError,
    Accuracy,
)
from ignite.metrics.regression import KendallRankCorrelation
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

from src.enums import PredictionMode, ModelBackbone, LogPrintMode
from src.consts import PT_TMP_CHK_IGNITE, TMP_IGNITE_CHKPT_NAME, PT_ROOT
from src.ml_utils import get_device, OivDataset
from src.file_utils import write_dataframe
from src.tools import lcl_print
from src.oiv_models import OivModel

LOG_PRINT_MODE = LogPrintMode.PRINT


def raw_score_function(engine):
    return engine.state.metrics["mon_loss"]


def invert_score_function(engine):
    return -engine.state.metrics["mon_loss"]


def prepare_trainer(
    model: OivModel, optimizer, val_loader, log_interval: int, log_progress: bool
):
    lcl_print("Adding loops...")

    device = get_device()
    match model.prediction_mode:
        case PredictionMode.REGRESSION:
            criterion = torch.nn.MSELoss()
            val_metrics = {
                "loss": Loss(criterion),
                "mon_loss": RootMeanSquaredError(),
                "rmse": RootMeanSquaredError(),
                "kendall_rc": KendallRankCorrelation(),
            }
        case PredictionMode.ORDINAL_REGRESSION:
            criterion = corn_loss
            val_metrics = {
                "mon_loss": RootMeanSquaredError(),
                "rmse": RootMeanSquaredError(),
                "mse": MeanSquaredError(),
            }
        case PredictionMode.CLASSIFICATION:
            criterion = torch.nn.CrossEntropyLoss()
            val_metrics = {
                "loss": Loss(criterion),
                "mon_loss": Accuracy(),
                "accuracy": Accuracy(),
            }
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
            case PredictionMode.REGRESSION:
                loss = criterion(y_pred, y)
            case PredictionMode.ORDINAL_REGRESSION:
                loss = criterion(y_pred, y, model.num_classes)
                # print(loss.item())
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
            # print(y.to("cpu").detach().squeeze().numpy()[:5], flush=True)
            # print(y_pred.to("cpu").detach().squeeze().numpy()[:5], flush=True)
            match model.prediction_mode:
                case PredictionMode.REGRESSION:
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

    def format_results(prefix, epoch, metrics):
        result = f"{prefix} results [Epoch:{epoch}] Metrics: "
        # print(metrics, flush=True)
        result += ", ".join(f"{k}:{metrics[k]:.3f}" for k in val_metrics.keys())
        return result

    @trainer.on(Events.EPOCH_COMPLETED)
    def log_validation_results(trainer):
        val_evaluator.run(val_loader)
        lcl_print(
            format_results(
                prefix="Validation",
                epoch=trainer.state.epoch,
                metrics=val_evaluator.state.metrics,
            ),
            log_print_mode=LOG_PRINT_MODE,
        )

    if log_progress is True:
        ProgressBar().attach(trainer, ["loss"])

    return trainer, val_evaluator


def log_csv(df, name, folder_name):
    write_dataframe(df=df, path=PT_TMP_CHK_IGNITE.joinpath(name + ".csv"))
    mlflow.log_artifact(PT_TMP_CHK_IGNITE.joinpath(name + ".csv"), folder_name)


def log_list(lst, name, folder_name):
    with open(PT_TMP_CHK_IGNITE.joinpath(name + ".txt"), "w") as outfile:
        outfile.write("\n".join([str(l.relative_to(PT_ROOT)) for l in lst]))
    mlflow.log_artifact(PT_TMP_CHK_IGNITE.joinpath(name + ".txt"), folder_name)


def add_logger(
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
    mlflow.set_experiment(PredictionMode.to_exp_name(prediction_mode, target_exp))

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
        mlf_logger.log_params({f"{name}_transform_keys": dataset.transform_keys})
        aug_list = []
        if dataset.resize is not None:
            aug_list.extend(extract_augs(dataset.resize))
        if dataset.transform is not None:
            aug_list.extend(extract_augs(dataset.transform))
        if dataset.to_tensor is not None:
            aug_list.extend(extract_augs(dataset.to_tensor))
        A.save(A.Compose(aug_list), PT_TMP_CHK_IGNITE.joinpath(name + ".json"))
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
        mlflow.log_metric(
            key="learning_rate",
            value=optimizer.param_groups[0]["lr"],
            step=engine.state.epoch,
        )

    return mlf_logger


def upload_model_to_logger(
    model, mlf_logger, val, val_dataset, log_progress: bool = True
):
    lcl_print("Uploading model...", log_print_mode=LOG_PRINT_MODE)

    # Load best model
    lcl_print(f"  - Loading best model", log_print_mode=LOG_PRINT_MODE)
    state_dict = torch.load(PT_TMP_CHK_IGNITE.joinpath(TMP_IGNITE_CHKPT_NAME))
    model.load_state_dict(state_dict)

    # Store validation dataset predictions
    lcl_print(f"  - Predicting validation dataset", log_print_mode=LOG_PRINT_MODE)
    y_pred = []
    model.eval()
    for batch in DataLoader(dataset=val_dataset, batch_size=128):
        y_pred.extend(
            model.predict(batch["image"].to(get_device())).to("cpu").detach().numpy()
        )
    log_csv(
        val.assign(oiv_pred=y_pred).assign(oiv=lambda x: (x.oiv - 1) // 2),
        "val_res",
        folder_name="datasets",
    )

    # Upload model
    lcl_print(f"  - Uploading model with signature", log_print_mode=LOG_PRINT_MODE)
    test_batch = val_dataset[0]["image"]
    test_batch = test_batch.unsqueeze(0)
    signature = infer_signature(
        model_input=test_batch.numpy(),
        model_output=model(test_batch.to(get_device()))[0].detach().cpu().numpy(),
    )
    log_model(model, "model", signature=signature)


def get_model(run_id) -> OivModel:
    return mlflow.pytorch.load_model(f"runs:/{run_id}/model")


def train_model(
    batch_size: int,
    max_epochs: int,
    data: pd.DataFrame,
    backbone: ModelBackbone = ModelBackbone.SWIN_T_224,
    predicted_vars=["oiv"],
    image_size: int = 224,
    log_interval: int = 20,
    learning_rate: float = 1.5e-4,
    model_run_id: str | None = None,
    early_stoper_patience: int = 4,
    early_stoper_threshold: float = 0.01,
    lr_scheduler_step: int = -1,
    lr_scheduler_gamma: float = 0.9,
    log_progress: bool = True,
    upload_model: bool = True,
    prediction_mode: PredictionMode = PredictionMode.REGRESSION,
    target_exp: str = "OIV",
    stratify_column: str = "strat_col",
    sample_count: int | None = None,
):
    arguments = locals()
    device = get_device()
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
        test_size=0.15,
        random_state=42,
        stratify=data.strat_col if stratify_column in data else data.oiv,
    )
    train_dataset = OivDataset(
        data=train,
        transform_keys=["resize", "train", "normalize", "to_tensor"],
        image_size=image_size,
        prediction_mode=prediction_mode,
        predicted_vars=predicted_vars,
    )
    val_dataset = OivDataset(
        data=val,
        transform_keys=["resize", "normalize", "to_tensor"],
        image_size=image_size,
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
            image_size=image_size,
        ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    trainer, val_evaluator = prepare_trainer(
        model=model,
        optimizer=optimizer,
        val_loader=val_loader,
        log_interval=log_interval,
        log_progress=log_progress,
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
        score_function=raw_score_function,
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
            "prediction_mode": prediction_mode,
            "image_size": image_size,
            "backbone": backbone,
            "predicted_vars": predicted_vars,
            "prediction_mode": prediction_mode,
            "log_interval": log_interval,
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
            mlf_logger=mlf_logger,
            val=val,
            val_dataset=val_dataset,
            log_progress=log_progress,
        )
    # except Exception as e:
    #     run_id = None
    #     try:
    #         mlflow.log_params({"failure_class": type(e).__name__})
    #         mlflow.log_params({"failure_message": str(e)})
    #     except:
    #         pass
    #     lcl_print(f"failure_class: {type(e).__name__}",log_print_mode=LOG_PRINT_MODE)
    #     lcl_print(f"failure_message: {str(e)}",log_print_mode=LOG_PRINT_MODE)
    #     if mlflow.active_run() is not None:
    #         mlflow.end_run(status=RunStatus.to_string(RunStatus.FAILED))
    # else:
    run_id = mlflow.active_run().info.run_id
    mlflow.end_run(status=RunStatus.to_string(RunStatus.FINISHED))
    lcl_print("--> Training ended", log_print_mode=LOG_PRINT_MODE)

    return run_id

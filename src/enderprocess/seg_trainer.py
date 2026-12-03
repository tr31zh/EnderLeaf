import gc
from pathlib import Path

import pandas as pd
import cv2

from sklearn.model_selection import train_test_split

import albumentations as A

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import StepLR

import segmentation_models_pytorch as smp

import ignite
from ignite.engine import Engine, Events
from ignite.metrics import Loss
from ignite.handlers import ModelCheckpoint, EarlyStopping
from ignite.contrib.handlers import global_step_from_engine
from ignite.handlers.tqdm_logger import ProgressBar
import ignite.handlers.mlflow_logger as mlflow_logger
from ignite.handlers.param_scheduler import LRScheduler

import mlflow
from mlflow.models import infer_signature
from mlflow.pytorch import log_model
from mlflow.entities import RunStatus

from src.common.consts import PT_TMP_CHK_IGNITE
from src.common.enums import AugKind, LogPrintMode
from src.enderprocess.ml_utils import get_augmentations, get_device
from src.common.utils_file import write_dataframe
from src.common.utils_train import lcl_print
from src.enderprocess.seg_models import (
    DiscSegmenterNet,
    DiscSegmentationDataset,
    SegmentationEvaluator,
    LOSSES,
)

TMP_IGNITE_CHKPT_NAME = "best_ignite_chkpt.pt"
LOG_PRINT_MODE = LogPrintMode.PRINT


# MARK: Train
def prepare_datasets(
    images: list,
    masks: list,
    batch_size: int,
    image_scale: float,
) -> tuple:
    lcl_print("Creating datasets", log_print_mode=LOG_PRINT_MODE)
    df_ = pd.DataFrame(data={"image": images, "mask": masks})
    train, val = train_test_split(df_, test_size=0.2)

    train_dataset = DiscSegmentationDataset(
        images=train["image"].to_list(),
        masks=train["mask"].to_list(),
        aug_kinds=[
            AugKind.RESIZE,
            AugKind.FLIP,
            AugKind.ROTATE90,
            AugKind.COLOR,
            AugKind.NORMALIZE,
            AugKind.TO_TENSOR,
        ],
        image_scale=image_scale,
    )
    lcl_print("Creating augmentations", log_print_mode=LOG_PRINT_MODE)

    val_dataset = DiscSegmentationDataset(
        images=val["image"].to_list(),
        masks=val["mask"].to_list(),
        aug_kinds=[AugKind.RESIZE, AugKind.NORMALIZE, AugKind.TO_TENSOR],
        image_scale=image_scale,
    )

    lcl_print("Creating dataloaders", log_print_mode=LOG_PRINT_MODE)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_dataset, val_dataset, train_loader, val_loader


def prepare_model(
    architecture: str,
    encoder_name: str,
    model_aug: A.Compose,
    learning_rate: float = 0.01,
    device: str = get_device(),
) -> tuple:
    lcl_print("Creating model", log_print_mode=LOG_PRINT_MODE)
    lcl_print(f"Device used: {get_device()}", log_print_mode=LOG_PRINT_MODE)
    model = DiscSegmenterNet(
        architecture=architecture, encoder_name=encoder_name, transform=model_aug
    ).to(device)

    lcl_print("Optimizer & criterion", log_print_mode=LOG_PRINT_MODE)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = smp.losses.DiceLoss(mode="binary")
    val_metrics = {
        "loss": Loss(criterion),
        "Dice": Loss(smp.losses.DiceLoss(mode="binary")),
        "IoU": Loss(smp.losses.JaccardLoss(mode="binary")),
    }

    return model, criterion, optimizer, val_metrics


def prepare_trainer(
    model,
    criterion,
    optimizer,
    device,
    val_metrics,
    train_loader,
    val_loader,
    log_progress: bool = True,
):
    lcl_print("Adding loops", log_print_mode=LOG_PRINT_MODE)

    def train_step(engine, batch):
        model.train()
        optimizer.zero_grad()
        x, y = batch[0].to(device), batch[1].to(device)
        y_pred = model(x)
        loss = criterion(y_pred, y)
        loss.backward()
        optimizer.step()
        return loss.item()

    trainer = Engine(train_step)

    def validation_step(engine, batch):
        model.eval()
        with torch.no_grad():
            x, y = batch[0].to(device), batch[1].to(device)
            y_pred = model(x)
            return y_pred, y

    val_evaluator = Engine(validation_step)

    # Attach metrics to the evaluators
    for name, metric in val_metrics.items():
        metric.attach(val_evaluator, name)

    lcl_print("Adding events", log_print_mode=LOG_PRINT_MODE)

    @trainer.on(Events.EPOCH_COMPLETED)
    def log_validation_results(trainer):
        val_evaluator.run(val_loader)
        metrics = val_evaluator.state.metrics
        lcl_print(
            f"Validation Results - Epoch[{trainer.state.epoch}] -> Dice: {metrics['Dice']:.5f} IoU: {metrics['IoU']:.5f}",
            log_print_mode=LOG_PRINT_MODE,
        )

    @trainer.on(Events.EPOCH_COMPLETED)
    def memory_fixes(trainer):
        if device == "mps" and torch.backends.mps.is_built() is True:
            torch.mps.empty_cache()
            torch.clear_autocast_cache()

    if log_progress is True:
        ProgressBar().attach(trainer, output_transform=lambda x: {"loss": x})
        ProgressBar().attach(val_evaluator)

    return trainer, val_evaluator


# Score function to return current value of any metric we defined above in val_metrics
def score_function(engine):
    return -engine.state.metrics["loss"]


def add_checkpoint_saving(
    trainer,
    model,
    val_evaluator,
    checkpoints_n_saved: int = 1,
    score_function=score_function,
):
    lcl_print("Checkpoint saving", log_print_mode=LOG_PRINT_MODE)
    # Checkpoint to store n_saved best models wrt score function
    PT_TMP_CHK_IGNITE.joinpath(TMP_IGNITE_CHKPT_NAME).unlink(missing_ok=True)
    model_checkpoint = ModelCheckpoint(
        PT_TMP_CHK_IGNITE,
        n_saved=checkpoints_n_saved,
        filename_pattern=TMP_IGNITE_CHKPT_NAME,
        score_function=score_function,
        score_name="accuracy",
        global_step_transform=global_step_from_engine(
            trainer
        ),  # helps fetch the trainer's state
        require_empty=False,
    )

    # Save the model after every epoch of val_evaluator is completed
    val_evaluator.add_event_handler(
        Events.COMPLETED, model_checkpoint, {"model": model}
    )


def add_early_stopper(
    trainer,
    val_evaluator,
    score_function=score_function,
    early_stoper_patience: int = 10,
    early_stoper_min_delta: float = 0,
):
    lcl_print("Early stopper", log_print_mode=LOG_PRINT_MODE)

    early_stopper = EarlyStopping(
        patience=early_stoper_patience,
        score_function=score_function,
        min_delta=early_stoper_min_delta,
        trainer=trainer,
    )
    val_evaluator.add_event_handler(Events.COMPLETED, early_stopper)


def add_lr_scheduler(trainer, optimizer, step_size: int, gamma: float):
    lcl_print("LR scheduler", log_print_mode=LOG_PRINT_MODE)
    trainer.add_event_handler(
        Events.EPOCH_COMPLETED,
        LRScheduler(StepLR(optimizer, step_size=step_size, gamma=gamma)),
    )


def log_csv(df, name, folder_name):
    write_dataframe(df=df, path=PT_TMP_CHK_IGNITE.joinpath(name + ".csv"))
    mlflow.log_artifact(PT_TMP_CHK_IGNITE.joinpath(name + ".csv"), folder_name)


def add_logger(
    trainer,
    model: DiscSegmenterNet,
    logged_params,
    optimizer,
    train: DiscSegmentationDataset,
    val: DiscSegmentationDataset,
    val_evaluator,
):
    lcl_print("Creating logger", log_print_mode=LOG_PRINT_MODE)
    # Set experiment
    mlflow.set_experiment("LD_SEGMENT")

    # Define a Tensorboard logger
    mlf_logger = mlflow_logger.MLflowLogger()
    # Log experiment parameters:
    mlf_logger.log_params(logged_params)

    # Log CSVs
    log_csv(train.to_dataframe(), "train", folder_name="datasets")
    log_csv(val.to_dataframe(), "val", folder_name="datasets")

    # Log Augmentations
    for aug, name in zip([train.transform, val.transform], ["train", "val"]):
        A.save(aug, PT_TMP_CHK_IGNITE.joinpath(name + ".json"))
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
        val_evaluator,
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

    @trainer.on(Events.EPOCH_COMPLETED)
    def log_prediction_demo(engine):
        mlflow.log_image(
            image=model.demo_probabilities([val.raw_image(i) for i in range(4)]),
            artifact_file=f"images/epoch_{engine.state.epoch}_demo.png",
        )

    return mlf_logger


def upload_model_to_logger(
    model: DiscSegmenterNet,
    mlf_logger: mlflow_logger.MLflowLogger,
    scale: int,
    val_dataset: DiscSegmentationDataset,
    device: str = get_device(),
    log_progress: bool = True,
):
    lcl_print("Uploading model", log_print_mode=LOG_PRINT_MODE)
    state_dict = torch.load(PT_TMP_CHK_IGNITE.joinpath(TMP_IGNITE_CHKPT_NAME))
    model.load_state_dict(state_dict)

    model.set_threshold(dataset=val_dataset, silent=log_progress is False)
    lcl_print(f"Set threshold at: {model.threshold:.4f}", log_print_mode=LOG_PRINT_MODE)

    log_csv(val_dataset.to_dataframe(), "val_full", folder_name="datasets")
    lcl_print("Performing validation", log_print_mode=LOG_PRINT_MODE)
    eval_dict = SegmentationEvaluator(
        model,
        transform=A.Compose(
            A.Resize(
                height=32 * scale,
                width=32 * scale,
                interpolation=cv2.INTER_NEAREST,
            )
        ),
    ).evaluate(
        image_paths=val_dataset.images,
        mask_paths=val_dataset.masks,
        silent=log_progress is False,
    )
    for k, v in eval_dict.items():
        if "mean" in k or "max" in k or "min" in k:
            mlf_logger.log_metric(f"final_{k}", v)

    lcl_print("Uploading datasets", log_print_mode=LOG_PRINT_MODE)
    log_csv(
        df=pd.DataFrame(
            data={"image_name": [Path(f).name for f in eval_dict["image_name"]]}
            | {k: eval_dict[k] for k in LOSSES.keys()}
        ),
        name="eval_data",
        folder_name="metrics",
    )

    mlflow.log_image(
        model.demo_prediction([val_dataset.raw_image(i) for i in range(4)]),
        artifact_file="images/final_demo.png",
    )

    test_batch, _ = val_dataset[0]
    test_batch = test_batch.unsqueeze(0)
    log_model(
        pytorch_model=model,
        name="model",
        signature=infer_signature(
            model_input=test_batch.numpy(),
            model_output=model(test_batch.to(device)).detach().cpu().numpy(),
        ),
        input_example=test_batch.to(device),
        serialization_format="pickle",
    )
    mlf_logger.log_params(model.to_logger())
    mlf_logger.log_metrics(
        {k: v for k, v in eval_dict.items() if "mean" in k or "min" in k or "max" in k}
    )


def train_model(
    images: list,
    masks: list,
    batch_size: int = 64,
    max_epochs: int = 1000,
    architecture: str = "Unet",
    encoder_name: str = "resnet34",
    scale: int = 32,
    checkpoints_n_saved: int = 1,
    learning_rate: float = 0.01,
    early_stoper_patience: int = 10,
    early_stoper_min_delta: float = 0,
    lr_scheduler_step: int = -1,
    lr_scheduler_gamma: float = 0.9,
    log_progress: bool = True,
) -> DiscSegmenterNet:
    lcl_print("Train arguments:", log_print_mode=LOG_PRINT_MODE)
    arguments = locals()
    device = get_device()
    for k, v in arguments.items():
        if (
            isinstance(v, pd.DataFrame)
            or isinstance(v, pd.DataFrame)
            or isinstance(v, list)
        ):
            lcl_print(f"  - {k}: {len(v)}", log_print_mode=LOG_PRINT_MODE)
        else:
            lcl_print(f"  - {k}: {v}", log_print_mode=LOG_PRINT_MODE)

    # Create datasets
    train_dataset, val_dataset, train_loader, val_loader = prepare_datasets(
        images=images, masks=masks, batch_size=batch_size, image_scale=scale
    )

    # Prepare model
    model, criterion, optimizer, val_metrics = prepare_model(
        architecture=architecture,
        encoder_name=encoder_name,
        model_aug=get_augmentations(
            kinds=[AugKind.RESIZE, AugKind.NORMALIZE, AugKind.TO_TENSOR],
            size=scale * 32,
        ),
        learning_rate=learning_rate,
        device=device,
    )

    # Prepare trainer
    trainer, val_evaluator = prepare_trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        val_metrics=val_metrics,
        train_loader=train_loader,
        val_loader=val_loader,
        log_progress=log_progress,
    )

    # Checkpoint saver
    add_checkpoint_saving(
        trainer=trainer,
        model=model,
        val_evaluator=val_evaluator,
        checkpoints_n_saved=checkpoints_n_saved,
        score_function=score_function,
    )

    # Add LR scheduler
    if lr_scheduler_step > 0:
        add_lr_scheduler(
            trainer=trainer,
            optimizer=optimizer,
            step_size=lr_scheduler_step,
            gamma=lr_scheduler_gamma,
        )

    # Add early stopper
    add_early_stopper(
        trainer=trainer,
        val_evaluator=val_evaluator,
        score_function=score_function,
        early_stoper_patience=early_stoper_patience,
        early_stoper_min_delta=early_stoper_min_delta,
    )

    try:
        # Add logger
        mlf_logger = add_logger(
            trainer=trainer,
            model=model,
            logged_params={
                "batch_size": batch_size,
                "model": model.__class__.__name__,
                "pytorch version": torch.__version__,
                "ignite version": ignite.__version__,
                "cuda version": torch.version.cuda,
                "mlflow version": mlflow.__version__,
                "dataset": "PST",
                "max epochs": max_epochs,
                "scale": scale,
                "checkpoints_n_saved": checkpoints_n_saved,
                "device": device,
                "learning_rate": learning_rate,
                "early_stoper_patience": early_stoper_patience,
                "early_stoper_min_delta": early_stoper_min_delta,
                "lr_scheduler_step": lr_scheduler_step,
                "lr_scheduler_gamma": lr_scheduler_gamma,
                "optimizer": type(optimizer).__name__,
                "criterion": type(criterion).__name__,
                "architecture": architecture,
                "encoder_name": encoder_name,
                "log_progress": log_progress,
            },
            optimizer=optimizer,
            train=train_dataset,
            val=val_dataset,
            val_evaluator=val_evaluator,
        )

        # Train model
        lcl_print("Training model", log_print_mode=LOG_PRINT_MODE)
        trainer.run(train_loader, max_epochs=max_epochs)
        # model.set_threshold(dataset=val_dataset, silent=log_progress is False)

        # Upload model
        upload_model_to_logger(
            model=model,
            mlf_logger=mlf_logger,
            scale=scale,
            val_dataset=val_dataset,
            device=device,
            log_progress=log_progress,
        )
    except Exception as e:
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


def get_model(run_id) -> DiscSegmenterNet:
    return mlflow.pytorch.load_model(f"runs:/{run_id}/model")

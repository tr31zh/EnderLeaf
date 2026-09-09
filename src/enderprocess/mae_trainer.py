import random
import pickle

import pandas as pd

from sklearn.model_selection import train_test_split

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import StepLR

import torchvision
import torchvision.transforms.functional as ttf

import albumentations as A

import ignite
from ignite.engine import Engine, Events
from ignite.metrics import MeanSquaredError, Loss, RunningAverage
from ignite.handlers import ModelCheckpoint, EarlyStopping
from ignite.contrib.handlers import global_step_from_engine
from ignite.handlers.tqdm_logger import ProgressBar
import ignite.handlers.mlflow_logger as mlflow_logger
from ignite.handlers.param_scheduler import LRScheduler
from ignite.handlers import FastaiLRFinder

import mlflow
from mlflow.models import infer_signature
from mlflow.pytorch import log_model
from mlflow.entities import RunStatus

from src.consts import PT_TMP_CHK_IGNITE, TMP_IGNITE_CHKPT_NAME, PT_ROOT
from src.ml_utils import get_device, get_augmentation, MaeDataset
from src.file_utils import write_dataframe
from src.tools import lcl_print
from src.draw import mae_demo_one_image
from src.image import to_cv, concat_tile_resize
from src.models import MaskedAutoencoderViT, MaeMSELoss


def score_function(engine):
    return -engine.state.metrics["loss"]


def prepare_trainer(
    model,
    optimizer,
    val_loader,
    demo_loader: DataLoader,
    log_progress: bool = True,
):
    lcl_print("Adding loops")

    device = get_device()
    f_mse_loss = MaeMSELoss()

    def mse_loss(pred_target, mask):
        return f_mse_loss(pred_target, mask)  # .sum(-1).mean()

    def train_step(engine, batch):
        model.train()
        optimizer.zero_grad()
        x = batch.to(device)
        pred_target, mask = model(x)

        loss = mse_loss(pred_target, mask)
        loss.backward()

        optimizer.step()

        return loss.item()

    trainer = Engine(train_step)
    RunningAverage(output_transform=lambda x: x).attach(trainer, "loss")

    def validation_step(engine, batch):
        model.eval()
        with torch.no_grad():
            x = batch.to(device)
            pred_target, mask = model(x)
        return pred_target, mask

    evaluator = Engine(validation_step)

    # Attach metrics to the evaluators
    Loss(mse_loss, output_transform=lambda x: [x[0], x[1]]).attach(evaluator, "loss")

    lcl_print("Adding events")

    @trainer.on(Events.EPOCH_COMPLETED)
    def print_trainer_logs(engine):
        avg_loss = engine.state.metrics["loss"]
        lcl_print(f"Trainer - Epoch[{engine.state.epoch}] -> Loss: {avg_loss:.3f}")

    @trainer.on(Events.EPOCH_COMPLETED)
    def log_validation_results(trainer):
        evaluator.run(val_loader)
        metrics = evaluator.state.metrics
        lcl_print(
            f"Validation - Epoch[{trainer.state.epoch}] -> Loss: {metrics['loss']:.3f}"
        )

    @trainer.on(Events.EPOCH_COMPLETED)
    def push_sample_images(trainer):
        mlflow.log_figure(
            mae_demo_one_image(next(iter(demo_loader)).to(device), model),
            artifact_file=f"epoch_figures/epoch_{trainer.state.epoch}.jpg",
        )

    if log_progress is True:
        ProgressBar().attach(trainer, ["loss"])

    return trainer, evaluator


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
    train_dataset,
    val_dataset,
    demo_dataset,
    evaluator,
    target_exp: str,
):
    lcl_print("Creating logger")
    # Set experiment
    mlflow.set_experiment(target_exp)

    # Define a Tensorboard logger
    mlf_logger = mlflow_logger.MLflowLogger()
    # Log experiment parameters:
    mlf_logger.log_params(logged_params)

    # Log CSVs & images
    for ds, name in zip(
        [train_dataset, val_dataset, demo_dataset], ["train", "val", "demo"]
    ):
        log_csv(ds.data, name, folder_name="datasets")
        log_list(ds.images, name, folder_name="images")

    # Log Augmetations
    for aug, name in zip(
        [train_dataset.transform, val_dataset.transform], ["train", "val"]
    ):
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
    lcl_print("Uploading model")
    state_dict = torch.load(PT_TMP_CHK_IGNITE.joinpath(TMP_IGNITE_CHKPT_NAME))
    model.load_state_dict(state_dict)

    test_batch = val_dataset[0]
    test_batch = test_batch.unsqueeze(0)
    signature = infer_signature(
        model_input=test_batch.numpy(),
        model_output=model(test_batch.to(get_device()))[0].detach().cpu().numpy(),
    )
    log_model(model, "model", signature=signature)


def get_model(run_id) -> MaskedAutoencoderViT:
    return mlflow.pytorch.load_model(f"runs:/{run_id}/model")


def train_model(
    batch_size: int,
    max_epochs: int,
    images: list,
    data: pd.DataFrame,
    image_kind: str,
    inat_ratio: float = 0,
    learning_rate: float = 1.5e-4,
    img_size=224,
    patch_size=16,
    in_chans=3,
    embed_dim=1024,
    depth=24,
    num_heads=16,
    decoder_embed_dim=512,
    decoder_depth=8,
    decoder_num_heads=16,
    mlp_ratio=4.0,
    norm_layer=nn.LayerNorm,
    norm_pix_loss=False,
    model_run_id: str | None = None,
    early_stoper_patience: int = 10,
    early_stoper_min_delta: float = 0,
    lr_scheduler_step: int = -1,
    lr_scheduler_gamma: float = 0.9,
    log_progress: bool = True,
    upload_model: bool = True,
    model_mode: str = "vae",
    target_exp: str = "MAE_VIT",
    demo_count:int=10,
):
    arguments = locals()
    device = get_device()
    lcl_print("Train arguments:")
    for k, v in arguments.items():
        lcl_print(f"  - {k}: {v}")

    lcl_print("Build Datasets, Dalaloaders & Augmentations")
    train_aug = get_augmentation(
        kinds=["resize", "train", "normalize", "to_tensor"], size=img_size
    )
    val_aug = get_augmentation(
        kinds=["resize", "normalize", "to_tensor"], size=img_size
    )
    train, val = train_test_split(images, test_size=0.3, random_state=42)
    train_dataset = MaeDataset(
        images=train, data=data, transform=train_aug, inat_ratio=inat_ratio
    )
    val_dataset = MaeDataset(images=val, data=data, transform=val_aug)
    demo_dataset = MaeDataset(
        images=random.sample(val, min(demo_count, len(val))),
        data=data,
        transform=val_aug,
        inat_ratio=inat_ratio,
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
    demo_loader = DataLoader(
        dataset=demo_dataset, batch_size=10, pin_memory=device != "mps"
    )

    lcl_print(f"Device used: {device}")
    lcl_print("Creating model")
    if model_run_id is not None:
        model = get_model(run_id=model_run_id).to(device)
    else:
        model = MaskedAutoencoderViT(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            decoder_num_heads=decoder_num_heads,
            decoder_embed_dim=decoder_embed_dim,
            decoder_depth=decoder_depth,
            mlp_ratio=mlp_ratio,
            norm_layer=norm_layer,
            norm_pix_loss=norm_pix_loss,
        ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    trainer, evaluator = prepare_trainer(
        model=model,
        optimizer=optimizer,
        demo_loader=demo_loader,
        val_loader=val_loader,
        log_progress=log_progress,
    )

    lcl_print("Checkpoint saving")
    # Checkpoint to store n_saved best models wrt score function
    PT_TMP_CHK_IGNITE.joinpath(TMP_IGNITE_CHKPT_NAME).unlink(missing_ok=True)
    model_checkpoint = ModelCheckpoint(
        PT_TMP_CHK_IGNITE,
        n_saved=1,
        filename_pattern=TMP_IGNITE_CHKPT_NAME,
        score_function=(score_function),
        score_name="accuracy",
        global_step_transform=global_step_from_engine(
            trainer
        ),  # helps fetch the trainer's state
        require_empty=False,
    )
    # Save the model after every epoch of val_evaluator is completed
    evaluator.add_event_handler(Events.COMPLETED, model_checkpoint, {"model": model})

    lcl_print("Early stopper")
    early_stopper = EarlyStopping(
        patience=early_stoper_patience,
        score_function=score_function,
        min_delta=early_stoper_min_delta,
        trainer=trainer,
    )
    evaluator.add_event_handler(Events.COMPLETED, early_stopper)

    if lr_scheduler_step > 0:
        lcl_print("LR scheduler")
        trainer.add_event_handler(
            Events.EPOCH_COMPLETED,
            LRScheduler(
                StepLR(optimizer, step_size=lr_scheduler_step, gamma=lr_scheduler_gamma)
            ),
        )
    else:
        lcl_print("Skipping LR scheduler")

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
            "image_kind": image_kind,
            "inat_ratio": inat_ratio,
            "demo_count": demo_count,
            "max epochs": max_epochs,
            "train_data_size": len(images),
            "learning_rate": learning_rate,
            "early_stoper_patience": early_stoper_patience,
            "early_stoper_min_delta": early_stoper_min_delta,
            "lr_scheduler_step": lr_scheduler_step,
            "lr_scheduler_gamma": lr_scheduler_gamma,
            "optimizer": type(optimizer).__name__,
            "log_progress": log_progress,
            "upload_model": upload_model,
            "model_mode": model_mode,
            "img_size": img_size,
            "patch_size": patch_size,
            "in_chans": in_chans,
            "embed_dim": embed_dim,
            "depth": depth,
            "num_heads": num_heads,
            "decoder_num_heads": decoder_num_heads,
            "decoder_embed_dim": decoder_embed_dim,
            "decoder_depth": decoder_depth,
            "mlp_ratio": mlp_ratio,
            "norm_layer": norm_layer,
            "norm_pix_loss": norm_pix_loss,
        },
        optimizer=optimizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        demo_dataset=demo_dataset,
        evaluator=evaluator,
        target_exp=target_exp,
    )

    # Train model
    lcl_print("Training model")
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
    #     lcl_print(f"failure_class: {type(e).__name__}")
    #     lcl_print(f"failure_message: {str(e)}")
    #     if mlflow.active_run() is not None:
    #         mlflow.end_run(status=RunStatus.to_string(RunStatus.FAILED))
    # else:
    run_id = mlflow.active_run().info.run_id
    mlflow.end_run(status=RunStatus.to_string(RunStatus.FINISHED))
    lcl_print("--> Training ended")

    return run_id

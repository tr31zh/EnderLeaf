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

from src.common.consts import PT_TMP_CHK_IGNITE, TMP_IGNITE_CHKPT_NAME, PT_ROOT
from src.enderprocess.ml_utils import get_device, MaeDataset
from src.common.utils_file import write_dataframe
from src.common.utils_train import lcl_print
from src.common.plotting import mae_demo_one_image
from src.common.image_proc import to_cv
from src.common.draw_primitives import concat_tile_resize
from src.enderprocess.mae_models import MaskedAutoencoderViT, MaeMSELoss


def score_function(engine):
    """Return the negated loss as the checkpoint score.

    Args:
        engine: The ignite engine to read metrics from.

    Returns:
        float: The negated loss value.
    """
    return -engine.state.metrics["loss"]


def prepare_trainer(
    model,
    optimizer,
    val_loader,
    demo_loader: DataLoader,
    log_progress: bool = True,
):
    """Build the training and validation ignite engines for MAE.

    Args:
        model: The masked autoencoder model to train.
        optimizer: The optimizer.
        val_loader: Validation dataloader.
        demo_loader (DataLoader): Demo dataloader for sample images.
        log_progress (bool, optional): Enable progress bars. Defaults to True.

    Returns:
        tuple: The trainer and validation evaluator engines.
    """
    lcl_print("Adding loops")

    device = get_device()
    f_mse_loss = MaeMSELoss()

    def mse_loss(pred_target, mask):
        """Compute the masked MSE loss for a batch.

        Args:
            pred_target: A tuple of (predictions, targets).
            mask: Binary mask of removed patches.

        Returns:
            The masked MSE loss value.
        """
        return f_mse_loss(pred_target, mask)  # .sum(-1).mean()

    def train_step(engine, batch):
        """Run a single training step.

        Args:
            engine: The ignite training engine.
            batch: The image batch.

        Returns:
            float: The training loss value.
        """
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
        """Run a single validation step.

        Args:
            engine: The ignite validation engine.
            batch: The image batch.

        Returns:
            tuple: The (predictions, targets) and mask.
        """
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
        """Print the training loss after each epoch.

        Args:
            engine: The ignite training engine.
        """
        avg_loss = engine.state.metrics["loss"]
        lcl_print(f"Trainer - Epoch[{engine.state.epoch}] -> Loss: {avg_loss:.3f}")

    @trainer.on(Events.EPOCH_COMPLETED)
    def log_validation_results(trainer):
        """Run validation and log the epoch loss.

        Args:
            trainer: The training engine.
        """
        evaluator.run(val_loader)
        metrics = evaluator.state.metrics
        lcl_print(
            f"Validation - Epoch[{trainer.state.epoch}] -> Loss: {metrics['loss']:.3f}"
        )

    @trainer.on(Events.EPOCH_COMPLETED)
    def push_sample_images(trainer):
        """Log a sample reconstruction figure after each epoch.

        Args:
            trainer: The training engine.
        """
        mlflow.log_figure(
            mae_demo_one_image(next(iter(demo_loader)).to(device), model),
            artifact_file=f"epoch_figures/epoch_{trainer.state.epoch}.jpg",
        )

    if log_progress is True:
        ProgressBar().attach(trainer, ["loss"])

    return trainer, evaluator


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
    trainer,
    logged_params,
    optimizer,
    train_dataset,
    val_dataset,
    demo_dataset,
    evaluator,
    target_exp: str,
):
    """Create and attach the MLflow logger to the engines.

    Args:
        trainer: The training engine.
        logged_params: Experiment parameters to log.
        optimizer: The optimizer.
        train_dataset: Training dataset.
        val_dataset: Validation dataset.
        demo_dataset: Demo dataset.
        evaluator: The validation evaluator.
        target_exp (str): The target experiment name.

    Returns:
        MLflowLogger: The configured MLflow logger.
    """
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
    model, mlf_logger, val, val_dataset, log_progress: bool = True
):
    """Upload the trained model and its signature to MLflow.

    Args:
        model: The trained model.
        mlf_logger (MLflowLogger): The MLflow logger.
        val: Validation dataframe.
        val_dataset: Validation dataset.
        log_progress (bool, optional): Enable progress feedback.
            Defaults to True.
    """
    lcl_print("Uploading model")
    state_dict = torch.load(PT_TMP_CHK_IGNITE.joinpath(TMP_IGNITE_CHKPT_NAME))
    model.load_state_dict(state_dict)

    test_batch = val_dataset[0]
    test_batch = test_batch.unsqueeze(0)
    log_model(
        model=model,
        name="model",
        signature=infer_signature(
            model_input=test_batch.numpy(),
            model_output=model(test_batch.to(get_device()))[0].detach().cpu().numpy(),
        ),
        input_example=test_batch.to(get_device()),
        serialization_format="pickle",
    )


def get_model(run_id) -> MaskedAutoencoderViT:
    """Load a trained MAE model from a MLflow run.

    Args:
        run_id: The MLflow run id.

    Returns:
        MaskedAutoencoderViT: The loaded model.
    """
    return mlflow.pytorch.load_model(f"runs:/{run_id}/model")


def train_model(
    batch_size: int,
    max_epochs: int,
    data: pd.DataFrame,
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
    demo_count: int = 10,
):
    """Train a masked autoencoder model and log the run to MLflow.

    Args:
        batch_size (int): Batch size for training and validation.
        max_epochs (int): Maximum number of training epochs.
        data (pd.DataFrame): The dataset to train on.
        learning_rate (float, optional): Optimizer learning rate.
            Defaults to 1.5e-4.
        img_size (int, optional): Input image size. Defaults to 224.
        patch_size (int, optional): Patch size. Defaults to 16.
        in_chans (int, optional): Input channels. Defaults to 3.
        embed_dim (int, optional): Encoder embedding dimension.
            Defaults to 1024.
        depth (int, optional): Encoder depth. Defaults to 24.
        num_heads (int, optional): Encoder attention heads. Defaults to 16.
        decoder_embed_dim (int, optional): Decoder embedding dimension.
            Defaults to 512.
        decoder_depth (int, optional): Decoder depth. Defaults to 8.
        decoder_num_heads (int, optional): Decoder attention heads.
            Defaults to 16.
        mlp_ratio (float, optional): MLP hidden ratio. Defaults to 4.0.
        norm_layer (callable, optional): Normalization layer.
            Defaults to nn.LayerNorm.
        norm_pix_loss (bool, optional): Normalize pixel targets.
            Defaults to False.
        model_run_id (str | None, optional): Resume from a run id.
            Defaults to None.
        early_stoper_patience (int, optional): Early-stopping patience.
            Defaults to 10.
        early_stoper_min_delta (float, optional): Early-stopping min delta.
            Defaults to 0.
        lr_scheduler_step (int, optional): LR scheduler step. Use -1 to disable.
            Defaults to -1.
        lr_scheduler_gamma (float, optional): LR scheduler gamma.
            Defaults to 0.9.
        log_progress (bool, optional): Enable progress bars. Defaults to True.
        upload_model (bool, optional): Upload the model to MLflow.
            Defaults to True.
        model_mode (str, optional): Model mode. Defaults to "vae".
        target_exp (str, optional): Target experiment name. Defaults to "MAE_VIT".
        demo_count (int, optional): Number of demo samples. Defaults to 10.

    Returns:
        str: The MLflow run id.
    """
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
    train, val = train_test_split(
        data, test_size=0.3, random_state=42, stratify=data.oiv
    )
    train_dataset = MaeDataset(data=train, transform=train_aug)
    val_dataset = MaeDataset(data=val, transform=val_aug)
    demo_dataset = MaeDataset(
        data=val.sample(n=min(demo_count, len(val))), transform=val_aug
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
            "demo_count": demo_count,
            "max epochs": max_epochs,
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

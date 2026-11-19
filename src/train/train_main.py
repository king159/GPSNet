import os
import time
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from omegaconf import OmegaConf
from safetensors.torch import load_file
from tqdm.auto import tqdm

from src.data.data_reader import get_dataloader
from src.evaluation.evaluator import SpatialEvaluator, eval_spatial
from src.models.model_factory import get_model_by_name
from src.train.train_one_step import train_one_step
from src.utils.logger import setup_logger
from src.utils.train_utils import (
    AverageMeter,
    get_config,
    get_lr_scheduler,
    get_optimizer,
    save_checkpoint,
)


def main():
    config = get_config()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if config.get("benchmark", False):
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

    torch.set_float32_matmul_precision("medium")

    output_dir = config.experiment.output_dir
    os.makedirs(output_dir, exist_ok=True)
    config.experiment.logging_dir = os.path.join(output_dir, "logs")

    # Whether logging to Wandb or Tensorboard.
    tracker = "tensorboard"
    if config.training.enable_wandb:
        tracker = "wandb"
        try:
            import wandb  # noqa
        except ImportError:
            raise ImportError("Please install wandb to use it for logging.")

    accelerator = Accelerator(
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        mixed_precision=config.training.mixed_precision,
        log_with=tracker,
        project_dir=config.experiment.logging_dir,
        split_batches=False,
    )
    logger = setup_logger(
        name="GPSNet",
        log_level="INFO",
        output_file=f"{output_dir}/log{accelerator.process_index}.txt",
    )

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        accelerator.init_trackers(
            project_name=config.experiment.project,
            config=OmegaConf.to_container(config, resolve=True),
            init_kwargs={
                "wandb": {
                    "name": config.experiment.name + time.strftime("-%Y%m%d-%H%M%S"),
                }
            },
        )
        config_path = Path(output_dir) / "config.yaml"
        logger.info(f"Saving config to {config_path}")
        OmegaConf.save(config, config_path)
        logger.info(f"Config:\n{OmegaConf.to_yaml(config)}")

    # If passed along, set the training seed now.
    if config.training.seed is not None:
        set_seed(config.training.seed, device_specific=True)

    accelerator.wait_for_everyone()

    # construct model, optimizer, lr_scheduler, dataloader

    train_dataloader = get_dataloader(config.dataset, is_train=True)

    test_dataloader = get_dataloader(config.dataset, is_train=False)
    model = get_model_by_name(config)
    if getattr(config.model, "gradient_checkpointing", False):
        model.enable_gradient_checkpointing()
    logger.info(
        f"Total parameters: {sum(p.numel() for p in model.parameters()) / 1_000_000:.1f}M  params"
        + f" in {config.model.name}"
    )

    optimizer = get_optimizer(model.parameters(), **config.optimizer)
    lr_scheduler = get_lr_scheduler(optimizer, **config.lr_scheduler)
    evaluator = SpatialEvaluator(num_labels=len(train_dataloader.dataset.multi_labels))
    evaluator.to(accelerator.device)
    evaluator.eval()
    if config.experiment.get("checkpoint_path", None) is not None:
        logger.info(f"Loading model from {config.experiment.checkpoint_path}")
        state_dict = load_file(config.experiment.checkpoint_path, device="cpu")
        model.load_state_dict(state_dict)
    model, optimizer, train_dataloader = accelerator.prepare(
        model,
        optimizer,
        train_dataloader,
    )
    # model = torch.compile(model)
    num_train_epochs = config.training.epoch

    # Start training.
    logger.info("***** Running training *****")
    logger.info(f"  Num training epochs = {config.training.epoch}")
    logger.info(f"  Gradient Accumulation steps = {config.training.gradient_accumulation_steps}")
    logger.info(f"  Instantaneous batch size per gpu = {config.dataset.per_gpu_batch_size}")
    logger.info(
        f"""  Total train batch size (w. parallel, distributed & accumulation) = {
            (
                config.dataset.per_gpu_batch_size
                * accelerator.num_processes
                * config.training.gradient_accumulation_steps
            )
        }"""
    )
    global_step = 0
    model.train()
    batch_time_meter = AverageMeter()
    data_time_meter = AverageMeter()
    end = time.time()
    for current_epoch in range(num_train_epochs):
        for batch in tqdm(
            train_dataloader,
            desc=f"Training epoch {current_epoch}",
            disable=not accelerator.is_main_process,
            unit="batch",
        ):
            data_time_meter.update(time.time() - end)
            logs = train_one_step(
                config=config,
                batch=batch,
                optimizer=optimizer,
                model=model,
                lr_scheduler=lr_scheduler,
                accelerator=accelerator,
                global_step=global_step,
            )
            if accelerator.sync_gradients:
                batch_time_meter.update(time.time() - end)
                end = time.time()

            if (global_step + 1) % config.experiment.log_every == 0:
                samples_per_second_per_gpu = (
                    config.training.gradient_accumulation_steps
                    * config.dataset.per_gpu_batch_size
                    / batch_time_meter.val
                )
                lr = lr_scheduler.get_last_lr()[0]
                logger.info(
                    f"Data (t): {data_time_meter.val:0.4f}, {samples_per_second_per_gpu:0.2f}/s/gpu "
                    f"Batch (t): {batch_time_meter.val:0.4f} "
                    f"LR: {lr:0.6f} "
                    f"Step: {global_step + 1} "
                    f"Loss: {logs['train/loss']:0.4f} "
                )
                new_logs = {
                    "lr": lr,
                    "lr/generator": lr,
                    "samples/sec/gpu": samples_per_second_per_gpu,
                    "time/data_time": data_time_meter.val,
                    "time/batch_time": batch_time_meter.val,
                }
                logs.update(new_logs)
                accelerator.log(logs, step=global_step + 1)

                # Reset batch / data time meters per log window.
                batch_time_meter.reset()
                data_time_meter.reset()

            # Save model checkpoint.
            if (global_step + 1) % config.experiment.save_every == 0:
                save_checkpoint(
                    model,
                    config.experiment.output_dir,
                    accelerator,
                    global_step + 1,
                    logger=logger,
                )
                # Wait for everyone to save their checkpoint.
                accelerator.wait_for_everyone()

            # evaluation
            if (global_step + 1) % config.experiment.eval_every == 0:
                logger.info("Computing metrics on the validation set.")
                eval_spatial(
                    config=config,
                    model=model,
                    test_dataloader=test_dataloader,
                    accelerator=accelerator,
                    evaluator=evaluator,
                    logger=logger,
                    step=global_step,
                )
                accelerator.wait_for_everyone()
            global_step += 1
    # do an evaluation and save the final model
    save_checkpoint(
        model,
        config.experiment.output_dir,
        accelerator,
        global_step + 1,
        logger=logger,
    )
    # Wait for everyone to save their checkpoint.
    accelerator.wait_for_everyone()
    logger.info("Computing metrics on the validation set.")
    eval_spatial(
        config=config,
        model=model,
        test_dataloader=test_dataloader,
        accelerator=accelerator,
        evaluator=evaluator,
        logger=logger,
        step=global_step,
    )


if __name__ == "__main__":
    main()

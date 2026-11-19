import os
import time

import torch
from accelerate import Accelerator
from omegaconf import OmegaConf
from safetensors.torch import load_file

from src.data.data_reader import get_dataloader
from src.evaluation.evaluator import SpatialEvaluator, eval_spatial
from src.models.model_factory import get_model_by_name
from src.utils.logger import setup_logger
from src.utils.train_utils import get_config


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

    accelerator = Accelerator(
        mixed_precision=config.training.mixed_precision,
    )
    logger = setup_logger(
        name="GPSNet_EVAL",
        log_level="INFO",
        output_file=f"{output_dir}/eval_log{accelerator.process_index}.txt",
    )

    if accelerator.is_main_process:
        logger.info(f"Config:\n{OmegaConf.to_yaml(config)}")

    accelerator.wait_for_everyone()

    # construct model, dataloader, and evaluator
    # freeze batch size to 1 for evaluation
    if config.model.name == "point_transformer":
        config.dataset.val_per_gpu_batch_size = 2
    else:
        config.dataset.val_per_gpu_batch_size = 1
    test_dataloader = get_dataloader(config.dataset, is_train=False)
    model = get_model_by_name(config)

    if config.experiment.get("checkpoint_path"):
        logger.info(f"Loading model from {config.experiment.checkpoint_path}")
        # Load state dict on CPU to avoid issues with different devices
        state_dict = load_file(config.experiment.checkpoint_path, device="cpu")
        model.load_state_dict(state_dict)
    else:
        logger.warning("No checkpoint path provided for evaluation. Using a randomly initialized model.")

    evaluator = SpatialEvaluator(num_labels=len(test_dataloader.dataset.multi_labels))

    model, test_dataloader = accelerator.prepare(model, test_dataloader)
    evaluator = evaluator.to(accelerator.device)

    logger.info("***** Running Evaluation *****")
    start_time = time.time()
    eval_spatial(
        config=config,
        model=model,
        test_dataloader=test_dataloader,
        accelerator=accelerator,
        evaluator=evaluator,
        logger=logger,
        step=0,  # A single evaluation run, step can be 0
    )

    logger.info("***** Evaluation Finished *****")
    end_time = time.time()
    duration = end_time - start_time
    if config.model.name == "point_transformer":
        duration *= 2
    minutes = int(duration // 60)
    seconds = duration % 60
    logger.info(f"Evaluation took {minutes} min {seconds:.2f} seconds.")


if __name__ == "__main__":
    main()

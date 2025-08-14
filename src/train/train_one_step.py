import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.train_utils import log_grad_norm


def train_one_step(
    config,
    batch,
    optimizer,
    model,
    lr_scheduler,
    accelerator,
    global_step: int,
):
    """
    Performs a single training step for the flow-matching model.

    Args:
        config: Configuration object.
        batch: A batch of data from the dataloader.
        optimizer: The optimizer.
        model: The model to be trained.
        lr_scheduler: The learning rate scheduler.
        accelerator: The Hugging Face Accelerate object.
        global_step: The current global training step.

    Returns:
        A dictionary of logs for the training step.
    """
    # Unpack the batch
    (
        batch_gene,
        batch_coordinate,
        batch_cell_component,
        batch_attention_mask,
        targets,
    ) = batch

    with accelerator.accumulate([model]):
        logits = model(
            x=batch_gene,
            coord=batch_coordinate,
            cell_component=batch_cell_component,
            attention_mask=batch_attention_mask,
            mode="flow",
        )
        # Calculate loss
        loss = F.binary_cross_entropy_with_logits(logits, targets)
    loss_dict = {"loss": loss}
    # Prepare logs for tracking
    gen_logs = {}
    for k, v in loss_dict.items():
        gen_logs["train/" + k] = accelerator.gather(v).mean().item()

    # Backpropagate the loss
    accelerator.backward(loss.mean())

    # Perform optimization step if gradients are synchronized
    if config.training.max_grad_norm is not None and accelerator.sync_gradients:
        # Clip gradients to prevent exploding gradients
        accelerator.clip_grad_norm_(model.parameters(), config.training.max_grad_norm)

        # Update model parameters
        optimizer.step()
        # Update learning rate
        lr_scheduler.step()

        # Log gradient norm before zeroing it.
        if (
            accelerator.sync_gradients
            and (global_step + 1) % config.experiment.log_grad_norm_every == 0
            and accelerator.is_main_process
        ):
            log_grad_norm(model, accelerator, global_step + 1)

        # Reset gradients for the next iteration
        optimizer.zero_grad(set_to_none=True)
    return gen_logs

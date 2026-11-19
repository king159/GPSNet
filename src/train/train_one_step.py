import torch.nn.functional as F


def train_one_step(
    config,
    batch,
    optimizer,
    model,
    lr_scheduler,
    accelerator,
    global_step: int,
) -> dict[str, float]:
    """
    Performs a single training step.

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
    batch_genes, batch_coords, batch_labels, batch_attention_masks, batch_knn_indices = batch

    with accelerator.accumulate([model]):
        logits, shown_gene_mask = model(
            rna_genes=batch_genes,
            rna_coords=batch_coords,
            attention_mask=batch_attention_masks,
            knn_indices=batch_knn_indices,
            return_shown_gene_mask=True,
        )
        # Calculate loss
        loss = F.binary_cross_entropy_with_logits(logits[shown_gene_mask], batch_labels.float()[shown_gene_mask])
    # Prepare logs for tracking
    loss_dict = {"loss": loss}
    gen_logs = {}
    for k, v in loss_dict.items():
        gen_logs["train/" + k] = accelerator.gather(v).mean().item()

    # Backpropagate the loss
    accelerator.backward(loss)

    # Perform optimization step if gradients are synchronized
    if config.training.max_grad_norm is not None and accelerator.sync_gradients:
        # Clip gradients to prevent exploding gradients
        accelerator.clip_grad_norm_(model.parameters(), config.training.max_grad_norm)

    # Update model parameters
    optimizer.step()
    # Update learning rate
    lr_scheduler.step()

    # Reset gradients for the next iteration
    optimizer.zero_grad(set_to_none=True)
    return gen_logs

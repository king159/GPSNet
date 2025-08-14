import torch


@torch.no_grad()
def inference_one_step(config, batch, model, accelerator, *args, **kwargs):
    batch_gene, gt_coords, batch_cell_component, batch_attention_mask = batch

    with accelerator.accumulate([model]):
        t = torch.tensor([0.0, 1.0], device=batch_gene.device, dtype=torch.float32)
        sample_timescale = 1.0 - 1e-5
        num_time_steps = config.sample_steps
        t = t * sample_timescale
        sigma_min = 1e-5
        sigma_max = 1.0
        sigma_steps = torch.linspace(sigma_min, sigma_max, num_time_steps + 1, device=batch_gene.device)
        discrete_time_steps_to_eval_model_at = torch.linspace(t[0], t[1], num_time_steps, device=batch_gene.device)

        x_T = model(batch_gene, mode="gene_count")
        cfg = config.cfg
        for i in range(num_time_steps):
            t_i = discrete_time_steps_to_eval_model_at[i]
            if cfg > 0:
                cond = model(
                    x_T,
                    t=t_i.repeat(x_T.shape[0]),
                    cell_component=batch_cell_component,
                    attention_mask=batch_attention_mask,
                    null_indicator=torch.tensor([False] * x_T.shape[0], device=x_T.device),
                    mode="flow",
                )
                uncond = model(
                    torch.zeros_like(x_T),
                    t=t_i.repeat(x_T.shape[0]),
                    cell_component=batch_cell_component,
                    attention_mask=batch_attention_mask,
                    null_indicator=torch.tensor([True] * x_T.shape[0], device=x_T.device),
                    mode="flow",
                )
                velocity = uncond + cfg * (cond - uncond)
            else:
                velocity = model(
                    x_T,
                    t=t_i.repeat(x_T.shape[0]),
                    cell_component=batch_cell_component,
                    attention_mask=batch_attention_mask,
                    mode="flow",
                )
            step_size = sigma_steps[i + 1] - sigma_steps[i]
            x_T = x_T + velocity * step_size

    pred_coords = model(x_T, mode="xy_coords_decode")

    return pred_coords, gt_coords


@torch.no_grad()
def inference_one_step_baseline(batch, model, accelerator, *args, **kwargs):
    batch_gene, gt_coords, batch_cell_component, batch_attention_mask = batch
    with accelerator.accumulate([model]):
        pred_coords = model(batch_gene, batch_cell_component=batch_cell_component, attention_mask=batch_attention_mask)

    return pred_coords, gt_coords

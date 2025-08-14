import torch


def align_to_principal_axis(coords, mask):
    """Align coordinates to their first principal axis. Assumes coordinates are already centralized."""
    # Covariance matrix
    # The mask is used to ignore padded coordinates in the covariance calculation.
    masked_coords = coords * mask.unsqueeze(-1)
    cov = torch.matmul(masked_coords.transpose(-1, -2), masked_coords)
    # Eigenvectors of the covariance matrix are the principal components
    _, eigenvectors = torch.linalg.eigh(cov)
    # First principal axis is the eigenvector corresponding to the largest eigenvalue
    principal_axis = eigenvectors[..., -1]  # Shape: (batch_size, 2)
    # Angle of the principal axis
    angle = torch.atan2(principal_axis[..., 1], principal_axis[..., 0])
    # Rotation matrix to align the principal axis with the x-axis
    cos_a, sin_a = torch.cos(angle), torch.sin(angle)
    # Build rotation matrices for the batch
    rotation_matrix = torch.stack([cos_a, -sin_a, sin_a, cos_a], dim=-1).reshape(-1, 2, 2)
    # Apply rotation
    return torch.matmul(coords, rotation_matrix)


def pairwise_distance_loss(r_hat, r, class_labels, mask) -> torch.Tensor:
    r"""
    Calculates a loss based on the difference of pairwise squared distances within the same gene class

    \[
        \frac{1}{m^2}
        \sum_{i=1}^{m}\sum_{j=1}^{m}
        \Bigl(\|\hat r_i - \hat r_j\|_2^2 - \|r_i - r_j\|_2^2\Bigr)^2
    \]
    Args:
        r_hat: The predicted representations of shape [B, M, D].
        r: The ground truth representations of shape [B, M, D].
        class_labels: The class labels for each point of shape [B, M].
        mask: A boolean mask of shape [B, M] indicating valid points.
    """
    class_eq = class_labels.unsqueeze(2) == class_labels.unsqueeze(1)  # [B, M, M]
    mask_2d = mask.unsqueeze(1) & mask.unsqueeze(2)  # [B, M, M]
    # Compute squared pairwise distances
    D_hat = torch.cdist(r_hat, r_hat).square()  # [B, M, M]
    D_true = torch.cdist(r, r).square()  # [B, M, M]

    # Mask invalid pairs (exclude different classes or padded points)
    valid_mask = class_eq & mask_2d

    # Compute loss only on valid pairs
    diff = (D_hat - D_true).square()
    return diff[valid_mask].mean()


def mos_distance_loss(r_hat, r, mask) -> torch.Tensor:
    r"""
    Calculates the mean of squared distances within the same gene class.

    Args:
        r_hat: The predicted representations of shape [B, M, D].
        r: The ground truth representations of shape [B, M, D].
        mask: A boolean mask of shape [B, M] indicating valid points.
    """
    # Compute loss only on valid pairs
    diff = (r_hat - r).square()
    return diff[mask].mean()


def calculate_flow_matching_loss(
    config,
    batch_gene,
    batch_coordinate,
    prediction,
    target_velocity,
    batch_attention_mask,
    decoded_coords,
    *args,
    **kwargs,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Calculates the diffusion and coordinate reconstruction losses for flow matching."""

    if config.training.loss_type == "pairwise":
        loss_coordinate = pairwise_distance_loss(
            decoded_coords, batch_coordinate, batch_gene, mask=batch_attention_mask
        )
        loss_diff = pairwise_distance_loss(prediction, target_velocity, batch_gene, mask=batch_attention_mask)
    else:
        loss_coordinate = mos_distance_loss(decoded_coords, batch_coordinate, mask=batch_attention_mask)
        loss_diff = mos_distance_loss(prediction, target_velocity, mask=batch_attention_mask)

    # Total loss
    loss = (
        loss_diff * config.training.loss_weight.flow_match + loss_coordinate * config.training.loss_weight.coord_recon
    )
    loss_dict = {
        "loss": loss,
        "loss_diff": loss_diff,
        "loss_coordinate": loss_coordinate,
    }
    return loss, loss_dict


def calculate_baseline_loss(prediction, batch_coordinate, batch_gene, batch_attention_mask):
    """Calculates the loss for the baseline model."""
    loss = mos_distance_loss(prediction, batch_coordinate, batch_attention_mask)
    loss_dict = {"loss": loss}
    return loss, loss_dict

import gc

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


@torch.no_grad()
def eval_spatial(config, model, test_dataloader, accelerator, evaluator, logger, step) -> None:
    """
    Evaluate the pattern prediction model on the test dataset.

    Args:
        config: Configuration object.
        model: The model to evaluate.
        test_dataloader: Dataloader for the test set.
        accelerator: Accelerator object for distributed training.
        evaluator: PatternEvaluator instance to compute metrics.
        logger: Logger for logging evaluation results.
        step: Current training step.
    """
    model.eval()
    evaluator.reset()
    torch.cuda.empty_cache()
    gc.collect()

    for batch in tqdm(test_dataloader, desc="Evaluating", disable=not accelerator.is_main_process):
        batch_gene, batch_coord, batch_label, batch_attention_mask, batch_knn_indices = batch

        pred_patterns = model(
            rna_genes=batch_gene,
            rna_coords=batch_coord,
            attention_mask=batch_attention_mask,
            knn_indices=batch_knn_indices,
        )

        evaluator.update(
            pred_patterns=F.sigmoid(pred_patterns),
            gt_patterns=batch_label,
        )

    accelerator.wait_for_everyone()

    # For pattern metrics, we need to aggregate TP, FP, FN, TN
    tp = accelerator.reduce(evaluator.tp, reduction="sum")
    fp = accelerator.reduce(evaluator.fp, reduction="sum")
    fn = accelerator.reduce(evaluator.fn, reduction="sum")
    tn = accelerator.reduce(evaluator.tn, reduction="sum")

    if accelerator.is_main_process:
        all_gpu_results = evaluator.compute_pattern_metrics(tp, fp, fn, tn)
        for k, v in all_gpu_results.items():
            log_val = v.item() if torch.is_tensor(v) else v
            accelerator.log({f"eval/{k}": log_val}, step=step)
        logger.info(evaluator.print_result(all_gpu_results, step=step))

    torch.cuda.empty_cache()
    gc.collect()
    model.train()


class SpatialEvaluator(nn.Module):
    """
    A class to evaluate multi-label pattern prediction using various metrics.
    """

    def __init__(
        self,
        metrics: list[str] = ["f1", "precision", "recall", "accuracy", "hamming"],
        num_labels=5,
    ):
        """
        Initializes the evaluator.

        Args:
            metrics (list[str]): A list of metrics to compute.
            num_labels (int): The number of pattern classes.
        """
        super(SpatialEvaluator, self).__init__()
        self.metrics = metrics
        self.tp = nn.Parameter(torch.zeros(num_labels), requires_grad=False)
        self.fp = nn.Parameter(torch.zeros(num_labels), requires_grad=False)
        self.fn = nn.Parameter(torch.zeros(num_labels), requires_grad=False)
        self.tn = nn.Parameter(torch.zeros(num_labels), requires_grad=False)

    def _get_pattern_preds(self, pred_patterns: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        return (pred_patterns > threshold).int()

    def _update_pattern_stats(self, pred_labels: torch.Tensor, gt_labels: torch.Tensor) -> None:
        self.tp += (pred_labels * gt_labels).flatten(0, 1).sum(0)
        self.fp += (pred_labels * (1 - gt_labels)).flatten(0, 1).sum(0)
        self.fn += ((1 - pred_labels) * gt_labels).flatten(0, 1).sum(0)
        self.tn += ((1 - pred_labels) * (1 - gt_labels)).flatten(0, 1).sum(0)

    def compute_pattern_metrics(self, tp, fp, fn, tn):
        """Computes metrics from TP, FP, FN, TN."""
        results = {}
        # Micro-average precision, recall, F1
        micro_tp = tp.sum()
        micro_fp = fp.sum()
        micro_fn = fn.sum()

        precision = micro_tp / (micro_tp + micro_fp + 1e-8)
        recall = micro_tp / (micro_tp + micro_fn + 1e-8)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-8)

        if "precision" in self.metrics:
            results["precision"] = precision
        if "recall" in self.metrics:
            results["recall"] = recall
        if "f1" in self.metrics:
            results["f1"] = f1

        # Accuracy and Hamming Loss
        total_samples = tp.sum() + fp.sum() + fn.sum() + tn.sum()
        if "accuracy" in self.metrics:
            accuracy = (tp.sum() + tn.sum()) / (total_samples + 1e-8)
            results["accuracy"] = accuracy
        if "hamming" in self.metrics:
            hamming_loss = (fp.sum() + fn.sum()) / (total_samples + 1e-8)
            results["hamming"] = hamming_loss

        return results

    def print_result(self, x: dict[str, float], step: int) -> str:
        for k, v in x.items():
            x[k] = v.item() if torch.is_tensor(v) else v
        result_lines = [f"Evaluation at step {step}:"]
        for k, v in x.items():
            result_lines.append(f"{k}: {v}")
        return "\n".join(result_lines)

    def reset(self):
        """
        Resets the evaluator's state, clearing accumulated results.
        """
        self.tp.zero_()
        self.fp.zero_()
        self.fn.zero_()
        self.tn.zero_()

    def update(self, pred_patterns, gt_patterns):
        """
        Update evaluator with new data

        Args:
            pred_patterns: tensor of shape (N, C) - predicted pattern probabilities
            gt_patterns: tensor of shape (N, C) - ground truth pattern labels
        """

        pred_labels = self._get_pattern_preds(pred_patterns)
        self._update_pattern_stats(pred_labels, gt_patterns.int())

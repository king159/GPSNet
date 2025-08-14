import torch
from tqdm import tqdm


def eval_spatial(
    config, model, test_dataloader, accelerator, evaluator, logger, step
) -> None:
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

    for batch in tqdm(test_dataloader, desc="Evaluating"):
        gene_ids, gt_coords, gt_patterns, attention_mask = batch
        # Assuming model predicts patterns given gene_ids and gt_coords
        with torch.no_grad():
            pred_patterns = model(gene_ids, gt_coords, attention_mask)

        # Evaluate each item in the batch
        for i, mask in enumerate(attention_mask):
            evaluator.update(
                pred_patterns=pred_patterns[i, mask, :],
                gt_patterns=gt_patterns[i, mask, :],
            )

    accelerator.wait_for_everyone()
    # Aggregate results from all distributed processes
    all_gpu_results = {}
    # For pattern metrics, we need to aggregate TP, FP, FN, TN
    tp = accelerator.reduce(evaluator.tp, reduction="sum")
    fp = accelerator.reduce(evaluator.fp, reduction="sum")
    fn = accelerator.reduce(evaluator.fn, reduction="sum")
    tn = accelerator.reduce(evaluator.tn, reduction="sum")
    if accelerator.is_main_process:
        all_gpu_results.update(evaluator.compute_pattern_metrics(tp, fp, fn, tn))

    if accelerator.is_main_process:
        logger.info("Evaluation results:")
        for k, v in all_gpu_results.items():
            log_val = v.item() if torch.is_tensor(v) else v
            logger.info(f"{k}: {log_val:.4f}")
            accelerator.log(f"eval/{k}", log_val, step=step)
    model.train()


class PatternEvaluator:
    """
    A class to evaluate multi-label pattern prediction using various metrics.
    """

    def __init__(
        self,
        metrics: list[str] = ["f1", "precision", "recall", "accuracy", "hamming"],
        num_classes=5,
    ):
        """
        Initializes the evaluator.

        Args:
            metrics (list[str]): A list of metrics to compute.
            num_classes (int): The number of pattern classes.
        """
        self.metrics = metrics
        self.num_pattern_classes = num_classes
        self.reset()

    def _get_pattern_preds(
        self, pred_patterns: torch.Tensor, threshold: float = 0.5
    ) -> torch.Tensor:
        return (pred_patterns > threshold).int()

    def _update_pattern_stats(self, pred_labels: torch.Tensor, gt_labels: torch.Tensor):
        self.tp += (pred_labels * gt_labels).sum(dim=0)
        self.fp += (pred_labels * (1 - gt_labels)).sum(dim=0)
        self.fn += ((1 - pred_labels) * gt_labels).sum(dim=0)
        self.tn += ((1 - pred_labels) * (1 - gt_labels)).sum(dim=0)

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

    def reset(self):
        """
        Resets the evaluator's state, clearing accumulated results.
        """
        self.tp = torch.zeros(self.num_pattern_classes)
        self.fp = torch.zeros(self.num_pattern_classes)
        self.fn = torch.zeros(self.num_pattern_classes)
        self.tn = torch.zeros(self.num_pattern_classes)

    def update(self, pred_patterns, gt_patterns):
        """
        Update evaluator with new data

        Args:
            pred_patterns: tensor of shape (N, C) - predicted pattern probabilities
            gt_patterns: tensor of shape (N, C) - ground truth pattern labels
        """
        # Move tensors to the same device
        device = pred_patterns.device
        self.tp = self.tp.to(device)
        self.fp = self.fp.to(device)
        self.fn = self.fn.to(device)
        self.tn = self.tn.to(device)

        pred_labels = self._get_pattern_preds(pred_patterns)
        self._update_pattern_stats(pred_labels, gt_patterns.int())

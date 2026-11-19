import gc

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy import unique
from sklearn.metrics import accuracy_score, precision_recall_curve, roc_auc_score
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
    if accelerator.is_main_process:
        for batch in tqdm(test_dataloader, desc="Evaluating", disable=not accelerator.is_main_process):
            batch_genes, batch_coords, batch_labels, batch_attention_masks, batch_knn_indices = [
                i.to(accelerator.device, non_blocking=True) for i in batch
            ]
            logits, shown_gene_mask = model(
                rna_genes=batch_genes,
                rna_coords=batch_coords,
                attention_mask=batch_attention_masks,
                knn_indices=batch_knn_indices,
                return_shown_gene_mask=True,
            )
            batch_labels = batch_labels.to(logits.device)
            evaluator.update(
                pred_patterns=F.sigmoid(logits)[shown_gene_mask].squeeze(0).detach(),
                gt_patterns=batch_labels[shown_gene_mask].squeeze(0).detach(),
            )
        metrics = evaluator.gather_and_reduce_all_metrics()
        if metrics["all_gts"].shape[0] == 0:
            logger.warning("No data to compute metrics. Check evaluation dataset size.")
        else:
            all_gpu_results = evaluator.compute_metrics(metrics)
            for k, v in all_gpu_results.items():
                log_val = v.item() if torch.is_tensor(v) else v
                accelerator.log({f"eval/{k}": log_val}, step=step + 1)
            logger.info(
                evaluator.print_result(all_gpu_results, step=step, class_names=test_dataloader.dataset.multi_labels)
            )

    torch.cuda.empty_cache()
    gc.collect()
    model.train()


class SpatialEvaluator(nn.Module):
    """
    A class to evaluate multi-label pattern prediction using various metrics.
    - Finds the optimal threshold for each class to maximize F1 score.
    - Calculates macro-averaged metrics.
    """

    def __init__(
        self,
        num_labels: int = 5,
    ):
        """
        Initializes the evaluator.

        Args:
            num_labels (int): The number of pattern classes.
        """
        super(SpatialEvaluator, self).__init__()
        self.num_labels = num_labels
        self.stats = nn.ParameterDict(
            {
                "count4loss": nn.Parameter(torch.tensor(0), requires_grad=False),
            }
        )
        self.all_preds = torch.empty((0, num_labels), dtype=torch.float32)
        self.all_gts = torch.empty((0, num_labels), dtype=torch.int64)

    def compute_metrics(self, metrics: dict):
        """Computes metrics from a dictionary of metric components."""
        if metrics["all_gts"].shape[0] == 0:
            raise ValueError("No data to compute metrics. Call update() first.")

        # Concatenate all batches
        gt_np = metrics["all_gts"].cpu().numpy()
        pred_np = metrics["all_preds"].cpu().numpy()
        n_classes = gt_np.shape[1]

        # Compute metrics for each class
        aucs = []
        f1s = []
        accs = []
        precisions = []
        recalls = []
        thresholds = []

        for i in range(n_classes):
            gt_class = gt_np[:, i]
            pred_class = pred_np[:, i]

            # AUC
            try:
                if len(unique(gt_class)) == 2:
                    auc = roc_auc_score(gt_class, pred_class)
                    aucs.append(auc)
                else:
                    aucs.append(np.nan)
            except ValueError:
                aucs.append(np.nan)
            # Find optimal threshold for F1
            precision_curve, recall_curve, threshold_curve = precision_recall_curve(gt_class, pred_class)
            f1_curve = 2 * precision_curve * recall_curve / (precision_curve + recall_curve + 1e-8)
            # Find best F1 and corresponding threshold
            best_f1_idx = np.argmax(f1_curve)
            best_f1 = f1_curve[best_f1_idx]
            best_threshold = threshold_curve[best_f1_idx] if best_f1_idx < len(threshold_curve) else 0.5

            f1s.append(best_f1)
            thresholds.append(best_threshold)

            # Precision and Recall at best F1 threshold
            best_precision = precision_curve[best_f1_idx]
            best_recall = recall_curve[best_f1_idx]
            precisions.append(best_precision)
            recalls.append(best_recall)

            # Accuracy at best F1 threshold
            acc = accuracy_score(gt_class, pred_class > best_threshold)
            accs.append(acc)

        # Compute macro averages
        results = {
            "macro_auc": np.nanmean(aucs),
            "macro_f1": np.nanmean(f1s),
            "macro_accuracy": np.nanmean(accs),
            "macro_precision": np.nanmean(precisions),
            "macro_recall": np.nanmean(recalls),
            "per_class": {
                "auc": aucs,
                "f1": f1s,
                "accuracy": accs,
                "precision": precisions,
                "recall": recalls,
                "threshold": thresholds,
            },
        }
        return results

    def print_result(self, results: dict, step: int, class_names=None) -> str:
        try:
            from tabulate import tabulate
        except ImportError:
            print("tabulate not installed. Install with: pip install tabulate")
            # Fallback to basic printing
            output = f"\n--- Results at step {step} ---\n"
            for k, v in results.items():
                if not isinstance(v, dict):
                    output += f"{k}: {v:.4f}\n"
            return output

        if class_names is None:
            class_names = [f"Class_{i}" for i in range(len(results["per_class"]["auc"]))]

        # Prepare table data
        table_data = []
        for i, class_name in enumerate(class_names):
            row = [
                class_name,
                f"{results['per_class']['f1'][i]:.4f}",
                f"{results['per_class']['auc'][i]:.4f}" if not np.isnan(results["per_class"]["auc"][i]) else "N/A",
                f"{results['per_class']['accuracy'][i]:.4f}",
                f"{results['per_class']['precision'][i]:.4f}",
                f"{results['per_class']['recall'][i]:.4f}",
            ]
            table_data.append(row)

        # Add average row
        average_row = [
            "Average",
            f"{results['macro_f1']:.4f}",
            f"{results['macro_auc']:.4f}",
            f"{results['macro_accuracy']:.4f}",
            f"{results['macro_precision']:.4f}",
            f"{results['macro_recall']:.4f}",
        ]
        table_data.append(average_row)

        # Define headers
        headers = ["Class Name", "Max F1", "AUC ROC", "Accuracy", "Precision", "Recall"]

        # Format table
        table = tabulate(table_data, headers, tablefmt="grid")
        return f"\n{'=' * 30}\nEvaluation Results at Step {step}\n{'=' * 30}\n{table}\n{'=' * 30}\n"

    def reset(self):
        """
        Resets the evaluator's state, clearing accumulated results.
        """
        for k in self.stats:
            self.stats[k].zero_()
        self.all_preds = torch.empty((0, self.num_labels), dtype=torch.float32)
        self.all_gts = torch.empty((0, self.num_labels), dtype=torch.int64)

    def update(self, pred_patterns, gt_patterns):
        """
        Update evaluator with new data

        Args:
            pred_patterns: tensor of shape (N, C) - predicted pattern probabilities
            gt_patterns: tensor of shape (N, C) - ground truth pattern labels
        """
        # some cell only has one gene
        if pred_patterns.dim() == 1:
            pred_patterns = pred_patterns.unsqueeze(0)
        if gt_patterns.dim() == 1:
            gt_patterns = gt_patterns.unsqueeze(0)
        if self.all_preds.device != pred_patterns.device:
            self.all_preds = self.all_preds.to(pred_patterns.device)
        if self.all_gts.device != gt_patterns.device:
            self.all_gts = self.all_gts.to(gt_patterns.device)
        self.all_preds = torch.cat([self.all_preds, pred_patterns.detach()])
        self.all_gts = torch.cat([self.all_gts, gt_patterns.detach()])

        self.stats["count4loss"] += 1

    def gather_and_reduce_all_metrics(self) -> dict:
        """Returns local metrics (single-process evaluation only)."""
        reduced_stats = dict(self.stats.items())
        reduced_stats["all_preds"] = self.all_preds
        reduced_stats["all_gts"] = self.all_gts
        return reduced_stats

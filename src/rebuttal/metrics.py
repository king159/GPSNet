"""Validation-only calibration and fixed-threshold, present-pair evaluation."""

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def fit_thresholds(y, probability):
    """Choose largest validation threshold among F1 ties; never accepts test data."""
    result = []
    for c in range(y.shape[1]):
        if not np.any(y[:, c]):
            result.append(1.0000001)
            continue
        precision, recall, thresholds = precision_recall_curve(y[:, c], probability[:, c])
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-20)
        candidates = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))
        result.append(float(thresholds[candidates[-1]]))
    return np.asarray(result, dtype=np.float64)


def score(y, probability, thresholds):
    prediction = probability >= np.asarray(thresholds)[None, :]
    tp = np.sum(prediction & (y == 1), axis=0)
    fp = np.sum(prediction & (y == 0), axis=0)
    fn = np.sum(~prediction & (y == 1), axis=0)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    auc = [
        float(roc_auc_score(y[:, c], probability[:, c])) if len(np.unique(y[:, c])) == 2 else None
        for c in range(y.shape[1])
    ]
    ap = [
        float(average_precision_score(y[:, c], probability[:, c])) if np.any(y[:, c]) else None
        for c in range(y.shape[1])
    ]
    return {
        "macro_f1": float(np.mean(f1)),
        "class_f1": f1.tolist(),
        "macro_auroc": float(np.mean([x for x in auc if x is not None])) if any(x is not None for x in auc) else None,
        "class_auroc": auc,
        "class_average_precision": ap,
        "accuracy": float(np.mean(prediction == y)),
        "class_accuracy": np.mean(prediction == y, axis=0).tolist(),
        "exact_match": float(np.mean(np.all(prediction == y, axis=1))),
        "n_pairs": len(y),
    }

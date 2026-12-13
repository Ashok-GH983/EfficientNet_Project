"""Comprehensive evaluation metrics for Hemorrhage classification."""

from typing import Dict, List, Any, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    roc_auc_score,
)


def calculate_classification_metrics(
    y_true: List[int],
    y_pred: List[int],
    y_prob: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Computes all academic benchmarks:
    - Overall accuracy
    - Per-class precision, recall, F1-score, and support
    - Macro and weighted averages
    - One-vs-Rest ROC-AUC (if probability distributions provided)
    - Full classification report text
    """
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))

    # Per-class metrics
    p_per_class, r_per_class, f1_per_class, support = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, zero_division=0
    )

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="weighted", zero_division=0
    )

    per_class_summary = {}
    classes_list = class_names or [f"class_{i}" for i in range(len(p_per_class))]
    for i, cname in enumerate(classes_list):
        per_class_summary[cname] = {
            "precision": float(p_per_class[i]),
            "recall": float(r_per_class[i]),
            "f1_score": float(f1_per_class[i]),
            "support": int(support[i]),
        }

    # One-vs-Rest ROC-AUC
    ovr_roc_auc = None
    if y_prob is not None and len(np.unique(y_true_arr)) > 1:
        try:
            ovr_roc_auc = float(roc_auc_score(y_true_arr, y_prob, multi_class="ovr"))
        except Exception:
            ovr_roc_auc = None

    report_text = classification_report(
        y_true_arr,
        y_pred_arr,
        target_names=classes_list,
        digits=4,
        zero_division=0,
    )

    return {
        "accuracy": acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "ovr_roc_auc": ovr_roc_auc,
        "per_class": per_class_summary,
        "classification_report_text": report_text,
    }

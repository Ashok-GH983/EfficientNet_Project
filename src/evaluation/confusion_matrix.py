"""Confusion matrix generator and visualizer."""

from pathlib import Path
from typing import List, Optional
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


def generate_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
    output_path: str = "artifacts/visualizations/confusion_matrix.png",
    normalize: bool = False,
    title: str = "Confusion Matrix",
) -> np.ndarray:
    """
    Computes, visualizes, and exports a publication-grade confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    display_cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis] if normalize else cm

    fig, ax = plt.subplots(figsize=(8, 7), dpi=300)
    im = ax.imshow(display_cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True Class",
        xlabel="Predicted Class",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    fmt = ".2f" if normalize else "d"
    thresh = display_cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = display_cm[i, j]
            ax.text(
                j,
                i,
                format(val, fmt),
                ha="center",
                va="center",
                color="white" if val > thresh else "black",
                fontsize=11,
            )

    fig.tight_layout()
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)

    print(f"[+] Confusion matrix exported to: {out_file.resolve()}")
    return cm

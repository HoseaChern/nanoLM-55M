"""分类评估指标.

准确率无法区分类别不平衡下的表现, 因此主指标取 macro-F1 (计划书 6.2 节):
先对每个类别算 F1, 再取算术平均, 使小类与大类权重相同.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def classification_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, object]:
    """返回准确率、macro-F1 与混淆矩阵."""
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predictions).tolist(),
        "num_samples": int(len(labels)),
    }

"""逻辑回归基线（sklearn，交集特征）。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from cell_level.baselines._eval import _save_classification_metrics


def train_eval_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    output_dir: str,
    *,
    class_list: List[str],
    dataset_key: str | None = None,
    max_iter: int = 500,
    C: float = 1.0,
) -> float:
    os.makedirs(output_dir, exist_ok=True)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    print("训练逻辑回归...")
    clf = LogisticRegression(
        max_iter=max_iter,
        C=C,
        solver="lbfgs",
        random_state=42,
        verbose=0,
    )
    clf.fit(X_train_s, y_train)
    y_pred = clf.predict(X_val_s)
    f1_w, f1_m = _save_classification_metrics(
        y_val, y_pred, class_list, Path(output_dir), dataset_key=dataset_key, training_report=True
    )
    print(f"逻辑回归 weighted F1: {f1_w:.4f}  macro F1: {f1_m:.4f}")
    np.savez(
        os.path.join(output_dir, "model.npz"),
        coef=clf.coef_,
        intercept=clf.intercept_,
        classes=clf.classes_,
        scale_mean=scaler.mean_,
        scale_std=scaler.scale_,
        class_list=np.array(class_list, dtype=object),
    )
    print(f"逻辑回归结果已保存至 {output_dir}")
    return f1_w

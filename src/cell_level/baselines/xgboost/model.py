"""XGBoost 基线（并集特征）。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List

import numpy as np
from sklearn.preprocessing import StandardScaler

from cell_level.baselines._eval import _save_classification_metrics


def train_eval_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    output_dir: str,
    *,
    class_list: List[str],
    dataset_key: str | None = None,
    n_estimators: int = 200,
    max_depth: int = 8,
) -> float:
    try:
        import xgboost as xgb
    except ImportError as e:
        raise ImportError("请安装 xgboost: pip install xgboost") from e

    os.makedirs(output_dir, exist_ok=True)
    n_classes = len(class_list)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    dtrain = xgb.DMatrix(X_train_s, label=y_train)
    dval = xgb.DMatrix(X_val_s, label=y_val)
    params = {
        "objective": "multi:softmax",
        "num_class": n_classes,
        "max_depth": max_depth,
        "eta": 0.1,
        "seed": 42,
    }
    print("训练 XGBoost...")
    bst = xgb.train(
        params,
        dtrain,
        num_boost_round=n_estimators,
        evals=[(dtrain, "train"), (dval, "val")],
        verbose_eval=False,
    )
    y_pred = bst.predict(dval).astype(np.int64)
    f1_w, f1_m = _save_classification_metrics(
        y_val, y_pred, class_list, Path(output_dir), dataset_key=dataset_key, training_report=True
    )
    print(f"XGBoost weighted F1: {f1_w:.4f}  macro F1: {f1_m:.4f}")
    bst.save_model(os.path.join(output_dir, "model.json"))
    np.savez(
        os.path.join(output_dir, "scaler.npz"),
        mean=scaler.mean_,
        std=scaler.scale_,
        class_list=np.array(class_list, dtype=object),
    )
    print(f"XGBoost 结果已保存至 {output_dir}")
    return f1_w

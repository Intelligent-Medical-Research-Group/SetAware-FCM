"""Cell-level one-vs-rest evaluation for the Zhongnan cohort (Tables 2, S2, S3)."""
from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from dataio.class_lists import macro_label_indices


def is_zhongnan(dataset_key: str | None) -> bool:
    return (dataset_key or "").strip().lower() in {"zhongnan_hospital", "zhongnan"}


def pac_dataset_key(num_classes: int, dataset_key: str | None) -> str | None:
    """Legacy PAC checkpoints saved the output width without the dataset key."""
    if not dataset_key and num_classes == 29:
        warnings.warn(
            "No dataset key for a 29-output PAC checkpoint. Applying the Zhongnan_Hospital "
            "positive-support macro policy. Supply --dataset_key for other datasets.",
            UserWarning,
            stacklevel=2,
        )
        return "Zhongnan_Hospital"
    return dataset_key


def zhongnan_metrics(cm: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pool all events first, then average over labels with positive true support.

    Rows are true labels. Retain even empty rows and every prediction column so a
    prediction into an unsupported class still counts as an error for its source.
    """
    cm = np.asarray(cm)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError("Expected a square confusion matrix")
    if not np.isfinite(cm).all() or (cm < 0).any() or (cm != np.floor(cm)).any():
        raise ValueError("Confusion matrix must contain finite nonnegative counts")
    cm = cm.astype(np.int64, copy=False)
    total = int(cm.sum())
    if total <= 0:
        raise ValueError("No evaluated events in the confusion matrix")

    tp = np.diag(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    fn = support - tp
    fp = predicted - tp
    tn = total - support - fp
    labels = list(range(len(cm)))
    macro = macro_label_indices(
        [str(c) for c in labels], "Zhongnan_Hospital", supports=support.tolist()
    )
    included = np.zeros(len(cm), dtype=bool)
    included[macro] = True

    def ratio(a, b, default=np.nan):
        return np.divide(a, b, out=np.full(len(cm), default, dtype=float), where=b > 0)

    sensitivity = ratio(tp, support)
    specificity = ratio(tn, total - support)
    precision = ratio(tp, predicted, 0.0)
    npv = ratio(tn, tn + fn, 0.0)
    f1 = ratio(2 * tp, support + predicted)
    f1[support == 0] = np.nan
    bacc = (sensitivity + specificity) / 2
    per_class = pd.DataFrame({
        "label": labels, "accuracy": (tp + tn) / total,
        "sensitivity": sensitivity, "specificity": specificity,
        "precision": precision, "ppv": precision, "npv": npv, "recall": sensitivity,
        "f1": f1, "bacc": bacc, "support": support,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn, "in_macro": included,
    })
    overall = pd.DataFrame([{
        "accuracy": float(tp.sum() / total),
        "mean_sensitivity": sensitivity[macro].mean(),
        "mean_specificity": specificity[macro].mean(),
        "mean_ppv": precision[macro].mean(),
        "mean_npv": npv[macro].mean(),
        "macro_f1": f1[macro].mean(),
        "weighted_f1": np.average(f1[macro], weights=support[macro]),
        "mean_bacc": bacc[macro].mean(),
        "support": total, "macro_class_count": len(macro),
    }])
    return per_class, overall


def write_zhongnan_metrics(
    cm: np.ndarray,
    path: str | Path,
    *,
    class_names: list[str] | None = None,
    label_only: bool = False,
    include_overall: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Export the paper metrics with the existing evaluator's label columns."""
    frame, overall = zhongnan_metrics(cm)
    if class_names is not None:
        if label_only:
            frame["label"] = class_names
        else:
            frame.rename(columns={"label": "class_index"}, inplace=True)
            frame.insert(0, "class_name", class_names)
    if include_overall:
        row = overall.iloc[0]
        frame.loc["overall"] = {
            "class_name": "overall", "class_index": "", "label": "overall",
            "accuracy": row["accuracy"], "support": int(row["support"]),
            "precision": row["mean_ppv"], "ppv": row["mean_ppv"], "npv": row["mean_npv"],
            "sensitivity": row["mean_sensitivity"], "recall": row["mean_sensitivity"],
            "specificity": row["mean_specificity"], "bacc": row["mean_bacc"],
            "f1": row["macro_f1"],
        }
    frame.to_csv(path, index=False)
    overall.to_csv(Path(path).with_name("overall_metrics.csv"), index=False)
    return frame, overall

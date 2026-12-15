"""Synthetic support and false-positive checks for the Table 2 cell metrics."""

import json
import sys
from contextlib import nullcontext

import numpy as np
import pandas as pd
import pytest

from cell_level.metrics import zhongnan_metrics
from cell_level.pactransformer.eval import compute_metrics


ZHONGNAN = "Zhongnan_Hospital"


@pytest.fixture
def cell_predictions():
    # Class 0 loses one of two events to an unsupported class. Class 1 is
    # missed entirely, and its event becomes a false positive for class 2.
    true = np.array([i for i in range(29) if i not in {19, 25, 27}] + [0])
    pred = true.copy()
    pred[1], pred[-1] = 2, 19
    return true, pred


def evaluate(true, pred, n_classes, **kwargs):
    return compute_metrics(
        np.asarray(true), np.asarray(pred), np.eye(n_classes)[pred], n_classes,
        bootstrap=0, bootstrap_max_n=100, seed=42, **kwargs,
    )


def assert_supported_metrics(overall):
    # Among 26 classes, 23 are perfect. Classes 0, 1 and 2 have F1 values
    # 2/3, 0 and 2/3. Only class 2 has an in-scope false positive.
    sensitivity = (24 + 1 / 2) / 26
    specificity = (25 + 25 / 26) / 26
    assert overall["support"] == 27
    assert overall["accuracy"] == pytest.approx(25 / 27)
    assert overall["mean_sensitivity"] == pytest.approx(sensitivity)
    assert overall["mean_specificity"] == pytest.approx(specificity)
    assert overall["macro_f1"] == pytest.approx((23 + 2 / 3 + 2 / 3) / 26)
    assert overall["mean_bacc"] == pytest.approx((sensitivity + specificity) / 2)
    assert overall["macro_class_count"] == 26


@pytest.mark.parametrize("options", [{}, {"dataset_key": ZHONGNAN}], ids=["legacy", "explicit"])
def test_pac_preserves_all_outputs_and_only_averages_supported_classes(cell_predictions, options):
    true, pred = cell_predictions
    fallback = pytest.warns(UserWarning, match="Zhongnan") if not options else nullcontext()
    with fallback:
        cm, rows, overall = evaluate(true, pred, 29, **options)

    assert_supported_metrics(overall.iloc[0])
    assert cm.shape == (29, 29) and cm.sum() == 27
    assert cm[0, 19] == cm[1, 2] == 1
    per_class = rows.set_index("label")
    assert set(per_class.index) == set(range(29))
    assert set(per_class.index[~per_class["in_macro"]]) == {19, 25, 27}
    assert per_class.at[19, "fp"] == per_class.at[0, "fn"] == 1
    assert per_class.at[19, "specificity"] == pytest.approx(26 / 27)
    assert per_class.at[25, "specificity"] == 1
    assert per_class.loc[[19, 25, 27], ["sensitivity", "f1", "bacc"]].isna().all().all()
    assert per_class.at[1, "f1"] == 0


def test_one_supported_class_has_no_specificity_denominator():
    cm = np.zeros((29, 29), dtype=int)
    cm[4, 4] = cm[4, 9] = 1
    _, overall = zhongnan_metrics(cm)
    assert overall.at[0, "macro_class_count"] == 1
    assert overall.at[0, "mean_sensitivity"] == 0.5
    assert overall.at[0, "macro_f1"] == pytest.approx(2 / 3)
    assert np.isnan(overall.at[0, "mean_specificity"])
    assert np.isnan(overall.at[0, "mean_bacc"])


@pytest.mark.parametrize("invalid", [np.zeros((29, 29)), np.ones((3, 2)), [[-1]], [[0.5]], [[np.nan]]])
def test_rejects_empty_or_invalid_confusion_counts(invalid):
    with pytest.raises(ValueError):
        zhongnan_metrics(invalid)


def test_out_of_range_label_cannot_disappear_from_the_denominator():
    with pytest.raises(ValueError, match="class range"):
        evaluate([0, 29], [0, 1], 29, dataset_key=ZHONGNAN)


def test_pac_uses_observed_support_instead_of_fixed_paper_ids():
    _, per_class, overall = evaluate([19, 25, 27], [19, 25, 27], 29, dataset_key=ZHONGNAN)
    assert set(per_class.loc[per_class["in_macro"], "label"]) == {19, 25, 27}
    assert overall.at[0, "macro_class_count"] == 3
    assert overall.at[0, "macro_f1"] == overall.at[0, "mean_bacc"] == 1


def test_pac_other_29_class_cohort_keeps_legacy_denominators(cell_predictions):
    true, pred = cell_predictions
    _, _, overall = evaluate(true, pred, 29, dataset_key="synthetic_other")
    assert overall.at[0, "mean_sensitivity"] == pytest.approx(24.5 / 29)
    assert overall.at[0, "macro_f1"] == pytest.approx((23 + 2 / 3 + 2 / 3) / 27)


def test_pac_binary_metrics_still_report_the_positive_class():
    _, _, overall = evaluate([0, 0, 0, 1], [0, 0, 1, 1], 2)
    assert overall.at[0, "sensitivity"] == 1
    assert overall.at[0, "specificity"] == pytest.approx(2 / 3)
    assert overall.at[0, "f1"] == pytest.approx(2 / 3)
    assert overall.at[0, "bacc"] == pytest.approx(5 / 6)


@pytest.mark.parametrize("model", ["ctransformer", "pac_basic", "set_transformer", "baselines"])
def test_cell_metric_exports_share_supported_macro_average(
    tmp_path, monkeypatch, cell_predictions, model
):
    true, pred = cell_predictions
    cm = np.zeros((29, 29), dtype=int)
    np.add.at(cm, (true, pred), 1)
    names = [f"synthetic_{i}" for i in range(29)]

    if model == "ctransformer":
        from cell_level.ctransformer import eval as stage1

        monkeypatch.setattr(stage1, "plot_confusion_matrix", lambda *args: None)
        stage1.compute_per_class_metrics_from_confusion(
            cm, str(tmp_path), class_list=names, dataset_key=ZHONGNAN
        )
    elif model == "pac_basic":
        from cell_level.pactransformer import eval_basic

        eval_basic.compute_per_class_metrics_from_confusion(cm, str(tmp_path), dataset_key=ZHONGNAN)
    elif model == "set_transformer":
        from cell_level.baselines.set_transformer import eval as standalone

        monkeypatch.setattr(standalone.plt, "savefig", lambda *args, **kwargs: None)
        standalone.write_metrics(cm, str(tmp_path), names, ZHONGNAN)
    else:
        from cell_level.baselines import _eval

        _eval._save_classification_metrics(true, pred, names, tmp_path, dataset_key=ZHONGNAN)
        text = (tmp_path / "metrics.txt").read_text(encoding="utf-8")
        assert "macro_f1: 0.9359" in text
        assert "macro avg" not in text

    assert_supported_metrics(pd.read_csv(tmp_path / "overall_metrics.csv").iloc[0])
    rows = pd.read_csv(tmp_path / "metrics_per_class.csv")
    assert len(rows) == 30
    assert rows.at[19, "fp"] == 1
    assert pd.isna(rows.at[19, "f1"])
    assert rows.at[29, "f1"] == pytest.approx((23 + 2 / 3 + 2 / 3) / 26)


def test_flowsom_macro_support_comes_from_all_chunks(tmp_path, monkeypatch, cell_predictions):
    from cell_level.baselines.flowsom import eval as flowsom

    true, pred = cell_predictions
    # A one-feature identity codebook lets us specify each prediction exactly.
    ids = np.arange(29)
    names = [f"synthetic_{i}" for i in ids]
    np.savez(
        tmp_path / "flowsom_model.npz",
        xdim=29, ydim=1, sigma=1, learning_rate=0.5, codebook=ids[:, None],
        node_to_meta=ids, meta_to_class=ids, meta_class_counts=np.eye(29),
        mean=np.zeros(1), scale=np.ones(1),
    )
    meta = {"dataset_key": ZHONGNAN, "features": ["feature"], "class_list": names}
    (tmp_path / "run_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    events = tmp_path / "synthetic.csv"
    pd.DataFrame({"feature": pred, "label": [names[i] for i in true]}).to_csv(events, index=False)
    split = tmp_path / f"{ZHONGNAN}_dataset_split.xlsx"
    pd.DataFrame({"csv_path": [str(events)]}).to_excel(split, sheet_name="test", index=False)
    monkeypatch.setattr(
        sys, "argv",
        ["eval", "--model_dir", str(tmp_path), "--split_xlsx", str(split),
         "--output_dir", str(tmp_path), "--chunksize", "10", "--skip_cell_dumps"],
    )

    flowsom.main()

    assert_supported_metrics(pd.read_csv(tmp_path / "overall_metrics.csv").iloc[0])
    assert np.load(tmp_path / "agg_confusion.npy")[0, 19] == 1
    assert len(pd.read_csv(tmp_path / "metrics_per_class.csv")) == 29

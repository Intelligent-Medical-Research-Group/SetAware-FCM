"""Regression tests for patient checkpoint selection using synthetic patients."""

import json
import sys

import pandas as pd
import pytest

from patient_level.ca_mil import train as ca_train
from patient_level.taca_mil import train as taca_train


@pytest.fixture(params=[ca_train, taca_train], ids=["ca_mil", "taca_mil"])
def trainer(request, monkeypatch):
    module = request.param
    monkeypatch.setattr(sys, "argv", [module.__name__, "--split_xlsx", "split.xlsx", "--output_dir", "out"])
    return module


@pytest.mark.parametrize("flag", ["--train_sheet", "--val_sheet"])
@pytest.mark.parametrize("sheet", ["test", " TEST ", "target_center"])
def test_held_out_sheets_rejected_before_loading_data(trainer, flag, sheet):
    sys.argv.extend([flag, sheet])
    with pytest.raises(SystemExit) as error:
        trainer.parse_args()
    assert error.value.code == 2


@pytest.mark.parametrize("sheet", ["train", "validation", "val"])
def test_explicit_selection_sheet(trainer, sheet):
    sys.argv.extend(["--val_sheet", sheet])
    assert trainer.parse_args().val_sheet == sheet


def test_best_checkpoint_uses_deterministic_training_pass_without_test_sheet(trainer, monkeypatch, tmp_path):
    workbook = tmp_path / "split.xlsx"
    output = tmp_path / "outputs"
    rows = []
    for i in range(2):
        path = tmp_path / f"synthetic_{i}.csv"
        pd.DataFrame({"CD19": [1, 2, 3, 4], "CD20": [4, 3, 2, 1]}).to_csv(path, index=False)
        rows.append({"patient_id": f"p{i}", "label": f"class{i}", "csv_path": str(path)})
    pd.DataFrame(rows).to_excel(workbook, sheet_name="train", index=False)
    monkeypatch.setattr(sys, "argv", [
        trainer.__name__, "--split_xlsx", str(workbook), "--output_dir", str(output),
        "--device", "cpu", "--epochs", "2", "--max_cells_per_tube", "2",
        "--d_model", "8", "--d_ff", "16", "--n_heads", "2", "--encoder_layers", "1",
    ])
    if trainer is taca_train:
        sys.argv.extend(["--set_hidden_dim", "8", "--set_num_inds", "2", "--set_num_layers", "1"])

    evaluate = trainer.evaluate
    scores = iter([0.8, 0.4])

    def check_selection(model, loader, device):
        assert loader.dataset.sheet_name == "train"
        assert not loader.dataset.random_sample
        assert [sample["patient_id"] for sample in loader] == ["p0", "p1"]
        metrics = evaluate(model, loader, device)
        metrics["macro_f1"] = next(scores)
        return metrics

    monkeypatch.setattr(trainer, "evaluate", check_selection)
    trainer.main()
    summary = json.loads((output / "summary.json").read_text())
    assert summary["selection_sheet"] == "train"
    assert summary["selection_metric"] == "macro_f1"
    assert summary["best_epoch"] == 1
    assert summary["best_metric"] == 0.8
    rows = pd.read_csv(output / "metrics.csv")
    assert rows.selection_sheet.tolist() == ["train", "train"]
    assert rows.selection_macro_f1.tolist() == [0.8, 0.4]
    assert "val_macro_f1" not in rows


@pytest.mark.parametrize("validation_id", ["p1", "p2"])
def test_explicit_validation_requires_distinct_patients(tmp_path, monkeypatch, validation_id):
    workbook = tmp_path / "split.xlsx"
    train = pd.DataFrame({"patient_id": ["p1"], "label": ["A"], "csv_path": ["one.csv"]})
    with pd.ExcelWriter(workbook) as writer:
        train.to_excel(writer, sheet_name="train", index=False)
        train.assign(patient_id=validation_id, csv_path="two.csv").to_excel(writer, sheet_name="val", index=False)
    monkeypatch.setattr(sys, "argv", ["train", "--split_xlsx", str(workbook), "--val_sheet", "val"])
    args = ca_train.parse_args()
    dataset = ca_train.PatientLevelDataset(str(workbook), "train")
    if validation_id == "p1":
        with pytest.raises(ValueError, match="overlaps"):
            ca_train.selection_loader(args, dataset)
    else:
        loader = ca_train.selection_loader(args, dataset)
        assert loader.dataset.records[0].patient_id == "p2"
        assert not loader.dataset.random_sample

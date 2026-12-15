"""Synthetic checks for source-only checkpoint selection and transfer reporting."""

import json
import sys

import numpy as np
import torch

from cell_level.multicenter.common import COMMON_MARKERS
from cell_level.multicenter.neural_and_flowsom import normalize_evaluation
from cell_level.pactransformer import train


def test_pactransformer_picks_lowest_training_loss_before_any_target_is_available(
    tmp_path, monkeypatch
):
    embeddings, labels, ids = (tmp_path / name for name in ("embeddings", "labels", "xuhao"))
    for folder in (embeddings, labels, ids):
        folder.mkdir()
    np.save(labels / "tube_labels.npy", [0, 1])
    np.save(embeddings / "tube_embeddings.npy", np.zeros((2, 4), dtype=np.float32))
    np.save(ids / "tube_xuhao.npy", [1, 2])
    out = tmp_path / "model"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train", "--embeddings_dir", str(embeddings), "--labels_dir", str(labels),
            "--xuhao_dir", str(ids), "--output_dir", str(out), "--num_classes", "2",
            "--epochs", "3", "--dim_input", "4", "--dim_hidden", "4",
            "--num_heads", "1", "--num_inds", "2", "--num_layers", "1",
        ],
    )
    # The training-loss minimum differs from both the F1 maximum and final epoch.
    scores = iter([(0.4, 0.95), (0.1, 0.80), (0.3, 0.85)])

    def train_epoch(model, loader, criterion, optimizer, device):
        assert next(iter(loader))["labels"].tolist() == [[0, 1]]
        optimizer.step()
        return next(scores)

    monkeypatch.setattr(train, "train_epoch", train_epoch)
    train.main()
    best = torch.load(out / "checkpoint_best.pt", map_location="cpu", weights_only=True)
    latest = torch.load(out / "checkpoint_latest.pt", map_location="cpu", weights_only=True)
    assert (best["epoch"], best["best_loss"]) == (2, 0.1)
    assert latest["epoch"] == 3


def test_opposite_target_scores_use_the_same_source_artifact(tmp_path):
    model = tmp_path / "train_bln"
    model.mkdir()
    checkpoint = model / "checkpoint_best.pt"
    torch.save({"class_list": ["A", "B"], "marker_columns": COMMON_MARKERS}, checkpoint)
    # Any attempt to inspect other epochs when reporting a low target score must fail.
    (model / "checkpoint_latest.pt").write_bytes(b"unused")
    for target, cm in (("bue", [[5, 0], [0, 5]]), ("vie14", [[0, 5], [5, 0]])):
        raw = tmp_path / target
        raw.mkdir()
        np.save(raw / "agg_confusion.npy", cm)
        normalize_evaluation(
            "set_transformer_only", raw, model, train_center="bln", test_center=target
        )
        meta = json.loads((raw / "eval_meta.json").read_text(encoding="utf-8"))
        assert meta["model_artifact"] == str(checkpoint.resolve())
        np.testing.assert_array_equal(np.load(raw / "agg_confusion.npy"), cm)

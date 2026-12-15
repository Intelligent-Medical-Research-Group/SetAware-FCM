"""Shared checkpoint selection policy for the patient-level MIL trainers."""

from __future__ import annotations

import argparse
from copy import copy
from dataclasses import dataclass

from torch.utils.data import DataLoader

from dataio.patient_dataset import PatientLevelDataset, patient_collate


@dataclass
class TrainSummary:
    best_epoch: int
    best_metric: float
    best_path: str
    latest_path: str
    label_to_idx: dict[str, int]
    selection_sheet: str
    selection_metric: str = "macro_f1"


def parse_training_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    args = parser.parse_args()
    if args.train_sheet.casefold() not in {"train", "training"}:
        parser.error("--train_sheet must name the train or training sheet.")
    if args.val_sheet is None:
        args.val_sheet = args.train_sheet
    if args.val_sheet != args.train_sheet and args.val_sheet.casefold() not in {"val", "validation"}:
        parser.error("--val_sheet must match --train_sheet or name a separate validation/val sheet.")
    return args


def selection_loader(args: argparse.Namespace, train_ds: PatientLevelDataset) -> DataLoader:
    """Score each eligible patient once, in a fixed order, after the epoch."""
    if args.val_sheet == args.train_sheet:
        # Share the filtered patient records without changing the training sampler.
        selection_ds = copy(train_ds)
        selection_ds.random_sample = False
    else:
        selection_ds = PatientLevelDataset(
            args.split_xlsx,
            args.val_sheet,
            label_to_idx=train_ds.label_to_idx,
            filter_mode=args.filter_mode,
            max_cells_per_tube=args.max_cells_per_tube,
            random_sample=False,
            seed=args.seed,
        )
        train_ids = {record.patient_id for record in train_ds.records}
        if any(record.patient_id in train_ids for record in selection_ds.records):
            raise ValueError("The separate validation sheet overlaps the training patients.")
    return DataLoader(selection_ds, batch_size=1, shuffle=False, collate_fn=patient_collate, num_workers=0)

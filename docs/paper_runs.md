# Paper experiment configurations

The paper schedules and dataset-specific recipes document the authors’ training-only selection protocol. The original checkpoint roles, epochs and source hashes are retained. No clinical event rows, patient identifiers, original split workbooks, prediction rows or model weights are included.

## What is provided

| Files | Meaning |
| --- | --- |
| `configs/paper/manuscript_*.json` | Five executable architecture/schedule recipes derived from Methods 2.3 of the manuscript inspected on 2026-11-05. They are not identified final runs. |
| `configs/paper/historical/*_train.json` | Eight patient training configurations with the author-corrected selection sheet. |
| `configs/paper/historical/*_eval.json` | Eight matching evaluation recipes with explicit effective cohort, cell-cap and seed controls. |
| `configs/paper/evidence.json` | Source hashes, checkpoint roles and epochs, the author correction and unresolved inputs. |
| `configs/patient_{ca_mil,taca_mil}_evaluate.example.json` | Portable examples for evaluation of a fixed patient model. |

Every paper recipe sets `clinical_reproduction_verified` to `false`. Configuration recovery and CLI validation are not rerunning the clinical experiment. A file hash identifies an inspected record. It does not make a private record public or prove that an unavailable checkpoint has been reproduced.

## Source evidence and paper mapping

The inspected manuscript has Methods 2.3 for training and 2.4 for metrics, Table 2 for cell classification, Table 3 for patient classification, and Table 4 for cross-centre transfer. `evidence.json` records the inspected manuscript hash and the hash of `patient_and_gate_level_large_tables.xlsx`, sheet `Sources`, together with exact source-row numbers. Both original documents are maintained outside this software release.

The workbook identifies all eight proposed-model patient table sources. Their adjacent `eval_config.json` files retain saved training arguments, and their `summary.json` files record effective evaluation settings and checkpoint epochs. Only whitelisted nonidentifying configuration fields and checksums are exported. One selected checkpoint was available for a weights-only metadata check, the ZZ6B TACA-MIL epoch-156 checkpoint. No checksum is invented for the seven unavailable selected patient checkpoints or the unavailable selected cell checkpoints.

| Dataset | CA-MIL checkpoint | TACA-MIL checkpoint | TACA-MIL layers / inducing points / seed / weight decay |
| --- | --- | --- | --- |
| Z2JW (`09_Z2JW_LMD`) | latest, epoch 160 | best, epoch 54 | 1 / 8 / 2024 / 0.0001 |
| ZZ6B (`14_ZZ6B`) | latest, epoch 160 | best, epoch 156 | 1 / 8 / 7 / 0.001 |
| ZZYA (`15_ZZYA`) | latest, epoch 160 | latest, epoch 160 | 2 / 16 / 42 / 0.0001 |
| Z27 | latest, epoch 160 | best, epoch 36 | 2 / 16 / 42 / 0.0001 |

All recovered patient runs use tiny MAE encoders, 160 training epochs, learning rate 0.0001, a training cap of 5,000 cells per tube, and `filter_mode=count`. CA-MIL uses seed 42 and weight decay 0.0001 in all four datasets. TACA-MIL uses hidden dimension 128 and four heads. These dataset variants take precedence over a generic manuscript-default recipe when tracing a particular table source.

### Checkpoint selection

On 14 December 2026 the authors clarified that all reported models were selected using training data alone. The earlier public release incorrectly specified the test sheet for patient checkpoint monitoring and incorrectly described target-centre scores as a selection criterion. The `selection_correction` entry in [evidence.json](../configs/paper/evidence.json) identifies the affected fields and records the checksum of the earlier metadata. The original input hashes are unchanged. This correction is based on the authors’ clarification. The software tests did not reconstruct the private logs or rerun the clinical experiments.

**Patient classification (Table 3).** Both patient trainers use `--train_sheet train --val_sheet train` in the paper recipes. After each epoch a deterministic pass over the training patients produces the macro F1 used for `checkpoint_best.pt`. This score measures training performance. The final epoch also yields `checkpoint_latest.pt`. The CA-MIL results use the final epoch for all four cohorts. TACA-MIL uses the best training checkpoint for Z2JW, ZZ6B and Z27 and the final epoch for ZZYA. Only the evaluation command reads `--sheet test`, after the checkpoint has been fixed.

**Cross-centre transfer (Table 4).** Each direction uses source-centre training data to choose a model. Fix its weights before evaluating it at the target centre. Do not rank checkpoints by target-centre results. The six directions are retrospective transfers across three datasets.

**Other protocols.** A new study may explicitly specify a separate patient-disjoint `validation` sheet. For the two-partition paper workflow run the manifest validator with `--splits train test`. A training score is not an independent validation estimate.

### Nullable CLI options are not the effective historical cohort

The Z2JW and Z27 TACA-MIL historical evaluation CLI records contain null filtering, cell-cap and seed options. Their associated summaries nevertheless record `filter_mode=count`, a 5,000-cell cap and the saved training seed. The old evaluator restored these values. The released evaluator has different omission semantics, so the historical evaluation recipes pass the recorded effective values explicitly. For ZZ6B, a recorded null seed becomes zero in the dataset, and evaluation truncation is nonrandom. All recovered evaluation summaries have `random_sample=false`, meaning the first 5,000 rows are used rather than a new random draw.

The recovered CA-MIL and TACA-MIL evaluation recipes therefore use the same explicit `count` cohort and 5,000-cell cap within each dataset. This does not by itself prove identical patients without the original private split workbook. `count` retains the modal tube count and can exclude other patients, so cohort counts must be checked rather than assumed.

## Running a recipe

Run from the repository root after installing the documented environment. Set `FCM_DATA_ROOT` and `FCM_OUTPUT_ROOT` to your own authorized input and result directories. Dry-run mode prints the command without opening data or checkpoints and leaves missing environment variables visible:

```bash
python scripts/run_experiment.py configs/paper/manuscript_mae_pretrain.json --dry-run
python scripts/run_experiment.py configs/paper/historical/14_ZZ6B_taca_mil_train.json --dry-run
```

Execution refuses missing environment substitutions. A historical patient training recipe additionally requires `FCM_MAE_CHECKPOINT`, the intended pretrained encoder. Evaluation requires `FCM_PATIENT_CHECKPOINT`, the selected model file corresponding to that dataset, method and checkpoint role. An arbitrary available file is not a replacement for the selected file. Inspect the recipe's `unresolved` list before running:

```bash
export FCM_MAE_CHECKPOINT=/authorized/artifacts/pretrained_encoder.pt
export FCM_PATIENT_CHECKPOINT=/authorized/artifacts/selected_patient_checkpoint.pt
python scripts/run_experiment.py configs/paper/historical/14_ZZ6B_taca_mil_eval.json \
  --record-dir "$FCM_OUTPUT_ROOT/zz6b_taca_mil_provenance"
```

The manuscript-only CTransformer recipe requires `FCM_CELL_INIT_MODE=random` or `from_pretrain` and an explicitly supplied `FCM_TRAIN_SEED`. For random initialization, `FCM_MAE_CHECKPOINT=unused` satisfies substitution and the trainer ignores that path. For pretrained initialization, it must identify the actual compatible encoder. The source workbook's cell-model directory names mention `random` or `random_2`; these are path hints, not inspected checkpoint metadata, and do not verify the final initialization or seed. Do not assume that every paper cell result used an MAE-initialized classifier.

The manuscript PACTransformer recipe describes the Zhongnan 512-hidden, 8-head, 6-layer variant only. It requires `FCM_NUM_CLASSES` and `FCM_TRAIN_SEED`. Do not apply it unchanged to other datasets. Export train and held-out CTransformer embeddings separately, using the same chosen classifier checkpoint, marker mapping and class mapping, as described in [training](training.md).

## Zhongnan cell metrics

Table 2 and Supplementary Tables S2 and S3 use the same set of classes for
macro sensitivity, specificity, F1 and mean one-vs-rest balanced accuracy.
Start from the full confusion matrix with true labels in rows. For each
class with a nonzero row sum, calculate one-vs-rest metrics using **all**
events. Then take the unweighted mean across those classes. Round only
after aggregation. Overall accuracy is the fraction of correct predictions
and is a separate quantity.

The paper's Zhongnan test set has 29 output labels and 26 supported rows.
IDs 19, 25 and 27 have no reference events in that split. A different
evaluation set may have a different number of supported labels. Do not
drop events predicted into an unsupported class or shrink the output layer.
For an unsupported class, retain false positives and specificity when
defined. Its sensitivity, F1 and balanced accuracy are undefined. A class
with positive support and no true positives contributes zero to macro F1.

For PACTransformer, set FCM_CELL_CHECKPOINT to the fixed checkpoint, set
FCM_DATA_ROOT and FCM_OUTPUT_ROOT, then run the dedicated evaluation recipe.

    python scripts/run_experiment.py configs/zhongnan_evaluate.example.json

The recipe selects the Zhongnan_Hospital dataset key and keeps all 29
outputs. For older PAC checkpoints without a dataset key, 29 outputs
trigger the same policy and a warning. For another 29-class cohort, pass
the dataset key explicitly to override that fallback. The command-line
key takes precedence over checkpoint metadata. Check the in_macro column
in metrics_per_class.csv and macro_class_count in overall_metrics.csv.
The release contains synthetic checks. The original clinical confusion
matrices are required to verify exact historical scores.

## What remains author-supplied

- Original private partition identities, preprocessing/marker-mapping identities and pretrained encoder identities. The [cohort-specific split descriptions](preprocessing.md#cohorts-and-partitions-reported-in-the-manuscript) do not establish the original random seeds or complete membership records.
- Seven selected patient checkpoint files/checksums and the selected cell-model checkpoint metadata. Recovered patient arguments and roles are available even when the selected file is not.
- Exact historical environment build, per-run process count and complete initialization/sampling state. A pinned new release environment is not evidence of an identical historical binary environment.
- Complete dataset-specific cell and baseline hyperparameters, cached-embedding identities, and baseline fitted-artifact checksums. The source workbook locates model outputs but is not a complete hyperparameter log.
- A complete source-to-checkpoint manifest for all baselines and the six source-to-target transfers in Table 4.
- A clinical rerun and numerical comparison against the paper's metrics. The release regression tests use synthetic or nonclinical inputs only.

These gaps are machine-readable in the evidence and recipe files. A paper-specific software tag fixes the released code version, not missing data or unverified historical results. Restricted clinical measurements can remain private; their absence should be distinguished from recoverable configuration metadata.

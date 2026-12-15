# Changelog

## 1.0.3 — 2026-12-15

- List the five cell-level and four patient-level cohorts used in the study.
  Distinguish them from additional dataset configurations in the repository.
- Document the Z27 FCS subset with 102 training patients and 24 test patients.
- Update the release and citation metadata. Model training, evaluation,
  dependencies and reported results are unchanged.

## 1.0.2 — 2026-12-14

- Align Zhongnan cell-level macro metrics with Table 2 and Supplementary
  Tables S2 and S3. Aggregate over classes with positive reference support.
  The reported test set has 26 such classes among 29 outputs.
- Retain the complete confusion matrix and predictions for all outputs.
  A prediction into an unsupported class still counts as an error.
- Add a Zhongnan evaluation recipe and synthetic regression checks.
  Training, checkpoint selection and patient evaluation are unchanged.
  This software update does not rerun the clinical experiments.

## 1.0.1 — 2026-12-14

- Correct the paper selection policy following author clarification. Use training
  patients alone for model selection and source training data alone for transfers.
- Correct the CA-MIL and TACA-MIL defaults, recipes and reporting fields. Reject
  held-out sheets in training. Use the test sheet only for a fixed model.
- Preserve the original public metadata reference, input hashes, checkpoint roles
  and epochs. Clinical metrics were not recomputed.
- Add synthetic regression tests for selection and transfer reporting.

## 1.0.0 — 2026-11-05

- Retain the flat, model-centred source layout from the earlier public
  source snapshot, commit `116fcc3846b748d54c4ddc4f6d4bcfb53879572b`.
- Add version-fixed Python 3.9.25 / PyTorch 2.8.0 CUDA 12.8 and CPU profiles,
  package metadata, source-distribution manifests and CI.
- Add five manuscript-derived recipes and sixteen recovered historical
  patient train/eval recipes, with sanitized source hashes and explicit
  unresolved evidence rather than invented final-run settings.
- Document prepared-CSV preprocessing, patient-level partition rules and
  method-specific feature handling; add a strict local manifest validator.
- Publish the regression suite, synthetic examples, collective software
  citation metadata and third-party attention-code notice.
- Adopt the MIT project license, authorized on 2026-11-05, retaining third-party notices.
- Repair binary/noncontiguous LR class decoding, missing patient-split rejection,
  deterministic FlowCat/GMM sampling, and explicit patient tube identity.
- Invalidate Set Transformer caches when input content or configuration changes;
  apply shared manifest path remapping in CTransformer and Set Transformer.
- Compute PAC AP point estimates on the complete valid test set and remove
  positive-class enrichment from capped bootstrap pools. Return undefined
  interval bounds for caps too small to represent both classes; capped
  intervals remain approximate.
- Remove unrelated reference-workbook access for explicit DeepCyTOF epochs.
- Convert all sixteen known-defect regressions into ordinary tests and add
  boundary coverage. Corrected behavior can change affected historical outputs;
  clinical results have not been rerun.

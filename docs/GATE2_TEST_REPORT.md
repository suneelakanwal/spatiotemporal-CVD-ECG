> **Superseded by `GATE2_VERIFICATION_REPORT.md`.** Kept as a record. Its interval claims were checked for AUROC only.

# Gate 2: implementation and test report

**Result:** 108 of 108 tests pass (83 seconds on 4 cores). All 10 deliberately planted bugs are detected. All model tests used **artificial data**. No version 2 model has been trained on the cohort.

```
python -m pytest -q -n auto -W ignore tests
python scripts/check_tests_catch_leaks.py /tmp/planted
```

## 1. Leakage

| Safeguard | Test |
|---|---|
| Imputer, scaler, SMOTE and graph senders use fitting rows only, in every inner fold and in the refit | `test_preprocessing_smote_and_graph_receive_fitting_rows_only` |
| Held-out rows do not change what preprocessing learned | `test_preprocessing_is_learned_from_training_rows_only` |
| Corrupting test features and flipping test labels changes no setting, epoch, calibration or threshold | `test_outer_test_patients_cannot_influence_selection` (4 models) |
| Inner-validation and test rows never reach fitting | `test_inner_validation_rows_never_reach_fitting` |
| The final refit uses outer-training rows only | `test_final_refit_uses_outer_training_rows_only` |
| Calibration and thresholds come from the frozen selection | `test_thresholds_and_calibration_are_taken_from_the_frozen_selection` |
| Neighbours are always training patients | `test_neighbours_are_training_patients_even_with_duplicates` |
| A held-out patient does not affect anyone else's prediction | `test_held_out_patients_do_not_affect_anyone_else` (9 graph models) |
| Graph building cannot receive labels | `test_graph_construction_cannot_receive_labels` |
| Test folds stay locked without a frozen protocol, or after a configuration or selection change | `test_test_folds_are_locked` |
| The pilot creates no test predictions | `test_pilot_produces_no_test_output` |
| Random labels give AUROC near 0.5 | `test_random_labels_score_at_chance` |

## 2. Does the graph reach the classifier?

| Check | Result |
|---|---|
| Gradients reach every graph weight | yes, for every model with neighbours |
| Changing only a patient's neighbours changes that patient's prediction | yes; no change in the no-neighbour control |
| Planted signal that exists only in the neighbours | graph and all five fusion models exceed AUROC 0.8 on new artificial patients |
| Same signal without a graph (MLP, no-neighbour control) | stays within 0.1 of chance (0.5) |

This shows the graph **can** carry information. It does not show that it helps on Framingham.

## 3. Can the tests fail?

Ten bugs were planted, one at a time, in a copy of the code:

1. preprocessing fitted on validation rows
2. training on validation rows
3. refitting on test rows
4. thresholds chosen on the test fold
5. held-out patients used as neighbours
6. GAT output discarded before the classifier
7. protocol lock ignored
8. changed selection accepted after freezing
9. repeated predictions treated as different patients
10. SMOTE inventing category values

**The first attempt caught 9.** Bug 1 was missed, so a test was added that watches the fitting steps directly. All 10 are now caught.

## 4. Problems found and fixed at Gate 2

| Problem | Fix |
|---|---|
| The plain patient bootstrap is too narrow, including for single models | variance between repeats added; Nadeau-Bengio for comparisons (design, section 5.4) |
| Bootstrap AUPRC intervals sat too high | intervals centred on the estimate |
| The calibration plot failed with the current pandas version | fixed; covered by the end-to-end test |
| The runtime estimate was too low | now 3.5 to 4 hours for the full experiment and 10 minutes for the pilot |

## 5. Reproducibility

- The same seed gives byte-identical prediction files on the same machine (random forest, scalar gate, Bi-LSTM). Other hardware or package versions may differ slightly.
- A saved scalar-gate checkpoint reproduces its predictions.
- Saved per run: configuration, data and code hashes, git commit, seed, split, every tuning candidate, inner and test predictions, thresholds, calibration, checkpoint, preprocessing, training history, package versions and CPU.
- Original `src/` files are unchanged.
- Version 1 runs are archived. Hashes of all 594 files are in `superseded/framingham_v1_manifest.json`.

## 6. Architecture

![Architecture](figures/architecture.png)

| Network | Parameters |
|---|---|
| mlp | 1,601 |
| gat | 4,929 |
| fusion_fixed | 6,497 |
| fusion_global | 6,499 |
| fusion_concat | 8,577 |
| scalar_gate | 6,562 |
| feature_gate | 8,577 |
| bilstm_t1 | 4,290 |
| bilstm_t5 | 4,290 |

Controls and imbalance or imputation variants have the same size as their parent model.

## 7. What these tests do not show

- That any model performs well on the cohort.
- That interval coverage for graph networks matches the simpler models that were simulated.
- That the code is free of every possible error. The tests cover the risks listed above.

## 8. For review before the pilot

1. Accept the **adjusted patient bootstrap** for single-model intervals. It replaces the plain bootstrap from Gate 1.
2. Accept a full experiment of 3.5 to 4 hours.
3. Approve the pilot: 6 models, 2 outer folds, validation results only.

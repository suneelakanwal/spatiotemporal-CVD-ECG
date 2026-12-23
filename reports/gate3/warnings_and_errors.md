# Warnings and errors

**No model run failed.** No non-finite loss, non-finite score or constant prediction occurred.

## Warnings from the pilot

| Warning | Meaning | Effect on results | Proposed action |
|---|---|---|---|
| `'C' was deprecated in version 1.10` (scikit-learn) | the logistic regression setting will be renamed in version 1.14 | none | fix package versions, see proposal 1 |
| `not needed to import enable_iterative_imputer` | an import is no longer required | none | none |
| `ResourceWarning: unclosed file` | small files are read without being closed explicitly | none | tidy up only if the code is changed for another reason |

## Problems in the Gate 3 diagnostic scripts, not in the pipeline

| Problem | Resolution |
|---|---|
| The repeat runs were first started without a limit on processor threads. They became very slow, and gradient boosting did not finish | stopped and restarted with one thread per process, as the pilot itself does. The runs completed before the restart were kept: they equal the pilot byte for byte |
| The gate summary first averaged both weights, which always gives 0.5 | corrected to the graph weight alone, and both gate folds repeated |

## Verified pipeline

No file in `cvd/`, `configs/`, `tests/` or the pilot runner was changed.

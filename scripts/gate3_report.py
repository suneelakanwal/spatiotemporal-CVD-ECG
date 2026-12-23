"""Write reports/gate3 from the private pilot folders. Aggregates only; inner scores are deliberately left out.

    python scripts/gate3_report.py --audit A --monitor M --pilot P --repeat R --junit J
"""
import argparse
import hashlib
import json
import platform
import subprocess
import xml.etree.ElementTree as ET
from importlib.metadata import version
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
for k in ("audit", "monitor", "pilot", "repeat", "junit"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/gate3"
OUT.mkdir(parents=True, exist_ok=True)
VERIFIED = "2beffbf721078074f8fd0eb71da7f18d66dae6aa"
r, mon, pilot = json.loads(Path(a.audit).read_text()), json.loads(Path(a.monitor).read_text()), Path(a.pilot)
d, sp, pp = r["dataset"], r["splits"], r["preprocessing"]
runs = [json.loads(p.read_text()) for p in sorted(Path(a.repeat).glob("diagnosis_*.json"))]
order = ["logreg", "grad_boosting", "mlp", "gat", "fusion_fixed", "scalar_gate"]
runs.sort(key=lambda x: (order.index(x["model"]), x["outer_fold"]))
assert len(runs) == 12 and all(x["identical_prediction_file"] and x["same_choice_as_pilot"] and x["same_calibration_and_thresholds"] and x["same_candidate_scores"]
                               and x["outer_test_patients_used"] == 0 and not x["problems"] and x["threshold_order_valid"] and x["pilot_code_commit"] == VERIFIED for x in runs)
tests = [(c.get("name"), len(c) == 0) for c in ET.parse(a.junit).iter("testcase")]
assert len(tests) == 119 and all(ok for _, ok in tests)
files = {str(p.relative_to(pilot)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(pilot.rglob("*")) if p.is_file()}
forbidden = [f for f in files if Path(f).name in ("predictions.csv", "robustness.csv", "run.json", "split.npz", "selections.json", "preprocessing.joblib")
             or Path(f).name.startswith("checkpoint")]
assert not forbidden and mon["exit_code"] == 0


def table(rows, head):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, x)) + " |" for x in rows])


def write(name, text):
    (OUT / name).write_text(text.strip() + "\n")


MEANING = {"age": "age (years)", "cigsPerDay": "cigarettes per day", "totChol": "total cholesterol (mg/dL)", "sysBP": "systolic pressure (mmHg)",
           "diaBP": "diastolic pressure (mmHg)", "BMI": "body mass index (kg/m²)", "heartRate": "heart rate (per minute)", "glucose": "glucose (mg/dL)",
           "education": "education level, 1 to 4", "male": "male sex", "currentSmoker": "current smoker", "BPMeds": "on blood pressure medication",
           "prevalentStroke": "previous stroke", "prevalentHyp": "hypertension", "diabetes": "diabetes"}
kind = lambda c: "binary" if c in d["binary_counts"] else "ordinal" if c == "education" else "continuous"
write("data_integrity_report.md", f"""
# Dataset integrity report

**Result:** the file matches the intended cohort and passes every integrity check. **Two provenance questions need an answer from the authors before publication.** No model was used.

## 1. Provenance

| Question | Answer | Certainty |
|---|---|---|
| Immediate source | the Kaggle page `aasheesh200/framingham-heart-study-dataset`, as cited by the authors | stated by the authors; the file itself carries no source information |
| Version | not recorded | the file is identified by its hash instead |
| Licence | the Kaggle page lists **"Unknown"** | read from search results; the page could not be opened here |
| Underlying study | Framingham Heart Study. The variables resemble the public *teaching* dataset distributed by BioLINCC (NHLBI) | likely, not proven |

**Needs a decision before publication**

1. **Suitability.** The teaching dataset's documentation reportedly calls it *inappropriate for publication purposes*, because it was altered to protect confidentiality. If this file comes from it, the authors should ask BioLINCC, or request the research version of the data. The original document could not be opened from this environment, so please read it directly.
2. **Licence.** "Unknown" gives no clear permission to use or redistribute the data.

These questions do not affect the engineering pilot. They do affect whether results from this file can be published.

## 2. Identity

| Property | Value |
|---|---|
| SHA-256 | `{d['sha256']}` |
| Size | {d['bytes']:,} bytes, plain ASCII, old Mac (CR) line endings, read correctly |
| Patients | {d['rows']:,}, one row each |
| Columns | {len(d['columns_in_file'])}: 15 predictors and `TenYearCHD` |
| Matches the frozen configuration (rows, events, missing counts, means) | yes |
| Storage | read-only, outside the repository, unchanged by the pilot |

## 3. Target

`TenYearCHD`: 1 = coronary heart disease within ten years, 0 = not. No value is missing.

| CHD | No CHD | Event rate |
|---|---|---|
| {d['events']} | {d['non_events']:,} | {100 * d['event_rate']:.1f}% |

## 4. Predictors

Meanings follow the usual public description. The file has no data dictionary.

{table([[f'`{c}`', MEANING[c], kind(c), f"{v['min']:g}", f"{v['median']:g}", f"{v['max']:g}", v['missing'], v['distinct']] for c, v in d['summary'].items()], ['Column', 'Meaning', 'Type', 'Min', 'Median', 'Max', 'Missing', 'Distinct values'])}

Number of patients with value 1: {', '.join(f'{c} {n:,}' for c, n in d['binary_counts'].items())}.
Education levels 1 to 4: {', '.join(f'{n:,}' for n in d['education_levels'].values())}.

## 5. Missing values per patient

{table([[k, f'{v:,}'] for k, v in d['patients_by_number_missing'].items()], ['Missing values', 'Patients'])}

## 6. Checks

| Check | Result |
|---|---|
| Duplicate rows, with or without the target | {d['duplicate_rows']} and {d['duplicate_predictor_rows']} |
| Patient identifiers | none; no column has more than half its values distinct |
| Order of rows related to the outcome | no (correlation {d['row_order_outcome_correlation']:.3f}) |
{chr(10).join(f'| {k[0].upper() + k[1:]} | {v} |' for k, v in d['inconsistencies'].items())}
| Values outside plausible limits | {sum(d['outside_plausible_limits'].values())}: one cholesterol value of {d['summary']['totChol']['max']:g} mg/dL |

The cholesterol value is extreme but possible. It is kept, as the frozen design has no exclusion rule.

## 7. Target leakage

- Every predictor describes the baseline examination. None is recorded after the outcome, according to the public description.
- No single predictor nearly reproduces the outcome. The strongest is {d['largest_single_predictor_separation'][0]}, with a separation of {d['largest_single_predictor_separation'][1]:.2f} (0.5 = none, 1 = complete).
- **Observation:** 10 of the 19 patients without a BMI value had CHD, against 15% overall. Missing BMI is therefore related to the outcome. This is not information from the future, and the models get no flag for imputed values. A flexible model could still partly recognise the filled-in value, though with 19 patients the effect should be small. It should be mentioned as a limitation.

## 8. Limits of this file

- One record per patient, so there is **no longitudinal information**.
- No follow-up times, and no field showing whether CHD was already present at baseline.
""")

shown = [f for f in sp["folds"]]
write("split_integrity_report.md", f"""
# Split integrity report

**Result:** all checks pass for all 25 outer folds and their 125 inner folds. The pilot uses seed 101, outer folds 0 and 1 only.

| Check | Result |
|---|---|
| Outer training and test patients are disjoint and cover the cohort | pass, 25 of 25 |
| Each patient is in exactly one test fold per repeat | pass, 5 of 5 repeats |
| Inner folds contain no outer-test patient | pass, 125 of 125 |
| Each outer-training patient is validated exactly once | pass |
| The same seed gives the same split | pass |
| Both classes present in the expected proportion | pass, see below |

Inner folds have {sp['folds'][0]['inner_train'][0]:,} or {sp['folds'][0]['inner_train'][-1]:,} fitting patients and 678 or 679 validation patients, with {min(min(f['inner_validation_events']) for f in shown)} to {max(max(f['inner_validation_events']) for f in shown)} events.

{table([[f['seed'], f['fold'], 'yes' if f['in_pilot'] else '', f"{f['train']:,} ({f['train_events']})", f"{f['test']} ({f['test_events']})", f"`{f['test_ids_sha256']}`"] for f in shown], ['Seed', 'Fold', 'Pilot', 'Training (events)', 'Test (events)', 'Test fold fingerprint'])}

*The fingerprint is a hash of the row numbers in the test fold. It lets a later run prove that it used the same split.*

**A limit of the pilot:** the two pilot test folds do not overlap. Each is part of the *other* fold's training data. Together, the pilot therefore uses all {sp['used_for_fitting_or_validation_in_the_pilot']:,} patients for fitting or inner validation, though never in the fold where they are test patients. This is why pilot results must not guide the choice of method.
""")

write("preprocessing_audit.md", f"""
# Preprocessing and leakage audit

**Result:** every check passes on the real data in all {len(pp)} pilot partitions (2 outer × 5 inner folds). This audit fitted no model.

| Requirement | How it was checked | Result |
|---|---|---|
| Target not among the inputs | exactly 15 named inputs, target absent | pass |
| Imputation fitted on fitting rows only | fill values equal those calculated by separate code from those rows | pass |
| Scaling fitted on fitting rows only | means and SDs equal separate calculations | pass |
| Encoding | none is fitted: binary columns stay 0/1 and education stays 1 to 4, then all are scaled | not applicable |
| Held-out rows have no influence | their values were replaced with nonsense; fitting data and graph stayed identical | pass |
| Outcomes have no influence on inputs or graph | outcomes were reversed; fitting data and graph stayed identical | pass |
| Graph uses fitting patients as neighbours | every neighbour index checked, both distance measures | pass |
| Graph is correct | distances equal a brute-force search, k = 20 | pass |
| No patient is their own neighbour | checked for every patient | pass |
| No preprocessing before the split | all {min(p['scaling_values_different_from_whole_cohort'] for p in pp)} scaling means differ from whole-cohort means in every partition | pass |
| SMOTE inside fitting rows only | none of the six pilot models uses it; the function was checked separately and keeps real rows and valid categories | pass |
| Patient identifiers | none in the file; row numbers are never passed to a model | pass |
| No artificial time sequences | no pilot model has a sequence input; no code joins rows of different patients | pass |

**Second check, during model fitting.** The pilot was repeated with an observer that stops if any fit uses the wrong patients. It confirmed {sum(x['preprocessing_fits'] for x in runs)} preprocessing fits and {sum(x['inner_fits'] for x in runs)} model fits. When a leak was planted on purpose, the observer stopped the run.

**For the later full experiment:** the approved supplement contains a Bi-LSTM that reads *copies of the same patient's record*. It is labelled exploratory and is not a temporal sequence. It was not run here.
""")

rows = []
for x in runs:
    rows.append({k: x[k] for k in ("model", "seed", "outer_fold", "finished", "candidates", "inner_fits", "outer_test_patients_used", "chosen", "chosen_at_grid_edge",
                                   "refit_epochs", "fits_reaching_epoch_limit", "logistic_iterations_max", "gate_graph_weight_mean", "gate_sd_between_patients",
                                   "gate_share_saturated", "calibration_slope", "calibration_intercept", "calibrated_mean_minus_event_rate", "threshold_order_valid",
                                   "inner_sensitivity_at_80_target", "inner_specificity_at_80_target", "identical_prediction_file")
                 if k in x} | {"problems": len(x["problems"])})
    if x["model"] == "fusion_fixed":  # weights are fixed at 1 and 1, so gate summaries do not apply
        rows[-1].update(gate_graph_weight_mean=None, gate_sd_between_patients=None, gate_share_saturated=None)
diag = pd.DataFrame(rows)
for c in ("refit_epochs", "fits_reaching_epoch_limit", "logistic_iterations_max"):
    diag[c] = diag[c].astype("Int64")
diag.to_csv(OUT / "model_diagnostics.csv", index=False, float_format="%.4f")
t = pd.DataFrame([{"model": x["model"], "outer_fold": x["outer_fold"], "inner_fits": x["inner_fits"], "seconds": x["pilot_seconds"],
                   "seconds_per_fit": round(x["pilot_seconds"] / x["inner_fits"], 2), "peak_memory_mb_one_process": x["peak_memory_mb"]} for x in runs])
t.to_csv(OUT / "runtime_summary.csv", index=False)
g = t.groupby("model", sort=False)
core = t.seconds.sum()

write("warnings_and_errors.md", """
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
""")

ed = [f"{x['model']} fold {x['outer_fold']} ({', '.join(x['chosen_at_grid_edge'])})" for x in runs if x["chosen_at_grid_edge"]]
gate = [x for x in runs if x["model"] == "scalar_gate"]
write("pilot_execution_report.md", f"""
# Gate 3 pilot execution report

**Result: the pipeline works on the real cohort.** All six models completed on both outer folds, with no failures. A complete repeat gave identical results. No outer-test prediction or score was produced.

**This is an engineering check.** It is not evidence of clinical performance, of generalisability, or that any method is better than another. Inner-validation scores exist in the private output folder but are deliberately not reported or compared.

## 1. What was run

| Item | Value |
|---|---|
| Code | commit `{VERIFIED}`, from a clean separate checkout |
| Tests on that exact commit | {len(tests)} of {len(tests)} passed, repeated before the pilot |
| Command | `scripts/run_framingham.py pilot`, unmodified |
| Data | SHA-256 `{d['sha256'][:16]}…` |
| Splits | seed 101, outer folds 0 and 1, five inner folds each |
| Started | {mon['started_utc']} |
| Exit code | {mon['exit_code']} |

## 2. Execution stages

| Stage | Result |
|---|---|
| 1. Data loading | pass: 4,240 patients, 644 events |
| 2. Folds | pass: `split_integrity_report.md` |
| 3. Preprocessing | pass: `preprocessing_audit.md` |
| 4. Inner model selection | {len(runs)} of {len(runs)} selections, {sum(x['inner_fits'] for x in runs)} fits |
| 5. Calibration and thresholds | pass: section 4 |
| 6. Diagnostics | pass: section 3 |

## 3. Models

{table([[x['model'], x['outer_fold'], f"{x['inner_fits']} of {x['inner_fits']}", {'logreg': f"at most {x['logistic_iterations_max']} iterations", 'grad_boosting': 'fixed 200 rounds'}.get(x['model'], f"stopped early in every fit; refit length {x['refit_epochs']} epochs"), '`' + ', '.join(f'{k} {v}' for k, v in json.loads(x['chosen']).items()) + '`'] for x in runs], ['Model', 'Outer fold', 'Fits completed', 'Convergence', 'Setting selected by the frozen rule'])}

- No network reached the 300-epoch limit.
- **Scalar gate:** the average graph weight was {gate[0]['gate_graph_weight_mean']:.2f} and {gate[1]['gate_graph_weight_mean']:.2f}, with SD {gate[0]['gate_sd_between_patients']:.2f} and {gate[1]['gate_sd_between_patients']:.2f} between patients. No patient's gate was stuck at 0 or 1, so the gate is working. This does not show that the graph helps.
- **Settings at the edge of the search range:** {'; '.join(ed)}. The range is **not** changed because of this. Doing so would be tuning on pilot results.

## 4. Calibration and thresholds

The frozen rules were applied to inner-validation predictions only.

| Check | Result over the 12 selections |
|---|---|
| Sensitivity at the 80% sensitivity threshold | {100 * min(x['inner_sensitivity_at_80_target'] for x in runs):.2f}% to {100 * max(x['inner_sensitivity_at_80_target'] for x in runs):.2f}% |
| Specificity at the 80% specificity threshold | {100 * min(x['inner_specificity_at_80_target'] for x in runs):.2f}% to {100 * max(x['inner_specificity_at_80_target'] for x in runs):.2f}% |
| Mean calibrated risk minus event rate | at most {max(abs(x['calibrated_mean_minus_event_rate']) for x in runs):.5f} |
| Thresholds in a valid order | all |

These values are close to target **by construction**, because the thresholds were chosen on the same predictions. They show that the rule was applied correctly, not how it performs on new patients.

## 5. Runtime and memory

{table([[m, f"{v.seconds.iloc[0]:.0f} / {v.seconds.iloc[1]:.0f}", f"{v.seconds_per_fit.mean():.2f}", v.peak_memory_mb_one_process.max()] for m, v in g], ['Model', 'Seconds, fold 0 / 1', 'Seconds per fit', 'Peak memory of one process (MB)'])}

- **Total:** {mon['wall_seconds'] / 60:.1f} minutes on 4 cores ({core / 60:.0f} core-minutes).
- **Peak memory of all processes:** at most {mon['peak_memory_all_processes_mb'] / 1024:.1f} GB.
- **Full experiment:** the artificial-data pilot took 9.7 minutes, so real data ran in {100 * mon['wall_seconds'] / 580:.0f}% of that time. Scaling the earlier 3.5 to 4 hours gives **roughly 2.5 hours**. This is an estimate, since 14 of the 20 models have not been timed on real data.

## 6. Evidence that outer-test results were not accessed

| Evidence | Finding |
|---|---|
| The selection function is given outer-training rows only | by design, and confirmed by the observer in all 12 repeats |
| Outer-test patients transformed, fitted or scored | {sum(x['outer_test_patients_used'] for x in runs)} |
| Files a test evaluation would create (test predictions, checkpoints, run records, frozen selections) | none among the {len(files)} pilot files |
| Calls to the test-scoring code | none in the 12 observed repeats, which would have stopped; the pilot itself exits before that code |
| Starting the final stage without a frozen protocol | refused with an error, before the data were loaded |
| Protocol lock file | does not exist |

**What this cannot exclude:** the full data file is loaded in order to make the splits, so test patients are in the computer's memory. The evidence shows that they were not used in their own fold.

## 7. Reproducibility

Each of the 12 selections was repeated in a separate process. Chosen settings, candidate scores, calibration, thresholds and prediction files were **identical**. This was on the same machine and package versions. Other hardware may give small differences.

## 8. Statistical rules

No interval, p-value or model comparison was calculated. The Gate 2 rules remain in force:

- Single-model intervals describe only the models fitted in this cohort.
- Coverage was simulated for logistic regression and boosting, not for graph networks. No validated 95% coverage is claimed for graph networks.

## 9. For review: proposals, none applied

| # | Proposal | Type | Why |
|---|---|---|---|
| 1 | Fix exact package versions (listed in `reproducibility_manifest.json`) before freezing | engineering | `requirements.txt` allows newer versions, which could change results or stop working |
| 2 | Resolve data licence and suitability for publication | **authors' decision** | `data_integrity_report.md`, section 1 |
| 3 | Mention the link between missing BMI and CHD as a limitation | reporting | no change to the method |

**No methodological change is needed for the pipeline to run.** Stopped here for review.
""")

manifest = {
    "purpose": "Gate 3 validation-only pilot; not a final result", "verified_commit": VERIFIED, "branch": "gate3/framingham-real-data-pilot",
    "code_sha256": r["code_sha256"], "config_sha256": r["config_sha256"], "data_sha256": d["sha256"],
    "tests_on_verified_commit": {"passed": len(tests), "failed": 0},
    "seeds": {"outer": 101, "outer_folds": [0, 1], "inner_split": "outer seed x 100 + outer fold", "model": "inner split seed x 10 + inner fold"},
    "run": mon, "hardware": {"cpu": next((ln.split(":")[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines() if ln.startswith("model name")), None), "cores": 4,
                             "memory_gb": round(int(Path("/proc/meminfo").read_text().split()[1]) / 2**20, 1), "gpu": None},
    "python": platform.python_version(), "platform": platform.platform(),
    "packages": {p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "torch", "joblib", "matplotlib", "pyyaml", "statsmodels", "pytest", "pytest-xdist")},
    "outer_test": {"patients_used": 0, "forbidden_files_found": 0, "protocol_lock_exists": False},
    "repeat": {"selections_repeated": 12, "byte_identical_prediction_files": 12},
    "private_pilot_files_sha256": files,
    "note": "Private files hold patient-level predictions or inner scores and are not in this repository."}
(OUT / "reproducibility_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
print(core, sorted(p.name for p in OUT.iterdir()))

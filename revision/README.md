# Reproducing the revised results

```bash
pip install -r ../requirements.txt
```

## Data
* **Framingham:** `framingham.csv` from Kaggle (`aasheesh200/framingham-heart-study-dataset`), 4,240 rows, 16 columns.
* **PTB-XL 1.0.3:** the 100 Hz records plus `ptbxl_database.csv` and `scp_statements.csv` from PhysioNet.

Raw data and credentials are not part of this repository.

## Framingham (stratified 5-fold cross-validation)
```bash
python run_framingham.py framingham.csv runs/fram 4      # nested grid, all variants and baselines
python analyse_framingham.py runs/fram ../manuscript/results/framingham.json
```

## PTB-XL (official folds 1-8 / 9 / 10)
```bash
python prepare_ptbxl.py PTBXL_DIR ptbxl100.npz           # filter, official superclass map
python pilot_ptbxl.py ptbxl100.npz runs/pilot 4 30          # learning rate and pooling, fold 9 only
python run_ptbxl.py ptbxl100.npz runs/ptb proposed:42,proposed:123,fixed_scalars:42 4
python baseline_ptbxl.py ptbxl100.npz runs/ptb
python analyse_ptbxl.py runs/ptb ../manuscript/results/ptbxl.json
python explain_ptbxl.py ptbxl100.npz runs/ptb runs/explain.npz 42,123,2025
```

## Figures, tables, manuscript
```bash
python figure1.py ../manuscript/figures
python figures.py framingham.csv runs/fram ptbxl100.npz runs/ptb runs/explain.npz ../manuscript/figures
python make_tables.py                                    # results/*.json -> tables/*.tex and numbers.tex
cd ../manuscript && python refs.py sections/{abstract,intro_related,method,results,discussion,backmatter}.tex && pdflatex main && pdflatex main && pdflatex main
```

Finished training jobs are cached as `.npz`, so interrupted runs can be restarted with the same command.

## Rules the code enforces
* Imputer, scaler, SMOTE, graph kernel and ECG statistics are fitted on training data only.
* Validation and test patients receive graph edges from training patients but never send any.
* Hyperparameters, stopping epoch and thresholds come from validation data only.
* All PTB-XL metrics are per recording (mean of nine window probabilities).
* `smote_before_split`, `rf_leaky` and `lr_leaky` break the first rule **on purpose**, to measure how much this inflates the results. They are never reported as performance.

# Software environment report

**Result:** the environment is pinned and can be rebuilt from the lockfile. A clean installation passes all 119 tests on the verified commit and reproduces earlier artificial-data results exactly.

## 1. Files

| File | Content |
|---|---|
| `environment/requirements.in` | 13 direct dependencies, exact versions |
| `environment/requirements.lock` | all 61 packages including transitive ones, exact versions with SHA-256 hashes |

```bash
python3.13 -m venv .venv
```
```bash
.venv/bin/pip install --require-hashes -r environment/requirements.lock
```

The lockfile is for **Python 3.13 on 64-bit Linux (x86)**. Google Colab may use another Python version, in which case the final experiment should not be run there without a new lockfile and new checks.

## 2. Main versions

| Component | Version |
|---|---|
| Python | 3.13.18 |
| NumPy / pandas / SciPy | 2.5.5 / 3.1.2 / 1.18.1 |
| scikit-learn / imbalanced-learn | 1.10.0 / 0.14.2 |
| PyTorch | 2.16.0 (build for CUDA 13.2) |
| **PyTorch Geometric** | **not used.** The graph attention layer is the project's own PyTorch code, so there is no version to pin |
| statsmodels / matplotlib | 0.15.0 / 3.11.2 |

## 3. Hardware and system

| Item | Value |
|---|---|
| System | Ubuntu 24.04.5, Linux 6.18.44 |
| Processor | Intel Xeon 2.10 GHz, 4 cores |
| Memory | 15 GB |
| GPU | **none.** The CUDA libraries are installed as part of PyTorch but are not used; all work runs on the processor |

## 4. Clean-install checks

| Check | Result |
|---|---|
| Installation into an empty environment, hashes enforced | 61 packages installed, all compatible |
| Tests on commit `2beffbf` | 119 of 119 passed |
| Planted bugs | 10 of 10 detected |
| Full pipeline on artificial data, compared with the Gate 2 environment | 679 of 679 result files byte-identical (the timing table is excluded) |
| Real cohort | not used |

**One difference from the Gate 3 environment:** `wrapt` was a development release (2.6.0.dev1). The lockfile uses the stable 2.5.2. It does no numerical work, and the results above are identical.

**Limit:** identical files are shown for this type of machine only. Another processor may give small numerical differences.

The deprecation warning seen at Gate 3 has no effect while scikit-learn stays at 1.10.0.

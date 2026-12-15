# Data & External Input Inventory (`origin/iter-redf-v2`)

This file records `.gitignore` rules, all datasets and external inputs referenced by `origin/iter-redf-v2` code/docs, and their current presence in the local repository.

> **Important:** Missing professor/supervisor-provided files are **not** assumed permanently unavailable. No synthetic replacements were created, and `.gitignore` was **not** modified.

---

## 1. `.gitignore` Rules Comparison

### `origin/iter-redf-v2:.gitignore`
```gitignore
papers
venv/
.venv/
project_state/
my_code/
data/*
!data/raw/
!data/processed/
__pycache__/
*.pyc
.ipynb_checkpoints/
results/
notes/
# generated ITER ML datasets (regenerate with scripts/iter_make_dataset.py)
data/processed/iter_ml/
```

### `master:.gitignore` (currently checked out)
```gitignore
papers
```

**Observation:** `data/*` (except `data/raw/` and `data/processed/`), `data/processed/iter_ml/`, `results/`, and `notes/` are all ignored on `origin/iter-redf-v2`.

---

## 2. Tracked Datasets Present Locally

The following 9 files are tracked in Git on both `master` and `origin/iter-redf-v2` (and exist locally):

| Path | Format | Role (per docs — not inferred from filename alone) | Origin / Provenance Status |
|---|---|---|---|
| `data/raw/graph_a(3MeV).csv` | CSV | Reference-paper digitized curve (`docs/repo_map.md`) | Tracked; not used by `iter_hxr.py` |
| `data/raw/graph_a(6MeV).csv` | CSV | Reference-paper digitized curve (`docs/repo_map.md`) | Tracked; not used by `iter_hxr.py` |
| `data/raw/graph_a(8MeV).csv` | CSV | Reference-paper digitized curve (`docs/repo_map.md`) | Tracked; not used by `iter_hxr.py` |
| `data/raw/graph_b(reconstructed_spectrum_line).csv` | CSV | Reference-paper digitized curve (`docs/repo_map.md`) | Tracked; not used by `iter_hxr.py` |
| `data/raw/graph_b(test_spectrum_points).csv` | CSV | Reference-paper digitized curve (`docs/repo_map.md`) | Tracked; not used by `iter_hxr.py` |
| `data/raw/graph_c(reconstructed_spectrum_solid_line).csv` | CSV | Reference-paper digitized curve (`docs/repo_map.md`) | Tracked; not used by `iter_hxr.py` |
| `data/raw/graph_c(test_spectrum_dashed_line).csv` | CSV | Reference-paper digitized curve (`docs/repo_map.md`) | Tracked; not used by `iter_hxr.py` |
| `data/processed/degas_ml_training_data.npz` | NPZ | Legacy `100×100` DeGaSum training dataset (per `README.md` / `master`) | Tracked; exists locally (9.0 MB) |
| `data/processed/detector_response_matrix.npy` | NPY | Legacy `100×100` detector response matrix | Tracked; exists locally (80 KB) |

---

## 3. Referenced External / Git-Ignored Inputs (Currently Missing Locally)

| Expected Path | Git Status | Referenced By (file:line) | Local Status | Description (from docs/code) |
|---|---|---|---|---|
| `data/iter_hxr/detector_response.csv` | Ignored (`data/*`) | `src/iter_hxr.py:31,68`, `tests/test_iter_hxr.py:100` | **MISSING** | ITER `D_det` (256×256, 0.5–30 MeV). Supervisor-provided (2026-11-29). |
| `data/iter_hxr/{bump,Mono,Gauss,ava}/hxr_forward_REDF.csv` | Ignored (`data/*`) | `src/iter_hxr.py:43-48,77` | **MISSING** | 4 test REDFs (paper fig. 16 cases A–D). Supervisor-provided. |
| `data/iter_hxr/{bump,Mono,Gauss,ava}/hxr_forward_REDF_2D.npz` | Ignored (`data/*`) | `src/iter_hxr.py:80` | **MISSING** | 2D `(energy, pitch)` RE density arrays + `n_RE`, `theta`. Supervisor-provided. |
| `data/iter_hxr/{bump,Mono,Gauss,ava}/hxr_forward_thin_target_spectrum.csv` | Ignored (`data/*`) | `src/iter_hxr.py:78` | **MISSING** | Thin-target photon spectrum entering detector at 90°. Supervisor-provided. |
| `data/iter_hxr/{bump,Mono,Gauss,ava}/hxr_forward_measured_spectrum.csv` | Ignored (`data/*`) | `src/iter_hxr.py:79` | **MISSING** | Noise-free measured spectrum (`thin_target × D_det`). Supervisor-provided. |
| `../testcases/` (`RE_energy.txt`, `NO_RE.txt`, `RE_Zeff*_ne*_te*_GmaC*.txt`) | Outside repo | `scripts/iter_testcases.py:3,52,59,75` | **MISSING** | Default input folder for professor's 10 RE test cases (received 2026-12-08). |
| `data/processed/iter_ml/{train,val,test}.npz` | Ignored (`data/processed/iter_ml/`) | `scripts/iter_make_dataset.py:17`, `scripts/iter_train_ml.py:39`, `scripts/iter_eval_ml.py:95`, `scripts/iter_calibrate_uncertainty.py:60` | **MISSING** | Regenerable synthetic ITER ML dataset (40k/4k/4k samples); depends on `data/iter_hxr/`. |
| `results/iter/ml/unet_seed*.pt` | Ignored (`results/`) | `scripts/iter_train_ml.py:91`, `scripts/iter_eval_ml.py:43`, `scripts/iter_calibrate_uncertainty.py:54` | **MISSING** | Trained 5-member `UNet1D` ensemble checkpoints. |
| `results/iter/*.md` / `*.png` | Ignored (`results/`) | `docs/ITER_REDF_RECONSTRUCTION.md` | **MISSING** | Validation and benchmark outputs (`rb_validation.md`, `iter_reconstruction.md`, etc.). |
| `data/response_matrix.csv` | Ignored (`data/*`) | `src/response_matrix.py:194`, `scripts/validate_stage2_real_response.py:30`, `scripts/check_alignment.py:7`, `scripts/phase0`–`phase2b` | **MISSING** | ADITYA-U `6100×599` real response matrix. (Note: `AGENTS.md` cites `data/raw/response_matrix.csv`, which also does not exist.) |
| `data/drf_corner.csv` | Ignored (`data/*`) | `README.md`, `docs/repo_map.md` | **MISSING** | Debug/sample cutout of ADITYA-U response matrix (not canonical). |
| `data/LaBr3 spectrum 1kb/LaBr3_*.txt` | Ignored (`data/*`) | `scripts/check_alignment.py:4`, `scripts/check_all_sources.py:8`, `scripts/check_eu152_background.py:4`, `scripts/eu152_mlem_*.py`, `scripts/peek_raw.py:1` | **MISSING** | ADITYA-U LaBr3 calibration spectra (`Eu152`, `Ba133`, etc.). |
| `data/processed/detector_response_matrix_narrow.npy` | Not ignored (`!data/processed/`), absent from Git | `src/response_matrix.py:137`, `scripts/phase2b_*.py`, `scripts/phase2c_*.py` | **MISSING** | Referenced as validated replacement matrix in `phase2b`/`phase2c` scripts. |
| `data/processed/emeas_grid_keV.npy`, `etrue_grid_keV.npy` | Not ignored (`!data/processed/`), absent from Git | `src/response_matrix.py:141-142`, `scripts/phase2b_*.py` | **MISSING** | Energy grid arrays paired with `detector_response_matrix_narrow.npy`. |
| `notes/papers/Patel_2023_Phys_Scr_98_085604.pdf` | Ignored (`notes/`) | `docs/ITER_REDF_RECONSTRUCTION.md` | **MISSING** | Local copy of Patel et al. (2023) reference paper. |

---

## 4. Model Checkpoints Tracked in Git

| Path | Location | Status |
|---|---|---|
| `models/degas_cnn_weights.pth` | `master` (root) / `origin/iter-redf-v2` (`falak-reference-code/models/degas_cnn_weights.pth`) | Legacy `100×100` DeGaSum CNN weights; **not** used by `src/iter_ml_model.py`. |

---

## 5. Verification Log

Command output verifying the local `EXISTS` / `MISSING` status of each path is recorded in the Phase 1 tool output and mirrored in this table.

---

## 6. Phase 2 Local Dataset Schema Verification (`2026-12-14`)

Verified on `iter-redf-v2` (`af6da60`) and logged in [`audit/logs/phase2_local_datasets.txt`](../logs/phase2_local_datasets.txt):

- `data/processed/detector_response_matrix.npy`: shape `(100, 100)`, `float64`, range `[0.0, 1.0]`, column sums `1.0000` (legacy `100×100` DeGaSum lineage).
- `data/processed/degas_ml_training_data.npz`: keys `inputs` `(10000, 100) int64 [0, 958]` and `targets` `(10000, 100) float64 [4.777, 1.911e4]` (legacy `100×100` DeGaSum lineage).
- `data/raw/graph_*.csv`: 7 headerless 2-column CSVs (`231`–`5175` lines) representing digitized reference-paper curves.
- `scripts/iter_testcases.py` (`L59, L76–79`) expects `../testcases/` files with `RE_energy.txt` in `eV` and `NO_RE.txt` / `RE_Zeff*_ne*_te*_GmaC*.txt` in `cm^-3 eV^-1` (converted via `1e12` to `m^-3 MeV^-1`), and `ne` in `cm^-3` in filenames.

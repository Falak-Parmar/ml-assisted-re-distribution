# File Inventory (`origin/iter-redf-v2`, commit `1939334`)

Complete list of tracked files in `origin/iter-redf-v2` (110 files total), grouped by role and status. Sizes and blob hashes are preserved in [`audit/logs/iter_redf_v2_ls_tree.txt`](../logs/iter_redf_v2_ls_tree.txt).

> **Note:** Local working tree is on `master` (`a335d14`, 54 tracked files). Status below reflects each file's role in `origin/iter-redf-v2`.

## Root Configuration & Docs (6 files)

| Path | Purpose | Status |
|---|---|---|
| `.gitattributes` | Declares `nbstripout` filter for notebooks | Active config |
| `.gitignore` | Ignores `data/*` (except `raw/`, `processed/`), `data/processed/iter_ml/`, `results/`, `notes/`, `papers`, venvs | Active config |
| `requirements.txt` | Lists 6 Python deps: `numpy`, `scipy`, `pandas`, `torch`, `matplotlib`, `scikit-learn` | Active config |
| `README.md` | Project overview & setup (describes `aditya` branch; claims no `docs/` dir) | Stale relative to `iter-redf-v2` |
| `PROJECT_CONTEXT.md` | ADITYA-U `6100×599` DeGaSum technical context | Stale relative to ITER pipeline |
| `AGENTS.md` | Agent instructions (cites `data/raw/response_matrix.csv` path) | Partially stale / path mismatch |

## `src/` — Reusable Python Modules (9 files)

| Path | Purpose | Lineage / Status |
|---|---|---|
| `src/__init__.py` | Package marker | Active |
| `src/iter_hxr.py` | ITER HXR forward model (`R_B = C·β·3BN(a)·boosted_dipole`, `D_det`), Poisson simulation, ML-EM REDF reconstruction | **Active (experimental ITER)** |
| `src/iter_ml_data.py` | Synthetic ITER REDF generator (bump, Gaussian, eq. 11 avalanche) | **Active (API-ported to new `R_B`)** |
| `src/iter_ml_model.py` | 1D U-Net + scalar log-yield correction head, loss, checkpointing | **Active (experimental ITER)** |
| `src/iter_ml_uncertainty.py` | Predictive resampling (ensemble × Poisson) + Mondrian split-conformal calibration | **Active (experimental ITER)** |
| `src/response_matrix.py` | ADITYA-U `6100×599` CSV & narrow `.npy` response-matrix loaders and validators | Active (ADITYA-U lineage) |
| `src/mlem.py` | Classical ML-EM solver, smoothing, reduced chi² / Poisson deviance | Active (ADITYA-U lineage) |
| `src/degasum.py` | DeGaSum config, grid refinement, alignment, reconstruction, MC uncertainty | Active (ADITYA-U lineage) |
| `src/synthetic.py` | Synthetic ADITYA-U spectra and Poisson count simulator | Active (ADITYA-U lineage) |

## `scripts/` — CLI Entry Points & Diagnostics (30 files)

### ITER REDF Pipeline (7 files — Active Experimental)

| Path | Purpose | Status |
|---|---|---|
| `scripts/iter_validate_rb.py` | Validates rebuilt `R_B` against 4 supervisor cases → `results/iter/` | Active (updated to new `R_B`) |
| `scripts/iter_reconstruct.py` | ML-EM reconstruction benchmark on 4 supervisor cases → `results/iter/` | Active (updated in `1939334`) |
| `scripts/iter_testcases.py` | Forward spectra + ML-EM on professor's external RE testcases folder (`../testcases/`) | Active (updated in `1939334`) |
| `scripts/iter_make_dataset.py` | Generates `data/processed/iter_ml/{train,val,test}.npz` (40k/4k/4k) | Active (API-ported in `1b4ca8b`) |
| `scripts/iter_train_ml.py` | Trains 5-member `UNet1D` ensemble → `results/iter/ml/unet_seed*.pt` | Active (API-ported; needs retrain) |
| `scripts/iter_eval_ml.py` | Benchmarks ML ensemble vs ML-EM on test set and supervisor cases | Active (references old `R_B` metrics) |
| `scripts/iter_calibrate_uncertainty.py` | Fits split-conformal multipliers and evaluates coverage | Active (references old `R_B` models) |

### ADITYA-U Validation, Fig. 2 & Phase Audit Scripts (23 files)

| Group | Files | Status |
|---|---|---|
| Real-response validation | `scripts/validate_stage2_real_response.py`, `scripts/degasum_benchmark.py` | ADITYA-U lineage |
| Fig. 2 / calibration | `scripts/recreate_fig2_eu152.py`, `scripts/recreate_other_elements.py`, `scripts/eu152_mlem_first_pass.py`, `scripts/eu152_mlem_smoothed.py`, `scripts/eu152_mlem_compare_plot.py` | ADITYA-U / Fig. 2 lineage |
| Phase 0–5 investigation | `scripts/phase0_baseline_audit.py`, `scripts/phase1_peak_detection_fix.py`, `scripts/phase2_forward_model_validation.py`, `scripts/phase2b_validate_narrow_matrix.py`, `scripts/phase2b_mlem_baseline_comparison.py`, `scripts/phase2c_production_baseline.py`, `scripts/phase3_interpolation.py`, `scripts/phase3_report.py`, `scripts/phase4_periodic_smoothing.py`, `scripts/phase5_final_smoothing.py` | Historical investigation scripts |
| Diagnostics & quick checks | `scripts/diagnose_response_matrix.py`, `scripts/diagnose_first_bin_artifact.py`, `scripts/check_alignment.py`, `scripts/check_all_sources.py`, `scripts/check_eu152_background.py`, `scripts/peek_raw.py` | Diagnostic / ad-hoc utilities |

## `tests/` — Unit Tests (4 files)

| Path | Purpose | Status |
|---|---|---|
| `tests/test_iter_hxr.py` | Tests ITER forward model, `R_B`, Poisson noise, ML-EM (skips supervisor tests if `data/iter_hxr/` missing) | Active (updated in `1939334`) |
| `tests/test_iter_ml.py` | Tests `iter_ml_data` / `iter_ml_model` shapes and loss | Active |
| `tests/test_iter_ml_uncertainty.py` | Tests conformal calibration helpers | Active |
| `tests/test_core_math.py` | Tests ADITYA-U `response_matrix` / `mlem` core math | Active (ADITYA-U lineage) |

## `docs/` — Documentation (8 files)

| Path | Purpose | Status |
|---|---|---|
| `docs/ITER_REDF_RECONSTRUCTION.md` | Main ITER REDF design & results doc (partially stale for new `R_B`) | Active (needs update) |
| `docs/FIG2_RECONSTRUCTION_AUDIT.md` | Fig. 2 Eu-152 reconstruction audit report | Historical / ADITYA-U |
| `docs/data_setup.md` | Setup guide for `data/response_matrix.csv` only | Incomplete (no ITER data docs) |
| `docs/repo_map.md` | Repo map dated 2026-08-28 | Stale |
| `docs/open_physics_questions.md` | Open physics questions on `data/response_matrix.csv` | Open (ADITYA-U) |
| `docs/assumptions_log.md` | Provisional assumptions log (contains Eu-152 background note) | Sparse |
| `docs/considerations.md` | Paper physics checklist | Reference |
| `docs/additional considerations.md` | Additional physics considerations | Reference |

## `results/` — Tracked Output Artifacts (6 files)

- `results/degasum_benchmark.md`
- `results/fig2_chi2_convergence.png`
- `results/fig2_eu152_numerical_summary.txt`
- `results/fig2_eu152_peak_table.txt`
- `results/fig2_eu152_reconstruction.png`
- `results/response_matrix_diagnostics/first_bin_artifact_audit.txt`

(Note: `results/` is listed in `.gitignore`, so these 6 ADITYA-U/Fig. 2 files remain tracked while `results/iter/` is ignored and absent locally.)

## `data/` — Tracked Data Files (9 files)

- `data/raw/graph_a(3MeV).csv`, `graph_a(6MeV).csv`, `graph_a(8MeV).csv`
- `data/raw/graph_b(reconstructed_spectrum_line).csv`, `graph_b(test_spectrum_points).csv`
- `data/raw/graph_c(reconstructed_spectrum_solid_line).csv`, `graph_c(test_spectrum_dashed_line).csv`
- `data/processed/degas_ml_training_data.npz`
- `data/processed/detector_response_matrix.npy`

(See [`audit/evidence/data_inventory.md`](data_inventory.md) for ignored/missing datasets.)

## Notebooks & Legacy Code (38 files)

- `v2_real_H_benchmark/` (4 notebooks): `Stage2_Eu152_Fig2_Benchmark.ipynb`, `Stage2_LaBr3_Benchmark_EDA.ipynb`, `Stage2_LaBr3_Benchmark_v2.ipynb`, `Stage2_RealDRF_MLEM.ipynb` — ADITYA-U lineage.
- `v3_ml/` (2 notebooks): `MLP_baseline.ipynb`, `PINN_Transformer_scaffold.ipynb` — exploratory ADITYA-U ML.
- `archive/` (10 files): `archive/README.md`, `Stage1_RealData_H_and_validation - Copy.ipynb`, `v1_gaussian_placeholder/*` (4 files), `v2_exploratory_plots/*` (4 PNGs) — superseded/archived.
- `falak-reference-code/` (22 files): `main.py`, `src/*.py` (7), `models/degas_cnn_weights.pth`, `notes/*.md` (2), `outputs/diagnostics/*.png` (8), `outputs/figures/*.png` (3) — legacy `100×100` external reference.

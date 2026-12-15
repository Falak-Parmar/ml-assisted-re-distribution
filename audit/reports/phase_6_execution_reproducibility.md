# Phase 6: Execution and Reproducibility Audit

**Audit date:** 2026-12-14  
**Repository:** `D:\projects\DAU_projects\sem3\ml-assisted-re-distribution(Falak)\`  
**Branch / Commit:** `iter-redf-v2` at `af6da60b33e7ed816ab6e64938726a93875deff9` (`af6da60`)  
**Mode:** Read-only execution and reproducibility assessment (no code/config edits, no package installs, no training, no dataset generation)

---

## 1. Executive Summary

- **Classification:** **Not currently reproducible** (specifically: **environment operational**, **unit tests pass on synthetic/internal logic**, **all 7 ITER pipeline scripts are blocked from end-to-end execution by missing external/git-ignored inputs**).
- **Direct execution observations:**
  - All 15 ITER source, script, and test files compile (`py_compile` exit `0`) and import cleanly (`import src.iter_hxr, src.iter_ml_data, src.iter_ml_model, src.iter_ml_uncertainty, src.mlem` exit `0`).
  - `python -m unittest -v tests.test_iter_hxr tests.test_iter_ml tests.test_iter_ml_uncertainty` ran **27 tests in 0.970s: 25 passed, 2 skipped** (`SupervisorDataTests` skipped with `'supervisor ITER data not present'`).
  - Every `scripts/iter_*.py` entry point is **blocked by missing input**: `data/iter_hxr/` (`detector_response.csv` + 4 case folders) and `../testcases/` are absent locally, and consequently `data/processed/iter_ml/*.npz` and `results/iter/ml/unet_seed*.pt` cannot be generated or evaluated.

---

## 2. Environment and Git Baseline

Logged in [`audit/logs/phase6_env_and_git.txt`](../logs/phase6_env_and_git.txt):

- **OS:** `Microsoft Windows NT 10.0.26300.0`
- **Git branch / SHA:** `iter-redf-v2` at `af6da60b33e7ed816ab6e64938726a93875deff9` (matches expected baseline).
- **Git status:** `M .gitignore` (user-added `paper/` rule), `?? audit.zip`, `?? audit/`. Zero tracked source files modified.
- **Python executable:** `D:\projects\DAU_projects\ml-assisted-re-distribution\.venv\Scripts\python.exe` (`Python 3.13.6`) — located in a parent/sibling `.venv`, not inside the repo root.

---

## 3. Dependency Availability and Compatibility

| Package | In `requirements.txt`? | Pinned? | Installed Version | Status |
|---|---|---|---|---|
| `numpy` | Yes | No | `2.5.1` | Available |
| `scipy` | Yes | No | `1.18.0` | Available (`iter_calibrate_uncertainty.py:119` lazy import) |
| `pandas` | Yes | No | `3.0.5` | Available (unused by ITER scripts; used by ADITYA-U) |
| `matplotlib` | Yes | No | `3.11.1` | Available |
| `torch` | Yes | No | `2.13.0+cpu` | Available (**CPU-only**; `cuda: False`, `mps: False`) |
| `scikit-learn` (`sklearn`) | Yes | No | `1.9.0` | Available (unused by ITER scripts) |
| `pytest` | No | — | **Not installed** | `ModuleNotFoundError` (ITER tests use stdlib `unittest`) |
| `nbstripout` | No (in `README.md`) | No | Installed (no `__version__`) | Available |

**Compatibility & hardware notes:**
- `requirements.txt` contains **zero version pins**, making exact binary reproduction across machines unguaranteed.
- `torch 2.13.0+cpu` has no GPU acceleration; additionally, `scripts/iter_train_ml.py:102` checks only `mps` else `cpu`, ignoring CUDA even on CUDA-equipped hosts.

---

## 4. Pipeline Entry-Point Execution Matrix

All 7 ITER scripts prepend `REPO` to `sys.path` via `Path(__file__).resolve().parents[1]` and resolve paths relative to `REPO`, so they are **independent of working directory**.

| Script | Deps available? | Inputs available? | Import / Syntax check | Execution check | Blockers |
|---|---|---|---|---|---|
| `scripts/iter_validate_rb.py` | Yes | **No** | `py_compile` exit `0` | **Blocked by missing input** | Missing `data/iter_hxr/` (`detector_response.csv` + 4 `CASES`) |
| `scripts/iter_reconstruct.py` | Yes | **No** | `py_compile` exit `0`; `--help` exit `0` | **Blocked by missing input** | Missing `data/iter_hxr/` |
| `scripts/iter_testcases.py` | Yes | **No** | `py_compile` exit `0`; `--help` exit `0` | **Blocked by missing input** | Missing `data/iter_hxr/` and `../testcases/` |
| `scripts/iter_make_dataset.py` | Yes | **No** | `py_compile` exit `0` | **Blocked by missing input** | Missing `data/iter_hxr/` (needed by `ForwardModel()`); also expensive (`48k` samples) |
| `scripts/iter_train_ml.py` | Yes (CPU) | **No** | `py_compile` exit `0`; `--help` exit `0` | **Blocked by missing input** | Missing `data/processed/iter_ml/{train,val}.npz` and `data/iter_hxr/`; also expensive (`5 × 25` epochs on CPU) |
| `scripts/iter_eval_ml.py` | Yes | **No** | `py_compile` exit `0` | **Blocked by missing input** | Missing `results/iter/ml/unet_seed*.pt`, `data/processed/iter_ml/test.npz`, `data/iter_hxr/` |
| `scripts/iter_calibrate_uncertainty.py` | Yes | **No** | `py_compile` exit `0` | **Blocked by missing input** | Missing `results/iter/ml/unet_seed*.pt`, `data/processed/iter_ml/{val,test}.npz`, `data/iter_hxr/` |

*(Note: `iter_eval_ml.py:44` and `iter_calibrate_uncertainty.py:33` do not call `OUT.mkdir(...)`, assuming `results/iter/` already exists from prior scripts.)*

---

## 5. Input Availability Matrix

| Input | Expected Location | Present? | Required By | Provenance Known? | Notes |
|---|---|---|---|---|---|
| `detector_response.csv` | `data/iter_hxr/` | **No** | All 7 ITER scripts, `SupervisorDataTests` | Yes (professor `2026-11-29`) | Git-ignored (`data/*`) |
| 4 `CASES` (`bump`, `Mono`, `Gauss`, `ava`) | `data/iter_hxr/<case>/` | **No** | All 7 ITER scripts, `SupervisorDataTests` | Yes (professor `2026-11-29`, Patel et al. Fig. 16) | Git-ignored (`data/*`) |
| 9+1 RE test cases | `../testcases/` | **No** | `scripts/iter_testcases.py` | **Partial** (professor `2026-12-08`; code/units/`GmaC` unknown) | Outside repo |
| `{train,val,test}.npz` | `data/processed/iter_ml/` | **No** | `iter_train_ml.py`, `iter_eval_ml.py`, `iter_calibrate_uncertainty.py` | Yes (regenerable via `iter_make_dataset.py` once `data/iter_hxr/` exists) | Git-ignored |
| `unet_seed*.pt`, `uncertainty_calibration.json` | `results/iter/ml/` | **No** | `iter_eval_ml.py`, `iter_calibrate_uncertainty.py` | Yes (regenerable via `iter_train_ml.py` / `iter_calibrate_uncertainty.py`; prior remote artifacts stale) | Git-ignored |
| `graph_*.csv` (7 files) | `data/raw/` | **Yes** | Legacy / paper ref | Yes (digitized paper curves) | Unused by ITER |
| `detector_response_matrix.npy`, `degas_ml_training_data.npz` | `data/processed/` | **Yes** | Legacy `100×100` | Yes (legacy DeGaSum) | Unused by ITER |
| `response_matrix.csv`, `LaBr3 spectrum 1kb/`, `*_narrow.npy` | `data/`, `data/processed/` | **No** | ADITYA-U scripts (`validate_stage2_real_response.py`, etc.) | Partial | Separate ADITYA-U lineage |

---

## 6. Execution Instructions Review (`README.md`, `ITER_UPDATE.md`, `docs/ITER_REDF_RECONSTRUCTION.md`)

- **Confirmed documentation discrepancies:**
  1. `README.md:30, 83–97` directs new users to `aditya` / `Stage2_LaBr3_Benchmark_EDA.ipynb` and `validate_stage2_real_response.py`, while `ITER_UPDATE.md:74–95` holds the actual ITER commands.
  2. `ITER_UPDATE.md:77–95` uses `python3`, which is not standard on Windows (`python` is used in `.venv`).
  3. `docs/ITER_REDF_RECONSTRUCTION.md` still contains stale `2BN + η(E″)` / `l=20` numbers in its body (though flagged by its top callout).
  4. `README.md:68–70` expects `.venv` inside the repo root, whereas the active `.venv` here is in the parent folder.

---

## 7. Tests & Lightweight Checks Performed + 8. Exact Commands & Results

Full outputs are archived in [`audit/logs/phase6_env_and_git.txt`](../logs/phase6_env_and_git.txt) and [`audit/logs/phase6_execution_checks.txt`](../logs/phase6_execution_checks.txt).

| Check | Command (cwd = repo root) | Exit | Result & Interpretation |
|---|---|---|---|
| **Syntax compile** | `python -m py_compile src/iter_hxr.py ... tests/test_iter_ml_uncertainty.py` (15 files) | `0` | All 15 ITER files syntactically valid |
| **Module imports** | `python -c "import src.iter_hxr, src.iter_ml_data, src.iter_ml_model, src.iter_ml_uncertainty, src.mlem; print('ALL_ITER_MODULES_IMPORTED_OK')"` | `0` | All active ITER modules import cleanly |
| **`pytest` check** | `python -c "import pytest; print(pytest.__version__)"` | `1` | `ModuleNotFoundError: No module named 'pytest'` (not needed for `unittest`) |
| **ITER unit tests** | `python -m unittest -v tests.test_iter_hxr tests.test_iter_ml tests.test_iter_ml_uncertainty` | `0` | **27 tests in 0.970s: 25 `ok`, 2 `skipped`** (`SupervisorDataTests` skipped due to missing `data/iter_hxr/`) |
| **CLI `--help`** | `python scripts/iter_reconstruct.py --help`; `iter_testcases.py --help`; `iter_train_ml.py --help` | `0` | All 3 `argparse` CLIs parse and print help cleanly |

---

## 9. Stage-Wise Reproducibility Assessment

| Stage | Script(s) | Currently Reproducible? | Assessment |
|---|---|---|---|
| **1. Forward-model validation** | `iter_validate_rb.py` | **No** | Blocked by missing `data/iter_hxr/`. Even with data, Phase 5 established this is calibration-fit checking, not independent validation. |
| **2. Classical ML-EM** | `iter_reconstruct.py`, `iter_testcases.py` | **No** | Blocked by missing `data/iter_hxr/` and `../testcases/`. |
| **3. Synthetic dataset generation** | `iter_make_dataset.py`, `src/iter_ml_data.py` | **No** | Seeds (`1, 2, 3`) and `GeneratorConfig` are fully specified, but `ForwardModel()` requires missing `data/iter_hxr/`. |
| **4. ML training** | `iter_train_ml.py`, `src/iter_ml_model.py` | **No** | Blocked by missing `iter_ml/{train,val}.npz` and `data/iter_hxr/`; CPU-only `torch` + non-deterministic ops prevent exact bitwise reproduction across hardware. |
| **5. ML evaluation** | `iter_eval_ml.py` | **No** | Blocked by missing checkpoints, `test.npz`, and `data/iter_hxr/`; also affected by Phase 3/4 truth-definition & all-4-case `C` leakage issues. |
| **6. Uncertainty calibration** | `iter_calibrate_uncertainty.py` | **No** | Blocked by missing checkpoints, `{val,test}.npz`, and `data/iter_hxr/`; shares `val.npz[:1500]` with checkpoint selection (Phase 4). |

---

## 10. Reproducibility Barriers (by Category)

1. **Category 1 — Missing external data:** `data/iter_hxr/` (`detector_response.csv` + 4 `CASES`) and `../testcases/` (`RE_energy.txt`, `NO_RE.txt`, `RE_Zeff*.txt`) are absent locally → blocks **all 7** ITER scripts and `2` unit tests.
2. **Category 2 — Missing generated artefacts:** `data/processed/iter_ml/{train,val,test}.npz`, `results/iter/ml/unet_seed*.pt`, and `results/iter/ml/uncertainty_calibration.json` are absent locally (and prior remote checkpoints are stale per `ITER_UPDATE.md:86`) → blocks training evaluation and uncertainty scripts.
3. **Category 3 — Environment & dependency barriers:** `requirements.txt` is unpinned; `torch` is CPU-only (`2.13.0+cpu`); `iter_train_ml.py:102` ignores CUDA; `pytest` is absent.
4. **Category 4 — Documentation barriers:** `README.md` points primarily to ADITYA-U; `ITER_UPDATE.md` uses `python3` (non-Windows); `iter_eval_ml.py` / `iter_calibrate_uncertainty.py` do not create `results/iter/` if run standalone.
5. **Category 5 — Methodological barriers:** Inconsistent truth definitions (`iter_eval_ml.py:132` vs. `iter_calibrate_uncertainty.py:152–155`), all-4-case `C` reuse in `iter_eval_ml.py:77`, shared `val` split, and unresolved `Zeff` vs. `Zeff+1` / `../testcases/` provenance.

---

## 11. Minimum Requirements for Full Reproduction

- **Already available:** Python `3.13.6` + all 6 `requirements.txt` packages; all `src/`, `scripts/`, `tests/` source files on `iter-redf-v2` (`af6da60`).
- **Missing and requires an external source:**
  1. `data/iter_hxr/detector_response.csv` and `data/iter_hxr/{bump,Mono,Gauss,ava}/hxr_forward_*` (from Falak / supervisor).
  2. `../testcases/{RE_energy.txt, NO_RE.txt, RE_Zeff*_ne*_te*_GmaC*.txt}` (from Falak / professor, if reproducing `iter_testcases.py`).
- **Missing but regenerable from documented procedures (once `data/iter_hxr/` is present):**
  1. `data/processed/iter_ml/{train,val,test}.npz` via `scripts/iter_make_dataset.py`.
  2. `results/iter/ml/unet_seed{0..4}.pt` via `scripts/iter_train_ml.py --seeds 0 1 2 3 4`.
  3. `results/iter/ml/uncertainty_calibration.json` via `scripts/iter_calibrate_uncertainty.py`.
  4. `results/iter/*.{md,png}` via `iter_validate_rb.py`, `iter_reconstruct.py`, `iter_eval_ml.py`.
- **Requires clarification from professor / data provider:** `open_questions.md` #11–14, #17–18 (e–e bremsstrahlung `Zeff+1`, pitch, flux-vs-density, `GmaC`, `RE_energy.txt` grid, independent `R_B` check).
- **Requires methodological decision:** Whether to align truth definitions across `iter_eval_ml.py` / `iter_calibrate_uncertainty.py`, hold out test cases in `iter_eval_ml.py`, and add a `2.5 MeV` cut-off family before retraining.

---

## 12. Confirmed Findings & 13. Unresolved Questions

- **Confirmed:** 25/27 unit tests pass on internal logic; 2/27 skip cleanly for missing `data/iter_hxr/`; all 7 CLI scripts are blocked by missing external/generated files; `iter_train_ml.py:102` lacks CUDA support; `requirements.txt` is unpinned.
- **Unresolved questions:** Preserved in [`audit/evidence/open_questions.md`](../evidence/open_questions.md) (#1–18).

---

## 14. Phase 6 Final Assessment

- **Overall Reproducibility State:** **Not currently reproducible** (because mandatory external inputs `data/iter_hxr/` and `../testcases/` are absent locally, blocking all 7 pipeline scripts and all generated ML/calibration stages).
- **Separate 4-part assessment:**
  1. **Is the environment operational?** **Yes** (Python `3.13.6` with all `requirements.txt` packages installed, CPU-only PyTorch).
  2. **Are individual scripts executable?** **No** — all 7 ITER scripts are **blocked by missing input** (`data/iter_hxr/` and/or `../testcases/`, `iter_ml/*.npz`, `unet_seed*.pt`), though their syntax, imports, and `--help` CLIs work.
  3. **Is the complete pipeline reproducible?** **Not currently** — requires external supervisor/professor data first, followed by dataset regeneration, 5-seed retraining, and recalibration.
  4. **Are scientific results independently validated?** **No** — per Phases 4–5, `R_B` is calibrated on the same 4 supervisor cases without an unseen external forward check, and synthetic `test.npz` uses the same rebuilt `R_B` and 3 analytical families.

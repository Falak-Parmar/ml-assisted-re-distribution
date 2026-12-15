# Phase 0 & Phase 1 Repository Audit — `iter-redf-v2`

**Audit date:** 2026-12-12  
**Repository:** `d:/projects/DAU_projects/sem3/ml-assisted-re-distribution(Falak)`  
**Target branch requested:** `iter-redf-v2`  
**Mode:** Read-only reconnaissance (no branch switches, no edits, no training, no installs)

---

## Executive Summary

- **Verified fact:** The local working tree is currently checked out on `master` at commit `a335d14378cda2c0aa5e7191bb52363f6f6d1aea` (`a335d14`), **not** `iter-redf-v2`. Per Rule 1, no branch switch was performed.
- **Verified fact:** The requested target `iter-redf-v2` exists as a remote-tracking branch `origin/iter-redf-v2` at commit `1939334302be87a308380e831695c0df84c6178d` (`1939334`, dated 2026-12-12 07:50:26 +0530).
- **Verified fact:** `origin/iter-redf-v2` contains **110 tracked files** across multiple project generations (legacy `100×100` DeGaSum reference, ADITYA-U `6100×599` real-response validation/fig2 reconstruction, and the newer **ITER HXR monitor REDF reconstruction** pipeline). By contrast, `master` contains **54 tracked files**.
- **Verified fact:** All `origin/iter-redf-v2` findings below were inspected **read-only via Git object queries** (`git ls-tree`, `git show`, `git log`) against `origin/iter-redf-v2` without checking it out.
- **Key finding (documentation drift):** `README.md`, `PROJECT_CONTEXT.md`, `AGENTS.md`, and `docs/repo_map.md` on `origin/iter-redf-v2` describe older branches (`aditya` / `master`) and contain direct contradictions with the actual `origin/iter-redf-v2` tree. Only `docs/ITER_REDF_RECONSTRUCTION.md` and the commit messages for `iter-redf` / `iter-redf-v2` describe the ITER REDF work.
- **Key finding (missing external inputs):** None of the Git-ignored supervisor-supplied datasets (`data/iter_hxr/`, `data/response_matrix.csv`, `data/LaBr3 spectrum 1kb/`, `../testcases/`) or generated outputs (`data/processed/iter_ml/`, `results/iter/`) are currently present in the local workspace.

---

## Phase 0 — Baseline Verification

Raw command outputs are archived in [`audit/logs/phase0_git_baseline.txt`](../logs/phase0_git_baseline.txt).

| Item | Value (Verified Fact) | Evidence |
|---|---|---|
| Current checked-out branch | `master` (tracks `origin/master`) | `git branch --show-current` → `master` |
| Current `HEAD` commit SHA | `a335d14378cda2c0aa5e7191bb52363f6f6d1aea` (`a335d14`) | `git rev-parse HEAD` |
| Working-tree status (pre-audit) | Clean (`nothing to commit, working tree clean`; no staged/unstaged diffs) | `git status`, `git diff`, `git diff --cached` |
| Working-tree status (with audit dir) | Untracked `audit/` directory only (`?? audit/`) | `git status --short` |
| Remote `origin` (fetch & push) | `https://github.com/Falak-Parmar/ml-assisted-re-distribution.git` (no embedded credentials) | `git remote -v` |
| Target branch present locally? | **No.** No local `refs/heads/iter-redf-v2` exists. | `git show-ref` |
| Target branch present on remote? | **Yes.** `refs/remotes/origin/iter-redf-v2` → `1939334302be87a308380e831695c0df84c6178d` | `git show-ref` |
| Matches intended `iter-redf-v2`? | **No** — working tree is on `master` (`a335d14`), not `origin/iter-redf-v2` (`1939334`). | `git branch -a -vv` |

### All Refs Observed (`git show-ref`)

- `refs/heads/master` → `a335d14378cda2c0aa5e7191bb52363f6f6d1aea`
- `refs/remotes/origin/HEAD` → `a335d14378cda2c0aa5e7191bb52363f6f6d1aea`
- `refs/remotes/origin/aditya` → `97a5e974c2b9b3a5577b2cbd19169952f4449ad2`
- `refs/remotes/origin/fig2-reconstruction` → `0d6a1502ccb226dac6eb73bcb1f54da759982d61`
- `refs/remotes/origin/iter-redf` → `61508fc671e1990ab9626a0cabbfb9735abbda13`
- `refs/remotes/origin/iter-redf-v2` → `1939334302be87a308380e831695c0df84c6178d`
- `refs/remotes/origin/master` → `a335d14378cda2c0aa5e7191bb52363f6f6d1aea`

### Recent Lineage on `origin/iter-redf-v2`

Commits on `origin/iter-redf-v2` since `origin/iter-redf` (`61508fc`):

1. `1b4ca8b` (2026-12-07) — `feat: new ITER R_B (3BN(a) x boosted dipole), fix avalanche pitch and low-energy bins`
2. `83941f3` (2026-12-08) — `feat: X-ray spectra for the new RE test cases, average R_B over RE energy bins`
3. `1939334` (2026-12-12) — `fix: E_max bias in ITER ML-EM; plain Poisson noise; professor's reference plasma`

**Unknown:** Whether the local repository was intentionally left on `master` or simply had not yet been checked out to `iter-redf-v2` before this audit started.

---

## Phase 1A — Repository Structure (`origin/iter-redf-v2`)

Full tree saved to [`audit/logs/iter_redf_v2_ls_tree.txt`](../logs/iter_redf_v2_ls_tree.txt) and [`audit/logs/phase1_tree_and_gitignore.txt`](../logs/phase1_tree_and_gitignore.txt).

| Top-level path | Tracked file count | Role |
|---|---:|---|
| `.gitattributes`, `.gitignore`, `requirements.txt` | 3 | Git filters (`nbstripout`), ignore rules, Python dependencies (`numpy`, `scipy`, `pandas`, `torch`, `matplotlib`, `scikit-learn`) |
| `README.md`, `PROJECT_CONTEXT.md`, `AGENTS.md` | 3 | Top-level documentation (partially stale relative to `iter-redf-v2`) |
| `src/` | 9 | Reusable Python modules (`degasum.py`, `iter_hxr.py`, `iter_ml_data.py`, `iter_ml_model.py`, `iter_ml_uncertainty.py`, `mlem.py`, `response_matrix.py`, `synthetic.py`, `__init__.py`) |
| `scripts/` | 30 | CLI entry points: 7 ITER REDF scripts (`iter_*.py`), 8 ADITYA-U/Fig. 2 phase scripts (`phase*.py`), 12 diagnostic/validation/Eu-152 scripts, 3 small inspection utilities |
| `tests/` | 4 | Unit tests (`test_core_math.py`, `test_iter_hxr.py`, `test_iter_ml.py`, `test_iter_ml_uncertainty.py`) |
| `docs/` | 8 | Technical notes including `ITER_REDF_RECONSTRUCTION.md`, `FIG2_RECONSTRUCTION_AUDIT.md`, `data_setup.md`, `open_physics_questions.md`, `assumptions_log.md`, `considerations.md`, `additional considerations.md`, `repo_map.md` |
| `data/` | 9 | Legacy/reference tracked files: 7 digitized paper CSVs in `data/raw/` and 2 legacy `100×100` files in `data/processed/` (`degas_ml_training_data.npz`, `detector_response_matrix.npy`) |
| `results/` | 6 | Tracked ADITYA-U/Fig. 2 summary artifacts (note: `results/` is listed in `.gitignore`, so these were likely force-added or committed prior to the ignore rule) |
| `v2_real_H_benchmark/` | 4 | ADITYA-U LaBr3 / real-response notebooks |
| `v3_ml/` | 2 | Exploratory ADITYA-U ML notebooks (`MLP_baseline.ipynb`, `PINN_Transformer_scaffold.ipynb`) |
| `archive/` | 10 | Superseded notebooks (`v1_gaussian_placeholder/`), exploratory plots, `archive/README.md` |
| `falak-reference-code/` | 22 | Preserved older `100×100` DeGaSum implementation (including `models/degas_cnn_weights.pth` and diagnostic PNGs) |

**Total tracked files:** 110 on `origin/iter-redf-v2` (vs. 54 on `master`).

---

## Phase 1B — Documentation Review & Contradictions

| Document | Stated Objective / Scope | Verified Contradictions & Staleness |
|---|---|---|
| `README.md` | ADITYA-U real detector response (`6100×599`) gamma-ray spectrum deconvolution; notebook-led workflow | **Contradicts `origin/iter-redf-v2`:** (1) States *"The actively worked branch is `aditya` (`origin/aditya`)"*. (2) States *"There is no `docs/` directory in the current worktree."* — false on `origin/iter-redf-v2`, which tracks 8 files under `docs/`. (3) Does not mention the ITER HXR monitor REDF pipeline (`src/iter_*.py`, `scripts/iter_*.py`). |
| `PROJECT_CONTEXT.md` | DeGaSum technical overview for ADITYA-U `6100×599` deconvolution and ML-EM baseline | Reflects the ADITYA-U / Fig. 2 era; does not cover the ITER `256×256` HXR monitor REDF pipeline (`iter_hxr.py`). |
| `AGENTS.md` | Operational rules for coding agents working on DeGaSum (`6100×599`, physics constraints, baseline comparisons) | **Path discrepancy:** States *"Supervisor matrix: `data/raw/response_matrix.csv` (6100×599) - VERIFIED"*, whereas `README.md`, `docs/data_setup.md`, `docs/repo_map.md`, and `src/response_matrix.py:194` expect `data/response_matrix.csv`. |
| `docs/repo_map.md` | Multi-generation repo map dated `2026-08-28` | Lists `aditya`, `master`, and `origin/trial/*` branches; does not list `fig2-reconstruction`, `iter-redf`, or `iter-redf-v2`. Still states *"No electron-to-HXR operator `H_e` yet"*, which is true for ADITYA-U but outdated with respect to the synthetic ITER `R_B` operator in `src/iter_hxr.py`. |
| `docs/ITER_REDF_RECONSTRUCTION.md` | Reproduction of Patel et al., *Phys. Scr.* 98, 085604 (2023) for ITER HXR monitor REDF reconstruction | **Partially updated:** Header callout warns that the branch is being updated on `iter-redf-v2`, and notes that the body tables (2BN + η(E″) `R_B`, smoothing every 20 iterations, ML v1/v2 and uncertainty numbers) are from the **old** `R_B` model. References `results/iter/rb_validation.md` and `results/iter/iter_reconstruction.md`, which are git-ignored and absent locally. |
| `docs/data_setup.md` | Setup instructions for `data/response_matrix.csv` (`6100×599`) | Covers only the ADITYA-U CSV; contains no setup instructions for `data/iter_hxr/`, `data/LaBr3 spectrum 1kb/`, or `../testcases/`. |
| `docs/assumptions_log.md` | Provisional decisions log | Contains an unformatted trailing entry about zero ambient/cosmic/neutron background above the highest Eu-152 line; otherwise empty. |

**Undocumented assumptions observed in code:**
- `src/iter_hxr.py:11-16` explicitly notes that `R_B = C * beta * 3BN(a) * boosted dipole` is *"an identification of their generator, not independent physics"* fitted on the four supervisor cases.
- `scripts/iter_testcases.py:6-8` documents a plasma-parameter update chain (`Zeff = 2` → `6e19` → `Zeff = 2.5, ne = 1e20 m^-3` on 2026-12-12) for the `R_B` calibration constant.

---

## Phase 1C — Computational Workflow

API and import extractions are saved in [`audit/logs/iter_redf_v2_symbols_and_imports.txt`](../logs/iter_redf_v2_symbols_and_imports.txt) and [`audit/logs/iter_redf_v2_src_api.txt`](../logs/iter_redf_v2_src_api.txt).

On `origin/iter-redf-v2`, **three distinct computational lineages** coexist:

### 1. Active Target Lineage — ITER HXR Monitor REDF (`src/iter_*.py`, `scripts/iter_*.py`, `tests/test_iter_*.py`)

**Entry points & data flow (verified via imports):**

```text
External supervisor inputs: data/iter_hxr/
  ├─ detector_response.csv (D_det, 256×256)
  └─ {bump,Mono,Gauss,ava}/hxr_forward_{REDF,thin_target_spectrum,measured_spectrum}.csv + REDF_2D.npz
         │
         ▼
src/iter_hxr.py  (forward model & classical ML-EM inversion)
  ├─ load_detector_response() / load_case()
  ├─ sigma_3bna() * boosted_dipole() → gyro_kernel() → calibrate_constant() / forward_operator()
  ├─ simulate_counts()  (plain Poisson by default; paper <1-count zeroing behind paper_recipe)
  └─ reconstruct_redf() / redf_metrics()
         │
         ├──► scripts/iter_validate_rb.py         (validates rebuilt R_B vs supervisor spectra → results/iter/)
         ├──► scripts/iter_reconstruct.py         (ML-EM benchmark on 4 supervisor cases → results/iter/)
         ├──► scripts/iter_testcases.py           (forward + ML-EM on professor's external folder ../testcases/)
         │
         ▼
src/iter_ml_data.py  ──► scripts/iter_make_dataset.py
  └─ writes git-ignored data/processed/iter_ml/{train,val,test}.npz (40k / 4k / 4k samples)
         │
         ▼
src/iter_ml_model.py (UNet1D + scalar log-yield head) ──► scripts/iter_train_ml.py
  └─ writes git-ignored results/iter/ml/unet_seed{N}.pt
         │
         ├──► scripts/iter_eval_ml.py             (evaluates ML ensemble vs ML-EM on test.npz + 4 cases)
         └──► src/iter_ml_uncertainty.py ──► scripts/iter_calibrate_uncertainty.py (Mondrian split-conformal)
```

**Status note (verified from commit `1b4ca8b` and `docs/ITER_REDF_RECONSTRUCTION.md`):**
- `src/iter_hxr.py`, `scripts/iter_validate_rb.py`, `scripts/iter_reconstruct.py`, and `scripts/iter_testcases.py` are updated to the new `3BN(a) × boosted dipole` `R_B` and `iter-redf-v2` ML-EM settings (smooth every 100 iterations, plain Poisson noise, `Zeff=2.5, ne=1e20 m^-3`).
- `scripts/iter_train_ml.py` and `src/iter_ml_data.py` were only API-ported in `1b4ca8b`; the documentation explicitly warns that trained ML checkpoints and uncertainty calibration still belong to the **old** `R_B` model.

### 2. Earlier Active Lineage — ADITYA-U `6100×599` Real-Response & Fig. 2 Reconstruction

- Core modules: `src/response_matrix.py`, `src/mlem.py`, `src/degasum.py`, `src/synthetic.py`.
- CLI entry points: `scripts/validate_stage2_real_response.py`, `scripts/degasum_benchmark.py`, `scripts/recreate_fig2_eu152.py`, `scripts/recreate_other_elements.py`, `scripts/phase0_*.py`–`phase5_*.py`, `scripts/diagnose_*.py`, `scripts/eu152_mlem_*.py`, `scripts/check_*.py`.
- Notebooks: `v2_real_H_benchmark/*.ipynb`, `v3_ml/*.ipynb`.
- Tests: `tests/test_core_math.py`.
- Note: `src/response_matrix.py` contains **two** competing loaders: `load_validated_response_matrix()` (expects `data/processed/detector_response_matrix_narrow.npy` + grid `.npy` files) and `load_clean_response_matrix()` (expects `data/response_matrix.csv`).

### 3. Legacy / Archived / Reference Lineage

- `falak-reference-code/`: Standalone older `100×100` DeGaSum implementation (`main.py`, `src/*.py`, `models/degas_cnn_weights.pth`). Not imported by top-level `src/` or `scripts/`.
- `archive/`: Superseded notebooks (`v1_gaussian_placeholder/`) and exploratory PNGs.
- Tracked `data/processed/degas_ml_training_data.npz` and `data/processed/detector_response_matrix.npy` belong to the legacy `100×100` lineage, not the `6100×599` ADITYA-U or `256×256` ITER lineages.

---

## Phase 1D — Data & Artefact Inventory

Detailed inventory of tracked, ignored, referenced, and missing datasets is recorded in [`audit/evidence/data_inventory.md`](../evidence/data_inventory.md).

Summary of what is **missing locally** (not assumed permanently unavailable):
- `data/iter_hxr/` (supervisor-provided ITER detector response and 4 test cases)
- `../testcases/` (professor's 2026-12-08 RE test cases expected by default by `scripts/iter_testcases.py`)
- `data/processed/iter_ml/{train,val,test}.npz` (regenerable via `scripts/iter_make_dataset.py`)
- `results/iter/` and `results/iter/ml/unet_seed*.pt` (generated outputs / checkpoints)
- `data/response_matrix.csv` and `data/LaBr3 spectrum 1kb/*.txt` (ADITYA-U local ignored inputs)
- `data/processed/detector_response_matrix_narrow.npy`, `emeas_grid_keV.npy`, `etrue_grid_keV.npy` (referenced by `src/response_matrix.py` and `phase2b`/`phase2c` scripts)

---

## Verification & Audit Integrity

- No project files were modified, deleted, renamed, or overwritten.
- No branch switch was performed (`master` remains checked out at `a335d14`).
- No packages were installed and no training/expensive computation was executed.
- All audit outputs reside inside `audit/` (`reports/`, `evidence/`, `logs/`, `temporary/`).
- No audit files were staged or committed.

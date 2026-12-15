# Final Audit Report — `ml-assisted-re-distribution` (`iter-redf-v2`)

**Prepared for:** Falak Parmar  
**Audit date:** 2026-12-15  
**Repository:** `D:\projects\DAU_projects\sem3\ml-assisted-re-distribution(Falak)\` (`https://github.com/Falak-Parmar/ml-assisted-re-distribution.git`)  
**Audited branch / baseline commit:** `iter-redf-v2` at `af6da60b33e7ed816ab6e64938726a93875deff9` (`af6da60`)

---

## 1. Executive Summary

- **Audit scope & completion:** Phases 0–7 of the independent audit and the Phase 8 consolidation of the separate ML execution workstream are complete. All `27/27` automated unit tests in the ITER suite pass (`0.475s`), and all seven ITER CLI pipeline scripts (`scripts/iter_*.py`) were executed in the separate execution workstream, producing `results/iter/*`, `data/processed/iter_ml/*.npz`, and `results.zip`.
- **What works well:** The core ITER forward-folding chain (`D_det` probability-per-bin normalization, `(thin * dk) @ D_det == meas_per_bin` to `~1e-8`), relativistic dipole normalization, `iter-redf-v2` noise alignment (`paper_noise=False`), and `27/27` unit tests are internally consistent and verified.
- **Most important caveats & limitations:**
  1. **Forward model (`R_B`) is not independently validated:** `R_B = C · β · 3BN(a) · boosted_dipole` is an empirical surrogate selected on the same 4 supervisor cases (`0.1%–2.5%` measured max error with held-out `C`), rather than Patel et al. (2023) Eq. (2)'s full DDCS + $\eta_f\eta_A$ + e–e bremsstrahlung model. No unseen external X-ray spectrum has been tested.
  2. **ML vs. ML-EM comparisons are mixed & asymmetric:** On `2,000` synthetic test spectra, U-Net beats ML-EM (`91%` vs `83%` ITER pass rate), **but** on the 4 supervisor cases ML and ML-EM are mixed (ML worse on `A_bump`/`B_mono` `E_max` at `1e4` counts and `D_avalanche` `1e6` beam energy; better on `C_gauss` `1e4` and `D_avalanche` `1e4–1e5`). Moreover, ML uses variable-pitch/`eta_jitter` training + `scale_head` while ML-EM assumes fixed `0.1 rad`, and `iter_eval_ml.py` reuses `h` calibrated on all 4 supervisor cases.
  3. **Conformal `95%` coverage is synthetic-generator-conditional:** `uncertainty.md` achieves `95%` coverage on `test.npz` (and `100%` across 10 noise draws on 4 fixed supervisor shapes), but `val.npz[:1500]` is shared between checkpoint selection and conformal calibration, and no distribution-free guarantee holds under real plasma shift.
  4. **Confirmed robustness edge cases:** Negative sub-points in `forward_operator`, `k=0` in `sigma_3bna`, zero-rate inputs in `simulate_counts`/`redf_metrics`, and empty strata in `fit_conformal` raise exceptions or produce `NaN`/`inf`.

---

## 2. Audit Objectives and Scope

This audit evaluated the `iter-redf-v2` branch (ITER HXR monitor REDF reconstruction) across repository structure, datasets/units, end-to-end computational pipeline, ML/statistical methodology, physics/reference-paper alignment, reproducibility, automated tests/robustness, and consolidation of the separate ML execution outputs. The older ADITYA-U `6100×599` and legacy `100×100` lineages were inventoried only where necessary to separate them from the active ITER track. No source code, tests, datasets, checkpoints, or ML outputs were modified by this audit.

---

## 3. Repository Baseline and Inspected Components

- **Git state:** Branch `iter-redf-v2` at `af6da60b33e7ed816ab6e64938726a93875deff9`. Tracked source files are unmodified; working tree shows `M .gitignore` (user-added `paper/` ignore rule) plus untracked `audit/`, `audit.zip`, `local_data.zip`, and `results.zip`.
- **Inspected source & test modules:** `src/iter_hxr.py`, `src/iter_ml_data.py`, `src/iter_ml_model.py`, `src/iter_ml_uncertainty.py`, `src/mlem.py`, `scripts/iter_{validate_rb,reconstruct,testcases,make_dataset,train_ml,eval_ml,calibrate_uncertainty}.py`, `tests/test_iter_{hxr,ml,ml_uncertainty}.py`.
- **Inspected docs & references:** `ITER_UPDATE.md`, `README.md`, `PROJECT_CONTEXT.md`, `AGENTS.md`, `docs/*`, and all 4 PDFs in `paper/` (`Patel et al. 2023`, `Shevelev et al. 2013`, `Khilkevitch et al. 2013`, `Purohit et al. 2020`).

---

## 4. Phase 0–7 Completion Summary

| Phase | Scope | Status | Primary Report |
|---|---|---|---|
| **0–1** | Baseline & repository reconnaissance (+ `af6da60` doc review) | **Complete with unresolved findings** | [`phase_0_1_repository_audit.md`](phase_0_1_repository_audit.md), [`documentation_update_review.md`](documentation_update_review.md) |
| **2** | Dataset, variables, units & provenance | **Complete with unresolved findings** | [`phase_2_dataset_audit.md`](phase_2_dataset_audit.md), [`dataset_generation_audit.md`](dataset_generation_audit.md) |
| **3** | End-to-end computational pipeline | **Complete** | [`phase_3_pipeline_audit.md`](phase_3_pipeline_audit.md), [`phase_3_final_clarifications.md`](phase_3_final_clarifications.md) |
| **4** | ML & statistical audit | **Complete with unresolved findings** | [`phase_4_ml_statistical_audit.md`](phase_4_ml_statistical_audit.md) |
| **5** | Physics audit & reference verification | **Complete with unresolved findings** | [`phase_5_physics_audit.md`](phase_5_physics_audit.md), [`phase_5_reference_verification.md`](phase_5_reference_verification.md) |
| **6** | Execution & reproducibility (pre-`local_data/` snapshot) | **Complete with unresolved findings** | [`phase_6_execution_reproducibility.md`](phase_6_execution_reproducibility.md) |
| **7** | Automated tests, robustness & verification | **Complete with unresolved findings** *(ML outputs consolidated here in Phase 8)* | [`phase_7_automated_tests_robustness_verification.md`](phase_7_automated_tests_robustness_verification.md) |
| **0–7** | Retrospective completion review | **Complete** | [`phase_0_7_completion_review.md`](phase_0_7_completion_review.md) |

---

## 5. Computational Pipeline Findings

- **Four entry-point chains (`phase_3_pipeline_audit.md`, `phase_3_final_clarifications.md`):**
  1. `iter_validate_rb.py` (`data/iter_hxr/` → `rb_validation.{md,png}`)
  2. `iter_reconstruct.py` / `iter_testcases.py` (`data/iter_hxr/` + `../testcases/` → `iter_reconstruction*.md`, `testcases/*`)
  3. `iter_make_dataset.py` → `iter_train_ml.py` → `iter_eval_ml.py` & `iter_calibrate_uncertainty.py` (note: downstream ML scripts also read `data/iter_hxr/` directly).
- **Confirmed cross-stage discrepancies:**
  - `iter_train_ml.py:31` calibrates nominal `h` on all 4 supervisor `CASES`, and `iter_eval_ml.py:77,138–140` reuses it on those same 4 cases (unlike `iter_reconstruct.py:78`).
  - `iter_eval_ml.py:132` scores supervisor cases against full `0.1–35 MeV` truth, whereas `test.npz` (`L98`) and `iter_calibrate_uncertainty.py:152–155` use rebinned/extrapolated `0.5–30 MeV` truth.
  - `src/mlem.py:270–271` applies `smooth_121` on the final iteration (`2000 % 100 == 0`) without renormalization, yielding `+0.116%` predicted-count non-conservation on `A_bump` (`phase7_verification_checks.txt` 4e).

---

## 6. Data and Provenance Findings

- **Verified local inputs (`data/iter_hxr/` & `local_data/`):**
  - `data/iter_hxr/detector_response.csv` (`256×256`, `float64`) is SHA-256 byte-identical to `hxr_forward_response.csv` in all 4 `local_data/data/*` folders; row sums are `0.350` at `k = 0.500 MeV` and `1.000` for `k >= 1.0 MeV` (`phase7_verification_checks.txt`).
  - `(c.thin * dk) @ d` matches `c.meas_per_bin` to `<= 2.99e-8` relative error across all 4 supervisor cases.
  - `local_data/additional/RE_energy.txt` (`8,000` points, `1 eV–2.5 MeV`) is strictly uniform (`de = 312.538942 eV`); `NO_RE.txt` is non-zero below `0.5 MeV` and zero above; all 9 `RE_Zeff*.txt` tails above `30 keV` share an identical normalized shape (`rtol=1e-5`).
- **Missing provenance:** Simulation code/origin, flux-vs-density units, pitch angle, and meaning of `GmaC` for `local_data/additional/` remain undocumented (`ITER_UPDATE.md:107–111`).

---

## 7. Physics and Forward-Model Findings

- **Reference-verified against Patel et al. (2023) (`phase_5_reference_verification.md`):** `256`-bin `0.5–30 MeV` grid, `R_RE_M=0.25`, `MAJOR_RADIUS_M=6.2`, `10 kA` beam, `D_det` thresholded probability convention, `l=100` smoothing period, `E_max` Eq. (7) criterion (`<0.1%`), `I_RE` §8 formula, REDF Eqs. (8–11), and Table 2–3 benchmarks.
- **Reference-verified discrepancies & surrogates:**
  - `src/iter_hxr.py` uses factorized `3BN(a) * boosted_dipole` + scalar `C`, omitting Patel et al. Eq. (2)'s full DDCS, energy-dependent $\eta_f(E'')\eta_A(E'')$, and e–e bremsstrahlung (`n_e d^2σ_ee`).
  - `scripts/iter_testcases.py:79` scales by `Zeff * ne`, leaving e–e (`Zeff + 1`) scaling unresolved.
  - `src/mlem.py` uses `[1/4, 1/2, 1/4]` `smooth_121` and count-scaled `H^T y` init rather than Patel et al.'s moving-mean smoothing and `F / ||R' F||`.
  - Koch & Motz (1959) primary PDF was unavailable for direct `sigma_3bna` prefactor verification.

---

## 8. ML Architecture, Training and Statistical Findings

- **Architecture & training (`src/iter_ml_model.py`, `scripts/iter_train_ml.py`):** `UNet1D(in_ch=3, base=16, depth=4)` predicts 256-bin `softmax` shape `p` + unconstrained scalar `log_yield`, trained with `KL + 0.05*tail + 0.5*physics_deviance + 1.0*scale MSE` (`AdamW` + `OneCycleLR`, 25 epochs). `iter_train_ml.py:102` checks only `mps` else `cpu` (ignores CUDA).
- **Training distribution gap:** Generator families (`bump`, `gaussian`, `avalanche`) omit the sharp `2.5 MeV` cut-off shape of `local_data/additional/` and `NO_RE`.
- **Split & leakage:** No `test.npz` leakage into `train`, `InputNormalizer`, or `fit_conformal`; however, `val.npz[:1500]` is shared between best-epoch checkpoint selection and conformal calibration.

---

## 9. Execution and Reproducibility Findings

- **Environment (`phase6_env_and_git.txt`):** `Python 3.13.6`, `numpy 2.5.1`, `scipy 1.18.0`, `pandas 3.0.5`, `matplotlib 3.11.1`, `torch 2.13.0+cpu`, `scikit-learn 1.9.0`. `requirements.txt` has no version pins; `pytest` is not installed (tests use stdlib `unittest`).
- **Reproducibility:** With `local_data/` mapped to `data/iter_hxr/`, the separate execution workstream ran the entire pipeline and packaged outputs into `results.zip`.

---

## 10. Automated Testing and Robustness Findings

- **Automated tests (`phase7_unittest.txt`):** `27/27` tests in `tests.test_iter_{hxr,ml,ml_uncertainty}` pass in `0.475s`. None of the 7 `scripts/iter_*.py` CLIs have automated integration tests.
- **Confirmed robustness issues (`phase7_verification_checks.txt`):**
  1. `forward_operator` produces `NaN`s when `t_rec[0] < 0.5 * width[0]` (`iter_hxr.py:224–225, 126`).
  2. `sigma_3bna(5.0, 0.0)` returns `inf` with divide-by-zero warnings (`iter_hxr.py:109–114`).
  3. `simulate_counts(zeros)` raises `ValueError`; `redf_metrics(zeros)` warns on `0/0` (`iter_hxr.py:254–255, 301`).
  4. `fit_conformal` raises `IndexError` on empty calibration strata (`iter_ml_uncertainty.py:116–118, 128`).
  5. Final-step `smooth_121` breaks exact ML-EM count conservation (`+0.116%` on `A_bump`).

---

## 11. Empirical ML Execution Results (Reviewed from Execution Workstream Outputs)

*(Note: Audit reviewed the supplied outputs and checkpoint histories; it did not independently re-run the ML training/evaluation scripts.)*

### A. Forward-Model Validation (`results/iter/rb_validation.md`)
- Held-out `C = 4.0751e-10` to `4.0781e-10`. Measured-spectrum max errors: `A_bump 1.7%`, `B_mono 0.1%`, `C_gauss 0.4%`, `D_avalanche 2.5%` (thin-target max error up to `3.3%`). **Qualification:** Cross-case scalar calibration only; formula was selected on the same 4 cases, not independent validation.

### B. Dataset Generation & 5-Seed U-Net Training (`data/processed/iter_ml/*.npz`, `results/iter/ml/unet_seed{0..4}.pt`)
- Verified `train.npz` (`40,000`), `val.npz` (`4,000`), `test.npz` (`4,000`) with all 13 keys.
- Checkpoint histories (`phase8_ml_checkpoints_and_results_zip.txt`):

| Seed | Best Epoch | Best Val Loss | Train @ Best | Final Train (Ep 25) | Final Val (Ep 25) | Final Gen. Gap |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 14 | 0.1069 | 0.0995 | 0.0583 | 0.1270 | +0.0686 |
| 1 | 13 | 0.1101 | 0.0981 | 0.0536 | 0.1284 | +0.0748 |
| 2 | 17 | 0.1125 | 0.0860 | 0.0543 | 0.1341 | +0.0798 |
| 3 | 16 | 0.1148 | 0.0867 | 0.0525 | 0.1375 | +0.0851 |
| 4 | 15 | 0.1070 | 0.0950 | 0.0554 | 0.1318 | +0.0764 |

All 5 seeds show an increasing generalization gap in later epochs (saved `best_state` prevents overfitting from entering inference).

### C. ML vs. ML-EM (`results/iter/ml_vs_mlem.md`)
- **Synthetic `test.npz` (`n=2000`):** ML achieves `91%` ITER pass rate (`median |% dev|`: `E_max 3.8%`, `beam E 5.9%`, `n_RE 5.6%`, `I_RE 5.6%`) vs ML-EM `83%` (`6.9%`, `6.5%`, `6.9%`, `6.6%`).
- **Supervisor cases (mixed):** ML improves `C_gauss` `1e4` `E_max` (`+1.5%` vs `-13.6%`) and `D_avalanche` `1e4–1e5` `n_RE`/`I_RE`, **but** ML is worse on `A_bump` `1e4` `E_max` (`+13.2%` vs `+5.3%`), `B_mono` `1e4` `E_max` (`+6.3%` vs `+1.7%`), and `D_avalanche` `1e6` `beam E` (`+11.8%` vs `+3.1%`). On `D_avalanche`, `30 MeV` grid ceiling caps `31.5 MeV` truth at `-4.8%`.

### D. Uncertainty Calibration (`results/iter/uncertainty.md`, `uncertainty_calibration.json`)
- Mondrian multipliers `q` (`<1e4` / `1e4–1e5` / `>=1e5`): `E_max` `4.0 / 4.4 / 3.5`; `beam E` `3.3 / 4.7 / 5.9`; `n_RE` `4.9 / 7.0 / 8.1`; `I_RE` `4.9 / 7.0 / 8.1`.
- Synthetic `test.npz` (`n=2000`): ensemble-only `±2σ` covers `40%–54%`; calibrated `95%` intervals cover **`95%` across all 4 metrics** (median half-width `2.56 MeV` for `E_max`, `19.9%` for `I_RE`).
- Supervisor cases: `100%` across 10 noise draws per `(case, count)` on 4 fixed shapes. **Limitations:** `val` reuse, same-generator calibration/test, no distribution-shift guarantee, wide intervals.

### E. Noise Sensitivity (`iter_reconstruction.md` vs `iter_reconstruction_paper_noise.md`)
- Dropping bins `< 1` count (`--paper-noise`) severely biases `E_max` low on low-count spectra: e.g., `C_gauss` `1e4` (`-13.6%` → `-26.5%`) and `D_avalanche` `1e4`/`1e5` (`-10.2%` → `-60.6%`; `-5.6%` → `-32.9%`).

### F. Professor Test Cases (`results/iter/testcases/testcases.md`)
- All 10 files (`NO_RE` + 9 `RE_Zeff*`) processed through forward + ML-EM (`15.6` to `8.13e4` counts/s; `E_max` `+11.7%` to `+14.1%` above `0.6 MeV`). **Note:** Only ML-EM was evaluated here; U-Net was not run on `../testcases/`.

---

## 12. Consolidated Findings Register

Maintained in full in [`audit/evidence/consolidated_findings_register.md`](../evidence/consolidated_findings_register.md) (21 deduplicated entries `F01–F21`).

---

## 13. Outstanding Questions and External Dependencies

Preserved in [`audit/evidence/open_questions.md`](../evidence/open_questions.md) (#1–19):
- Professor clarifications needed: e–e bremsstrahlung (`Zeff` vs `Zeff+1`), `../testcases/` provenance/units/`GmaC`/pitch, and an unseen X-ray spectrum (or full `h`) for independent `R_B` validation.
- Primary reference gap: Koch & Motz (1959) PDF for exact `sigma_3bna` prefactor check.

---

## 14. Recommended Priorities for Falak

1. **Resolve external physics questions with the professor** (`Zeff+1` e–e bremsstrahlung, `../testcases/` metadata, independent `R_B` spectrum or full `h`).
2. **Fix evaluation & calibration hygiene:** Hold out the test case in `iter_eval_ml.py` (`F01`), unify truth definitions (`F02`), and separate `val` checkpoint selection from conformal calibration (`F03`).
3. **Add `2.5 MeV` cut-off / `NO_RE` coverage** to `iter_ml_data.py` if ML will be applied to `../testcases/` (`F07`), and patch the 4 confirmed robustness edge cases (`F10–F13`) + CUDA detection (`F15`).
4. **Update stale docs** (`README.md` L30, `AGENTS.md`, `docs/repo_map.md`, `docs/ITER_REDF_RECONSTRUCTION.md` body) (`F18`).

---

## 15. Explicit Audit Limitations & Execution Log Qualification

> The original execution task logs (`task-72.log`, `task-80.log`, `task-95.log`, and `task-102.log`) as well as the original execution commands, exit codes, and execution durations were retained in the separate Antigravity execution environment and are **not** packaged inside `audit.zip`. What *is* included in `audit.zip` is the checkpoint training histories (`audit/logs/phase8_ml_checkpoints_and_results_zip.txt`), references to the generated `results/iter/` execution outputs, and the SHA-256 manifest (`audit/evidence/handoff_sha256_manifest.txt`). The absence of the original task logs and command/duration records limits independent inspection of the complete execution stdout but does not invalidate the supplied results.

- This missing-log condition is classified as an **evidence-packaging limitation (`F17`)**, not an implementation defect or blocker to audit completion.
- The audit reviewed the supplied execution outputs, checkpoint histories, and `results.zip` rather than independently re-running ML training or evaluation.

---

## 16. Final Handoff Assessment & Archive Relationship

- **`audit.zip` vs. `results.zip`:**
  - **`audit.zip`** contains the complete `audit/` directory (`reports/`, `evidence/`, `logs/`, including this final report, the consolidated findings register, and `phase8_ml_checkpoints_and_results_zip.txt`).
  - **`results.zip`** (separately generated by the execution workstream, `24.8 MB`) contains the full `results/` tree (`unet_seed0..4.pt`, `uncertainty_calibration.json`, all `.md` tables, and `.png` plots), avoiding `25 MB` of binary duplication inside `audit.zip`.
- **Handoff readiness:** **Ready for handoff.** Phases 0–8 are complete, all evidence is preserved, and all limitations and open scientific questions are explicitly documented.

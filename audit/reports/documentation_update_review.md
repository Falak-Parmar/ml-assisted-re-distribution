# Documentation Update Review (`iter-redf-v2` — Commit `af6da60`)

**Review date:** 2026-12-13  
**Repository:** `ml-assisted-re-distribution` (`d:/projects/DAU_projects/sem3/ml-assisted-re-distribution(Falak)`)  
**Scope:** Documentation-only review of the newly pushed Markdown updates on `iter-redf-v2`, reconciled against the Phase 0–1 audit ([`phase_0_1_repository_audit.md`](phase_0_1_repository_audit.md)).

---

## 1. Latest Branch and Commit Information

- **Documented / Verified fact:** Active local branch is `iter-redf-v2`.
- **Documented / Verified fact:** `git fetch origin` showed `iter-redf-v2` was 1 commit behind `origin/iter-redf-v2` (`1939334..af6da60`).
- **Documented / Verified fact:** Fast-forward merge (`git merge --ff-only origin/iter-redf-v2`) updated local `HEAD` cleanly to:
  - **Commit SHA:** `af6da60b33e7ed816ab6e64938726a93875deff9` (`af6da60`)
  - **Author / Date:** Falak Parmar, `Sun Dec 13 08:21:33 2026 +0530`
  - **Commit message:** `docs: ITER handoff for ML retraining; plain Poisson noise in ML data generator`
- **Documented / Verified fact:** No local tracked files were modified or overwritten; `audit/` (and pre-existing untracked `audit.zip`) remain intact.

---

## 2. Newly Added / Modified Markdown Files

Diff (`git diff --name-status 1939334..af6da60`, archived in [`audit/logs/doc_update_af6da60_diff.txt`](../logs/doc_update_af6da60_diff.txt)):

| Status | File | Summary of Change |
|---|---|---|
| **Added** | `ITER_UPDATE.md` (113 lines; note uppercase filename vs. prompt's `ITER_update.md`) | New handoff document for Aditya covering the ITER HXR REDF task, `iter-redf-v2` changes, `R_B` and ML-EM results, run commands, ML retraining instructions, and open professor questions. |
| **Modified** | `README.md` (L11–13, L63) | Added section `## ITER runaway-electron work (branch iter-redf-v2)` linking to `ITER_UPDATE.md` and `docs/ITER_REDF_RECONSTRUCTION.md`; replaced the stale *"There is no `docs/` directory in the current worktree"* sentence with `` `docs/` holds the project notes and the ITER REDF write-up (`docs/ITER_REDF_RECONSTRUCTION.md`). `` |
| **Modified** | `docs/ITER_REDF_RECONSTRUCTION.md` (L7) | Prepended `Current state and ML handoff: [ITER_UPDATE.md](../ITER_UPDATE.md).` to the top callout block. |
| *(Non-MD, same commit)* | `src/iter_ml_data.py` (+7/-?) | Updated `GeneratorConfig.paper_noise=False` default per commit message and `ITER_UPDATE.md` L31 (not audited at code level in this doc-only review). |

---

## 3. Summary of the Updated Research Objective

- **Documented fact (`README.md`, L3–9, `## ITER runaway-electron work` L11–13):**
  - The top-level repository objective remains **ML-assisted deconvolution of gamma-ray energy spectra for the ADITYA-U real detector response matrix (`6100 × 599`)**, combining classical ML-EM and data-driven approaches, based on **A.E. Shevelev et al. (2013)**.
  - `README.md` L11–13 explicitly describes the `iter-redf-v2` work as *"A separate, experimental line of work: reconstructing the runaway electron energy distribution from the ITER hard X-ray monitor's measured spectrum (ML-EM, with an ML ensemble as research)."*
- **Documented fact (`ITER_UPDATE.md`, L3, `## 1. The task` L7–22):**
  - Status is explicitly **EXPERIMENTAL**, synthetic ITER configuration, **not ADITYA-U** (`ITER_UPDATE.md` L3).
  - The stated task is: *"Measured X-ray spectrum in, runaway electron distribution (REDF) out, for the ITER hard X-ray monitor"* (`ITER_UPDATE.md` L9).
- **Instrument generality vs. ITER vs. ADITYA-U:**
  - **Documented fact:** Neither `README.md`, `ITER_UPDATE.md`, nor `docs/ITER_REDF_RECONSTRUCTION.md` frames the `iter-redf-v2` pipeline as an instrument-agnostic framework. `ITER_UPDATE.md` L3, L9–22 is specific to the ITER hard X-ray monitor (`256` channels, `0.5–30 MeV`, `D_det`, `R_B`).
  - **Documented fact:** ADITYA-U remains the primary subject of `README.md` (L3–6, L28–97), `PROJECT_CONTEXT.md`, `AGENTS.md`, `docs/data_setup.md`, and `docs/open_physics_questions.md`, and is explicitly separated from the experimental ITER track (`README.md` L11–13; `ITER_UPDATE.md` L3).
  - **Unknown:** Whether there is a longer-term plan to unify the ADITYA-U (`6100 × 599` gamma-ray) and ITER (`256 × 256` HXR bremsstrahlung) pipelines into a general multi-instrument framework is **not** stated in the documentation.

---

## 4. Scientific Methodology and Assumptions

### Forward Model (`ITER_UPDATE.md`, `## 1. The task`, L11–22; `## 2. What changed`, L26–35)
- **Documented equation (`ITER_UPDATE.md`, L12):**
  $$y = D \cdot R_B \cdot f + \text{noise}$$
  - $y$: measured spectrum, 256 channels, `0.5–30 MeV` (`ITER_UPDATE.md`, L17).
  - $D$: detector response (photon energy → detector channel), `data/iter_hxr/detector_response.csv` (`ITER_UPDATE.md`, L18).
  - $R_B$: electron energy → photons reaching the detector (**not supplied, rebuilt in `src/iter_hxr.py`**; `ITER_UPDATE.md`, L19).
  - $f$: REDF, electrons per $\text{m}^3$ per $\text{MeV}$ (`ITER_UPDATE.md`, L20).
- **Documented `R_B` formulation (`ITER_UPDATE.md`, L28–29; `docs/ITER_REDF_RECONSTRUCTION.md`, L7):**
  - `R_B = C · β · 3BN(a) · boosted dipole`, gyro-averaged, line of sight at $90^\circ$ to $B$, with a single constant $C \approx 4.08\times 10^{-10}$ and no fitted photon-energy efficiency curve $\eta(E'')$.
  - Pitch distribution is retained at each energy (for the 2D avalanche case) rather than averaged independently (L28).
  - `R_B` is averaged across each electron-energy bin to remove a reported `9 %` bias on soft spectra (L29).
  - Reference plasma for the old/four supervisor cases: $Z_{\text{eff}} = 2.5$, $n_e = 1\times 10^{20}\ \text{m}^{-3}$ (`ITER_UPDATE.md`, L30, L113).

### Reconstruction & Noise Methodology (`ITER_UPDATE.md`, L28–36, L50–66)
- **ML-EM:** Smooths every `100` iterations (changed from `20`, matching Patel et al. 2023 `l=100`; L30). Leaves out the `0.50 MeV` bin (zero sensitivity; L28). Assumes pitch `0.1 rad` in reconstruction (L52).
- **Noise model:** Plain Poisson noise in every channel by default (`GeneratorConfig.paper_noise=False` in `src/iter_ml_data.py`, and default in `simulate_counts`; L30–31, L35). The paper's recipe of zeroing bins with $<1$ expected count is retained behind `--paper-noise` / `paper_recipe=True` (L35, L80).
- **ML pipeline (`ITER_UPDATE.md`, `## 5. ML: what is stale and what to do`, L84–103):**
  - Existing ML ensemble checkpoints (`results/iter/ml/`), `uncertainty_calibration.json`, and ML/uncertainty tables in `docs/ITER_REDF_RECONSTRUCTION.md` are **explicitly marked stale** (built with old `R_B`, old noise, old ML-EM; L86).
  - Evaluation criterion stated in `ITER_UPDATE.md` L103: ML only counts as an improvement if it beats the new ML-EM on the same inputs and metrics and stays physics-consistent ($H \cdot x \approx y$, non-negative).

### Claims Requiring Verification Against Papers or Professor Material
1. **Unverified `R_B` generator equivalence (`ITER_UPDATE.md`, L19, L41, L109–110):** `R_B` was chosen/calibrated on the professor's four cases (`Bump`, `Mono`, `Gauss`, `Avalanche`) with only $C$ held out per case; independent verification against an X-ray spectrum from the professor's own code on a new case (or receiving the full $h$ directly) is explicitly listed as open (`ITER_UPDATE.md`, L109–110).
2. **Electron–electron bremsstrahlung scaling (`ITER_UPDATE.md`, L107):** Whether emission scales as $n_e \cdot Z_{\text{eff}}$ or $n_e \cdot (Z_{\text{eff}} + 1)$ is unconfirmed.
3. **2026-12-08 test cases (`ITER_UPDATE.md`, L68–70, L108, L111):** Pitch angle ($\le 0.2\ \text{rad}$), whether the identical $>30\ \text{keV}$ tail shape across all 9 cases is intended, whether units are flux or density, and the meaning of `GmaC` in filenames are unconfirmed.
4. **Patel et al. (2023) `l=100` smoothing & noise recipe (`ITER_UPDATE.md`, L30, L35):** Claimed match to Patel et al. (2023) requires verification against `notes/papers/Patel_2023_Phys_Scr_98_085604.pdf` (git-ignored, absent locally).

---

## 5. Data Provenance Findings

| Dataset / Input | Documented Source & Provenance | Classification | Local Status |
|---|---|---|---|
| `data/iter_hxr/detector_response.csv` (called `hxr_forward_response.csv` by professor; `ITER_UPDATE.md` L18) | Professor-supplied (`2026-11-29`), byte-identical to `hxr_forward_response.csv` (`ITER_UPDATE.md` L18, L74; `docs/ITER_REDF_RECONSTRUCTION.md`) | **Professor-provided** | Missing locally (git-ignored) |
| `data/iter_hxr/{bump,Mono,Gauss,ava}/hxr_forward_*` | Professor-supplied 4 test cases (Patel et al. 2023 Fig. 16 shapes A–D; `ITER_UPDATE.md` L17, L74; `docs/ITER_REDF_RECONSTRUCTION.md`) | **Professor-provided / Paper-derived** | Missing locally (git-ignored) |
| `../testcases/` (`RE_energy.txt`, `NO_RE.txt`, `RE_Zeff*_ne*_te*_GmaC*.txt`) | Professor's 9 RE + 1 `NO_RE` distributions (`2026-12-08`, `1 eV–2.5 MeV`; `ITER_UPDATE.md` L68–70) | **Professor-provided** (units/flux-vs-density & `GmaC` partially unconfirmed, L111) | Missing locally (outside repo) |
| `R_B` (used in `src/iter_hxr.py` & `scripts/iter_testcases.py`) | **Not supplied**; analytical formula `C · β · 3BN(a) · boosted dipole` identified/calibrated on the 4 professor cases (`ITER_UPDATE.md` L19, L41) | **Code-generated / Fitted to professor cases** | Computed in code |
| `data/processed/iter_ml/{train,val,test}.npz` | Generated by `scripts/iter_make_dataset.py` using rebuilt `R_B` + professor `D_det` + plain Poisson (`ITER_UPDATE.md` L31, L91) | **Synthetic / Code-generated** | Missing locally (git-ignored) |
| `results/iter/ml/unet_seed*.pt` & `uncertainty_calibration.json` | Trained by `scripts/iter_train_ml.py` / `iter_calibrate_uncertainty.py` (`ITER_UPDATE.md` L86, L92–94) | **Code-generated** (existing remote/prior artifacts noted as stale) | Missing locally (git-ignored) |
| `data/response_matrix.csv`, `data/drf_corner.csv`, `data/LaBr3 spectrum */` | ADITYA-U real detector response & LaBr3 calibration files (`README.md` L59) | **Professor/Supervisor-provided (ADITYA-U)** | Missing locally (git-ignored) |
| `data/raw/graph_*.csv` | Digitized reference-paper curves (`docs/repo_map.md`) | **Paper-derived** | Tracked & present locally |
| `data/processed/degas_ml_training_data.npz`, `detector_response_matrix.npy` | Legacy `100×100` DeGaSum files (`README.md` L58) | **Code-generated (legacy)** | Tracked & present locally |

---

## 6. Instrument-Independence Assessment

- **Documented fact:** `ITER_UPDATE.md` describes an **ITER-specific** pipeline (`y = D · R_B · f + noise` on a `256`-channel, `0.5–30 MeV` grid).
- **Instrument-independent components (in principle):**
  - Core iterative deconvolution mathematics (ML-EM / Richardson-Lucy updates in `src/mlem.py` and generic `reconstruct_redf` inversion loop) and statistical tools (Poisson noise simulation, split-conformal uncertainty calibration) are mathematically general to non-negative linear inverse problems $y = H x + n$. *(Inference from documented equations in `README.md` L19 and `ITER_UPDATE.md` L12.)*
- **Instrument-dependent components (documented):**
  1. **Detector response $D$:** `256×256`, `0.5–30 MeV`, `0.116 MeV` bins, `0.5 MeV` threshold and reduced optical coupling broadening (`docs/ITER_REDF_RECONSTRUCTION.md`; `ITER_UPDATE.md` L17–18).
  2. **Bremsstrahlung & viewing geometry $R_B$:** Specific to tokamak runaway electrons with $90^\circ$ perpendicular line of sight to $B$, gyro-averaged `3BN(a)` + boosted dipole, single calibration constant $C \approx 4.08\times 10^{-10}$, and reference plasma $Z_{\text{eff}}=2.5, n_e=10^{20}\ \text{m}^{-3}$ (`ITER_UPDATE.md` L28–30).
  3. **Energy grid & threshold rules:** `0.50 MeV` bin exclusion in ML-EM (`ITER_UPDATE.md` L28), `30 MeV` upper grid limit (causes `-4.8 %` `E_max` floor on `35 MeV` avalanche; L64), and sub-threshold extrapolation below `0.5 MeV` (L65).
  4. **ML training priors:** `UNet1D` input channels (`256`), `eta_jitter=0.05`, `0.05–0.25 rad` pitch sampling, and paper-family shape priors (`ITER_UPDATE.md` L98–100).
- **Limitations to generalizing across instruments:**
  - `ADITYA-U` (`6100×599` gamma-ray `H_d`, `0.5–6099.5 keV` measured, `20–6000 keV` true, no `H_e`) and `ITER` (`256×256` HXR `D·R_B`, `0.5–30 MeV`) use separate modules, grids, and physical operators; no unified abstraction exists in the documentation.

---

## 7. Changes to Previous Phase 0–1 Findings

| Phase 0–1 Finding | Status After Commit `af6da60` |
|---|---|
| `README.md` falsely claimed *"There is no `docs/` directory in the current worktree."* | **Resolved / Outdated:** `README.md` L63 now states `` `docs/` holds the project notes and the ITER REDF write-up (`docs/ITER_REDF_RECONSTRUCTION.md`). `` |
| `README.md` did not mention `iter-redf-v2` or the ITER REDF pipeline. | **Updated:** `README.md` L11–13 now adds `## ITER runaway-electron work (branch iter-redf-v2)` linking to `ITER_UPDATE.md` and `docs/ITER_REDF_RECONSTRUCTION.md`. |
| `src/iter_ml_data.py` noise mismatch vs. `iter-redf-v2` ML-EM (`1939334`). | **Updated:** `ITER_UPDATE.md` L31 & commit `af6da60` state `src/iter_ml_data.py` now defaults to `GeneratorConfig.paper_noise=False` (plain Poisson noise), aligning the ML generator with the ML-EM benchmark. |
| Stale ML checkpoints & uncertainty calibration on `iter-redf-v2`. | **Confirmed & Clarified:** `ITER_UPDATE.md` L84–95 explicitly marks `results/iter/ml/`, `uncertainty_calibration.json`, and `docs/ITER_REDF_RECONSTRUCTION.md` ML tables as stale and hands off retraining/recalibration to Aditya. |
| Working tree on `master` instead of `iter-redf-v2`. | **Resolved (prior task):** Local workspace is now on `iter-redf-v2` at `af6da60`. |
| Missing local external datasets (`data/iter_hxr/`, `../testcases/`, `data/response_matrix.csv`, etc.). | **Unchanged:** External/git-ignored datasets remain absent locally. |

---

## 8. Contradictions and Unresolved Questions

### Contradictions Still Present in Documentation
1. **`README.md` internal contradiction:** `README.md` L11–13 introduces `iter-redf-v2`, but `README.md` L30 still states *"The actively worked branch is `aditya` (`origin/aditya`)"* and `README.md` L94–97 still directs users to start at `Stage2_LaBr3_Benchmark_EDA.ipynb` and `validate_stage2_real_response.py`.
2. **`AGENTS.md` path mismatch:** `AGENTS.md` still cites `data/raw/response_matrix.csv` as `"VERIFIED"`, whereas `README.md` L59, 83 and `docs/data_setup.md` specify `data/response_matrix.csv`.
3. **`docs/ITER_REDF_RECONSTRUCTION.md` vs. `ITER_UPDATE.md`:** `docs/ITER_REDF_RECONSTRUCTION.md` still contains the old `2BN + η(E″)` `R_B`, `l=20` smoothing, and old ML/uncertainty tables in its body (mitigated only by the top warning banner).
4. **Professor filename vs. repo filename:** `ITER_UPDATE.md` L18 notes the professor's file `hxr_forward_response.csv` corresponds to `data/iter_hxr/detector_response.csv` (and L22 notes the professor may think it is the full $h$, whereas it is only $D$).
5. **`docs/repo_map.md` staleness:** Still dated `2026-08-28` and omits `iter-redf` / `iter-redf-v2` and `ITER_UPDATE.md`.

### Unresolved Questions
All 10 questions from Phase 0–1 plus newly surfaced questions from `ITER_UPDATE.md` (including professor physics questions #1–5 in `ITER_UPDATE.md` L105–112) are recorded in [`audit/evidence/open_questions.md`](../evidence/open_questions.md).

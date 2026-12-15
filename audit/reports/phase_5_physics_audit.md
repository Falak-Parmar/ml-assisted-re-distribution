# Phase 5: Physics Audit — ITER REDF Reconstruction

## 1. Audit Metadata and Repository Baseline

- **Audit date:** 2026-12-14
- **Repository:** `D:\projects\DAU_projects\sem3\ml-assisted-re-distribution(Falak)\`
- **Branch / Commit:** `iter-redf-v2` at `af6da60b33e7ed816ab6e64938726a93875deff9` (`af6da60`)
- **Git status:** Clean relative to `origin/iter-redf-v2` (untracked `audit/` and `audit.zip` only)
- **Prior audits reviewed:** `forward_model_audit.md`, `phase_2_dataset_audit.md`, `phase_3_pipeline_audit.md`, `phase_3_final_clarifications.md`, `phase_4_ml_statistical_audit.md`, `open_questions.md`, `ITER_UPDATE.md`, `docs/ITER_REDF_RECONSTRUCTION.md`.
- **Mode:** Read-only physics audit (no code edits, no dataset regeneration, no training, no installs).

---

## 2. Executive Summary

- **What is mathematically & dimensionally sound:** Relativistic kinematics (`beta_of`, `E_0`), `boosted_dipole` normalization and solid-angle Jacobian, gyro-phase symmetry over $[0, \pi]$, and the dimensional structure of `forward_operator` ($H = D R_B$) and `I_RE_A` (assuming `D` is probability per deposited bin) are mathematically consistent.
- **What is empirically fitted rather than first-principles:** `R_B = C · β · 3BN(a) · boosted_dipole` is an empirical generator identification selected on the 4 supervisor cases (`src/iter_hxr.py:11–16`), not an independent first-principles transport calculation.
- **Most consequential physics concerns:**
  1. **Circular validation of `R_B`:** Formula selection and calibration both rely on the same 4 supervisor cases; no unseen external X-ray spectrum has been tested (`ITER_UPDATE.md:41, 109`).
  2. **Factorized `3BN(a) * boosted_dipole` approximation:** Replaces a full doubly-differential cross-section $\frac{d^2\sigma}{dk\,d\Omega}$ with an energy-independent boosted rest-frame dipole.
  3. **Fixed `0.1 rad` pitch assumption in reconstruction & `I_RE_A` using total $\beta$ instead of $\beta\cos\theta$:** Causes systematic yield/current bias when pitch angle is wide or energy-dependent (e.g., avalanche).
  4. **Unresolved plasma scaling (`Z_eff` vs. `Z_eff + 1`) and missing primary references/data:** Neither the reference PDFs nor `data/iter_hxr/` / `../testcases/` are present locally.

---

## 3. Scope and Evidence Limitations

- **General vs. ITER-specific scope:** While the Shepp–Vardi ML-EM solver (`src/mlem.py`) and conformal calibration (`src/iter_ml_uncertainty.py`) are mathematically general to non-negative linear inverse problems, `src/iter_hxr.py` is **ITER-specific** (`256`-bin `0.5–30 MeV` grid, $90^\circ$ perpendicular line of sight, `R_RE_M = 0.25 m`, `D_det`, and empirical constant `C`). Applicability to other instruments (such as ADITYA-U) is **not** established.
- **Missing primary references (`Test-Path` / recursive search):** Zero `.pdf` or `.docx` files exist locally (`paper_1.pdf`, `paper_2.pdf`, `Purohit_2020_J._Inst._15_P08015.pdf`, `Patel_2023_Phys_Scr_98_085604.pdf`, `Abs_IPR_DAIICT_2026_REdist.docx` are all absent). Therefore, all paper comparisons are marked **incomplete** where primary PDFs are required.
- **Missing external datasets:** `data/iter_hxr/` and `../testcases/` are absent locally, so `D_det` normalization and numerical agreement cannot be independently run or inspected.

---

## 4. Physics Implementation Review

### A. Relativistic Kinematics (`src/iter_hxr.py:33, 108–111, 125–126`, `src/iter_ml_data.py:119–121`)
- **Confirmed implementation facts:** Uses `ME_MEV = 0.51099895` (`L33`), $\gamma = E_0 = 1 + T/m_e c^2$ (`L108`), $\tilde{k} = k/m_e c^2$ (`L109`), final electron energy $E = E_0 - \tilde{k}$ (`L111`), momentum $p = \sqrt{\gamma^2 - 1}$ (`iter_ml_data.py:119`), and $\beta = \sqrt{1 - \gamma^{-2}}$ (`L125–126`). Energy conservation $k < T$ is enforced by `ok = k_mev < t_mev` (`L110`).
- **Software robustness / domain edge cases:** `beta_of` does not guard $T < 0$ (reachable if `forward_operator` is called with `t_rec[0] < 0.5 * width[0]`); `sigma_3bna` evaluates `4 / k` and `log(2 * e0 * e / k)` before `np.where(ok, ...)`, failing for $k \le 0$.

### B. Bremsstrahlung Cross-Section (`src/iter_hxr.py:102–114`)
- **Confirmed implementation fact:** `sigma_3bna` computes $S = \max\{0, \frac{4}{\tilde{k}}(1 + r^2 - \frac{2}{3}r)[\ln(\frac{2 E_0 E}{\tilde{k}}) - \frac{1}{2}]\}$ with $r = E/E_0$, omitting $\alpha r_e^2 Z^2$ (absorbed into `C`).
- **Scientific limitation:** Near $k \to T$ (and at mildly relativistic $T$), the Born high-energy formula `3BN(a)` can turn negative where $\ln(2 E_0 E/\tilde{k}) < 0.5$; `np.clip(val, 0.0, None)` (`L114`) truncates this rather than applying Coulomb/Elwert corrections.
- **Reference verification:** **Incomplete** (Koch & Motz 1959 and Patel et al. 2023 PDFs unavailable locally).

### C. Relativistic Angular Distribution (`src/iter_hxr.py:117–176`)
- **Confirmed implementation facts:** `boosted_dipole` (`L117–122`) transforms $\frac{3}{16\pi}(1 + \cos^2\psi')$ via $\cos\psi' = (\cos\psi - \beta)/(1 - \beta\cos\psi)$ and $(1 - \beta^2)/(1 - \beta\cos\psi)^2$ (integrates to $1$ over $4\pi$, verified by `tests/test_iter_hxr.py:14–18`). `angular_factor` (`L129–140`) uses $\cos\psi = \sin\theta\cos\phi$ for a line of sight $\perp \mathbf{B}$ and `n_phi = 96` midpoint nodes on $[0, \pi]$ (exact by $\cos\phi$ symmetry).
- **Potential physics issue:** Factorizing $\frac{d^2\sigma}{dk\,d\Omega} \propto S_{\text{3BN(a)}}(T,k)\,A(\beta,\cos\psi)$ assumes the photon angular distribution depends only on $\beta$ and $\cos\psi$, independent of photon energy $k$ (unlike exact 2BN/2BS formulas). Its justification here is purely empirical (`src/iter_hxr.py:15–16`).

### D. Pitch-Angle Distribution
1. **Reconstruction (`iter_hxr.py:49, 208, 287`):** Fixed `DEFAULT_PITCH_RAD = 0.1` rad.
2. **Supervisor cases (`iter_hxr.py:163–176`):** `0.1` rad for `A–C`; 2D energy-dependent $p(\theta \mid E)$ for `D_avalanche` (`0.51` rad at `0.5 MeV` → `0.10` rad at `30 MeV`).
3. **ML training (`iter_ml_data.py:48, 167–173`):** `Uniform(0.05, 0.25)` rad for 1D families; Eq. 11 2D `(E, theta)` for `avalanche`.
4. **Professor's 2026-12-08 test cases (`iter_testcases.py:53`):** Assumed `0.1` rad; true pitch unknown (`ITER_UPDATE.md:108`).
- **Physical consequence:** At $90^\circ$ to $\mathbf{B}$, larger pitch angles increase $\max_\phi \cos\psi = \sin\theta$, boosting forward-beamed photon yield toward the detector (`+3%` at `0.13 rad`, `+18%` at `0.23 rad`, `+74%` at `0.36 rad`, `src/iter_ml_model.py:8–10`). Reconstructing with fixed `0.1 rad` therefore overestimates $n_{\text{RE}}$ when true pitch is wider.

### E. Calibration Constant & Physical Normalization (`src/iter_hxr.py:190–201`)
- `C` (`≈ 4.08e-10`) absorbs $n_e$, $Z_{\text{eff}}$ (and e–e term if any), $\alpha r_e^2$, $A_{\text{det}}\Omega L_{\text{chord}}$, and any scalar transmission factor.
- **Units:** `photons s^-1 MeV^-1 m^3` (per unit kernel), dimensionally consistent for fixed reference plasma (`Zeff=2.5, ne=1e20 m^-3`).
- **Limitation:** A single global scalar $C$ assumes identical plasma composition, density, and geometry across all cases unless explicitly rescaled (as done in `scripts/iter_testcases.py:79`).

### F. Detector Response & Complete Forward Operator (`H = D R_B`)
- `forward_operator` (`src/iter_hxr.py:204–228`) averages `kernel_fn` over `n_sub = 20` sub-points per RE bin (`L223–225`), multiplies by $C \cdot \nabla k$, and computes `(photons_per_bin @ detector).T` (`L227`).
- **Sub-bin averaging:** Physically appropriate near the steep `0.5 MeV` threshold turn-on (`L215–216`), though `src/iter_ml_data.py:62` omits `n_sub=20` and evaluates at `0.1 MeV` `E_FINE` centers.
- **Unverified normalization:** `photons_per_bin @ detector` requires `detector[j, m]` to be dimensionless probability per deposited bin `m`. This cannot be verified locally while `detector_response.csv` is missing.

### G. Plasma Parameters & Emission Assumptions
- `src/iter_hxr.py` has **no** $Z_{\text{eff}}$, $n_e$, or $T_e$ parameters.
- `scripts/iter_testcases.py:44, 54, 79` scales rates by `(zeff * ne) / (2.5 * 1e20)`.
- **Unresolved (`ITER_UPDATE.md:107`):** Whether the professor's code includes electron–electron bremsstrahlung (scaling as $n_e(Z_{\text{eff}}+1)$ rather than $n_e Z_{\text{eff}}$) is unknown. If $Z_{\text{eff}}$ differs from `2.5`, neglecting the `+1` e–e term introduces a systematic rate error.

### H. REDF Metrics & Physical Interpretation (`src/iter_hxr.py:39, 235–264`)
- `n_RE_m3 = sum(n)`, `beam_energy_MeV_m3 = sum(n * e)`, `E_max_MeV` (`1e-3` tail-energy threshold, `L255–257`), `I_RE_A = e c (\pi R_{\text{RE}}^2) \sum n_i \beta(E_i)` (`L258`).
- **Potential physics issues in `I_RE_A`:**
  1. Uses total speed $\beta$ rather than parallel velocity $\beta_\parallel = \beta\cos\theta$ (`~0.5%` at `0.1 rad`, `~12%` at `0.5 rad`).
  2. Assumes uniform circular beam of radius `R_RE_M = 0.25 m` (`L39`).
- **Low-energy extrapolation (`L235–242`):** Constant extrapolation below `0.5 MeV` down to `0.05 MeV` is an unphysical surrogate for missing detector sensitivity below `0.5 MeV`.

---

## 5. Reference-Paper Comparison

| Item | Code Implementation | Reference Equation / Description | Agreement | Evidence |
|---|---|---|---|---|
| Koch & Motz `3BN(a)` | `src/iter_hxr.py:102–114` | Koch & Motz (1959) 3BN(a) | **Incomplete** | Reference PDF unavailable locally |
| Paper geometry `R_RE_M=0.25`, `MAJOR_RADIUS_M=6.2` | `src/iter_hxr.py:39–40` | Patel et al. (2023) §2 | **Incomplete** | `Patel_2023_Phys_Scr_98_085604.pdf` unavailable locally |
| `E_max` `1e-3` tail criterion & `I_RE` formula | `src/iter_hxr.py:245–264` | Patel et al. (2023) §3 / Eq. 7 | **Incomplete** | PDF unavailable locally (`test_truth_metrics_match_paper_table_2` skipped without `data/iter_hxr/`) |
| ML-EM smoothing `l=100` & `--paper-noise` | `src/iter_hxr.py:276–304` | Patel et al. (2023) §5 | **Incomplete** | PDF unavailable locally |
| REDF families (Eqs. 8–11) | `src/iter_ml_data.py:93–130` | Patel et al. (2023) Fig. 16 / Eqs. 8–11 | **Incomplete** | PDF unavailable locally |

---

## 6. Calibration and Independent-Validation Assessment

1. **Mathematical correctness (Verified):** `boosted_dipole` normalization, gyro-averaging symmetry, and dimensional consistency of `forward_operator` and `I_RE_A` hold mathematically.
2. **Calibration agreement (Confirmed, but non-independent):** `scripts/iter_validate_rb.py` holds out $C$ per case (`L45`) and reports `0.1%–2.5%` error (`ITER_UPDATE.md:43–48`), **but** the functional form `3BN(a) * boosted_dipole` was itself selected on those same 4 cases (`src/iter_hxr.py:15–16`).
3. **Independent predictive validation (Absent):** No unseen X-ray spectrum from the professor's forward code has been tested (`ITER_UPDATE.md:109`). `scripts/iter_testcases.py:10` explicitly notes *"The same R_B makes and inverts the spectra, so this tests ML-EM, not R_B."*

---

## 7. Detector Response and Normalization Assessment

- **Confirmed implementation fact:** `load_detector_response` (`src/iter_hxr.py:66–72`) checks only `np.allclose(k_cols, k_rows)` and does not validate non-negativity, finiteness, or row sums.
- **Unresolved:** Whether `data/iter_hxr/detector_response.csv` rows sum to $\le 1$ (probability per deposited bin, required by `L227`) cannot be verified locally because the file is missing.

---

## 8. Physical Assumptions and Limitations

- **No independent `R_B`:** Rebuilt empirically from 4 cases (`src/iter_hxr.py:11–16`).
- **Fixed `0.1 rad` pitch in ML-EM:** Fails to capture energy–pitch correlation in avalanches or unknown pitch in new test cases.
- **`30 MeV` upper grid truncation:** Caps `E_max` at `30 MeV` even when avalanches reach `35 MeV` (`ITER_UPDATE.md:64`).
- **Blind `< 0.5 MeV` region:** Excluded from ML-EM (`L326–333`) and filled by flat extrapolation (`L235–242`).

---

## 9. Findings Classified by Severity and Confidence

| ID | Classification | Severity | Code / Ref | Summary & Required Evidence |
|---|---|---|---|---|
| P1 | **Scientific limitation** | **High** | `src/iter_hxr.py:11–16`, `ITER_UPDATE.md:41, 109` | **Circular `R_B` validation:** Formula chosen on the 4 calibration cases; requires an independent X-ray spectrum from the professor's code (`ITER_UPDATE.md:109`) or full `h` (`L110`). |
| P2 | **Potential physics issue** | **High** | `src/iter_hxr.py:102–160` | **Factorized `3BN(a) * boosted_dipole`:** Ignores photon-energy dependence of angular emission; requires comparison against full 2BN/2BS or professor's forward code. |
| P3 | **Unresolved** | **High** | `ITER_UPDATE.md:107`, `scripts/iter_testcases.py:79` | **`Z_eff` vs. `Z_eff + 1` (e–e bremsstrahlung):** Unknown whether professor's code includes e–e bremsstrahlung; requires confirmation from professor. |
| P4 | **Scientific limitation** | **Medium** | `src/iter_hxr.py:49, 258, 282` | **Fixed `0.1 rad` pitch & `I_RE_A` using $\beta$ not $\beta\cos\theta$:** Biases yield and current when pitch is wide/energy-dependent. |
| P5 | **Unresolved** | **Medium** | `src/iter_hxr.py:66–72, 227` | **`D_det` normalization:** Requires `data/iter_hxr/detector_response.csv` to verify row sums and units. |
| P6 | **Unresolved** | **Medium** | `docs/ITER_REDF_RECONSTRUCTION.md`, §5 above | **Paper equation verification:** Requires `Patel_2023_Phys_Scr_98_085604.pdf` and Koch & Motz (1959). |
| P7 | **Confirmed implementation fact** | **Low** | `src/iter_hxr.py:109–126, 225` | **Kinematics, dipole normalization, & gyro-symmetry** are mathematically sound (with unguarded `T < 0` / `k <= 0` domain edge cases). |

---

## 10. Unresolved Questions and Required Evidence

All 9 unresolved physics questions listed in Section 5 of the Phase 5 scope map directly to `open_questions.md` (#5, #11–14, #17–18). No duplicate questions need to be appended; the existing `audit/evidence/open_questions.md` remains intact.

---

## 11. Final Assessment: What Can and Cannot Currently Be Claimed

- **Can be claimed:**
  1. `src/iter_hxr.py` implements a dimensionally consistent forward chain $y = D R_B f + \text{noise}$ (conditional on `D` being probability per deposited bin), a properly normalized `boosted_dipole` angular factor, and exact `[0, \pi]` gyro-symmetry.
  2. Within the codebase, `iter-redf-v2` aligns noise (`paper_noise=False`) and ML-EM smoothing (`l=100`) consistently across `iter_hxr.py` and `iter_ml_data.py`.
- **Cannot be claimed:**
  1. That `R_B` is independently physically validated on unseen REDFs or plasma conditions.
  2. That `3BN(a)` prefactors, `R_RE_M`, `l=100`, or Table 2–3 benchmarks match Patel et al. (2023) (PDF unavailable locally).
  3. That `detector_response.csv` satisfies required probability normalization (file missing locally).
  4. That absolute count rates in `scripts/iter_testcases.py` are exact without resolving e–e bremsstrahlung (`Z_eff` vs `Z_eff + 1`), pitch angle, flux-vs-density units, and `GmaC`.

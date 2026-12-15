# Phase 5: Reference Verification Addendum

## 1. Audit Metadata and Repository Baseline

- **Audit date:** 2026-12-14
- **Repository:** `D:\projects\DAU_projects\sem3\ml-assisted-re-distribution(Falak)\`
- **Branch / Commit:** `iter-redf-v2` at `af6da60b33e7ed816ab6e64938726a93875deff9` (`af6da60`)
- **Git status:** `M .gitignore` (user-added `paper/` ignore rule), `?? audit.zip`, `?? audit/`. No tracked source/doc files modified by audit.
- **Original Phase 5 report:** [`audit/reports/phase_5_physics_audit.md`](phase_5_physics_audit.md) (preserved unmodified).

---

## 2. Inventory of Files in `paper/` and Accessibility

| Filename | Type | Size (bytes) | Accessible? | Bibliographic Identity |
|---|---|---|---|---|
| `Reconstruction algorithm for the runaway electron energy distribution function of the ITER hard x-ray monitor.pdf` | `.pdf` | 2,402,520 | **Yes** (20 pp., full text + figures) | A. Patel et al., *Phys. Scr.* **98** (2023) 085604 |
| `paper_1.pdf` | `.pdf` | 661,484 | **Yes** (5 pp., full text + figures) | E. M. Khilkevitch et al., *Tech. Phys. Lett.* **39**(1) (2013) 63–67 |
| `paper_2.pdf` | `.pdf` | 2,369,031 | **Yes** (13 pp., full text + figures) | A. E. Shevelev et al., *Nucl. Fusion* **53** (2013) 123004 |
| `Purohit_2020_J._Inst._15_P08015.pdf` | `.pdf` | 1,626,869 | **Yes** (13 pp., full text + figures) | S. Purohit et al., *JINST* **15** (2020) P08015 |

*(Note: `Koch & Motz (1959)` and `Pandya et al. (2018)` [10] are cited but not present in `paper/`.)*

---

## 3. Relevance of Each Supplied Document

1. **Patel et al. (2023), *Phys. Scr.* 98 085604 (`Reconstruction algorithm...pdf`):** **Primary reference** for the ITER HXR monitor forward model (Eqs. 1–2), optical-coupling & `0.5 MeV` threshold detector response (§2), ML-EM reconstruction & `l=100` smoothing (§3, Eq. 6), `E_max` criterion (Eq. 7), REDF families (Eqs. 8–11), `I_RE` formula (§8), and benchmark Tables 1–4.
2. **Shevelev et al. (2013), *Nucl. Fusion* 53 123004 (`paper_2.pdf`):** **Secondary/foundational reference** for DeGaSum ML-EM (`l=5–10` for HXR, `10–20` for discrete gamma, p. 4), composite `h_tot = ∫ h_d h_e` formulation (Eq. 8, p. 7), and Monte Carlo error estimation.
3. **Khilkevitch et al. (2013), *Tech. Phys. Lett.* 39(1) (`paper_1.pdf`):** **Secondary reference** for DeGaSum ML-EM on gamma spectra (30% narrowed DRF, 3-point post-smoothing, p. 2) — primarily relevant to ADITYA-U/Eu-152, not ITER HXR.
4. **Purohit et al. (2020), *JINST* 15 P08015 (`Purohit_2020...pdf`):** **ADITYA-U diagnostic paper** (`LaBr3(Ce)`, 75 keV–3 MeV, Bi-Maxwellian fit); **not** used by the ITER HXR REDF pipeline.

---

## 4. Reference-Based Equation and Methodology Comparisons

| Topic | Paper and Page / Equation | Repository Implementation | Assessment | Confidence |
|---|---|---|---|---|
| **A. Koch & Motz `3BN(a)` & factorized `boosted_dipole`** | Patel et al. (2023) p. 4 Eq. (2) uses full DDCS $\frac{d^2\sigma_{ei}}{dE'' d\Omega}$, $\frac{d^2\sigma_{ee}}{dE'' d\Omega}$ (citing [3, 10]); `3BN(a)` & `boosted_dipole` not in `paper/` | `src/iter_hxr.py:102–160` (`sigma_3bna * boosted_dipole`) | **Not addressed by supplied references** (Koch & Motz 1959 and Pandya 2018 absent) | High |
| **A2. Photon-energy efficiencies $\eta_A(E'')$, $\eta_f(E'')$** | Patel et al. (2023) p. 4 Eq. (2) & Fig. 1 include energy-dependent $\eta_f(E'')$ (`~0.20–0.56`) and $\eta_A(E'')$ (`~0.37–0.58`) | `src/iter_hxr.py:14–15, 190–201` uses one scalar constant `C` (*"no fitted efficiency curve"*) | **Reference-verified discrepancy** | High |
| **B. Electron–electron bremsstrahlung** | Patel et al. (2023) p. 4 Eq. (2) explicitly includes $n_e \frac{d^2\sigma_{ee}}{dE'' d\Omega}$ alongside $\sum_i n_i \frac{d^2\sigma_{ei}}{dE'' d\Omega}$ | `scripts/iter_testcases.py:79` scales by `zeff * ne / (2.5 * 1e20)` | **Reference-verified discrepancy** (repo omits e–e term; whether `../testcases/` forward code needs `Zeff+1` remains **Still unresolved**) | High |
| **C. Detector response `D_det` normalization** | Patel et al. (2023) pp. 5–6, Fig. 6: ideal $\int D_{\text{det}} dE = 1$; with `0.05%` optical coupling & `0.5 MeV` cut-off, $\int D_{\text{det}} dE < 1$ | `src/iter_hxr.py:67, 227` interprets `D[j, m]` as probability per deposited bin | **Reference-verified agreement** *(conceptual convention; actual `detector_response.csv` still absent locally)* | High |
| **D. Geometry & parameters** | Patel et al. (2023) p. 4: $R_0 = 6.2\ \text{m}$, $a_0 = 2.0\ \text{m}$, $r_{\text{RE}} = 0.25\ \text{m}$, $90^\circ$ FOV w.r.t. $B_T$, `10 kA` beam | `src/iter_hxr.py:39–40, 129–133`; `tests/test_iter_hxr.py:108` | **Reference-verified agreement** | High |
| **D2. Reference $Z_{\text{eff}}$** | Patel et al. (2023) p. 4 uses $Z_{\text{eff}} = 2$ for sensitivity; p. 10 uses $Z_{\text{eff}} = 2.5$ for Eq. (11) | `scripts/iter_testcases.py:6–8, 44` uses `Zeff_ref = 2.5`, `ne_ref = 1e20` (per professor 2026-12-12) | **Potential discrepancy** (sensitivity study vs. avalanche $Z_{\text{eff}}$; professor's `2.5` overrides paper's `2`) | High |
| **E. Grid (`256` bins, `0.5–30 MeV`)** | Patel et al. (2023) p. 8: *"evenly split into 256 steps between 0.5 MeV and 30 MeV"* | `src/iter_ml_data.py:63`, `src/iter_hxr.py:205` | **Reference-verified agreement** | High |
| **E2. Smoothing period `l=100`** | Patel et al. (2023) p. 8, Fig. 10: `l = 100` (explicitly noted as non-universal); Shevelev et al. (2013) p. 4 uses `l=5–10` for HXR | `src/iter_hxr.py:286` (`smooth_every = 100`) | **Reference-verified agreement** with Patel et al. (2023) *(optimal only for their configuration)* | High |
| **E3. Smoothing kernel & initial guess $U^0$** | Patel et al. (2023) p. 8: *"moving-mean smoothening"* and $U^0 = F / \|R' F\|$ (Fig. 9) | `src/mlem.py:42–57` (`[1/4, 1/2, 1/4]` `smooth_121`); `L244–247` ($x_0 = H^\top y$ scaled to $\sum y$) | **Reference-verified discrepancy** | High |
| **E4. Noise simulation** | Patel et al. (2023) p. 9 §5: drops counts `< 1` and adds $\Delta F/F = 1/\sqrt{F}$ noise | `src/iter_hxr.py:291–304`: plain Poisson default (`paper_noise=False`), `< 1` drop behind `--paper-noise` | **Reference-verified discrepancy** (intentional `iter-redf-v2` fix) | High |
| **F. `E_max` criterion (Eq. 7) & `I_RE` (§8)** | Patel et al. (2023) p. 8 Eq. (7) (`< 0.1%` beam energy); p. 16 §8 ($I_{\text{RE}} = \int U \beta\,dE \cdot e c A_{\text{RE}}$, $r_{\text{RE}}=0.25\ \text{m}$, constant low-$E$ fill) | `src/iter_hxr.py:235–264` (`tail_fraction=1e-3`, `I_RE_A` with `beta_of`, `extrapolate_low_energy`) | **Reference-verified agreement** | High |
| **F2. REDF Eqs. (8–11) & Table 2–3** | Patel et al. (2023) p. 10 Eqs. (8–11) (`p_max=16.6` / `8 MeV` for Fig. 16D); p. 15 Tables 2–3 | `src/iter_ml_data.py:93–130`; `scripts/iter_reconstruct.py:51`; `tests/test_iter_hxr.py:103` | **Reference-verified agreement** on Eqs. (8–11) & Table 2–3 values *(supervisor D reaches 31.5 MeV vs paper's 9.32 MeV)* | High |

---

## 5. Comparison with Original Phase 5 Findings (P1–P7)

| Original Finding | Impact of `paper/` Review | Explanation |
|---|---|---|
| **P1 (Circular `R_B` validation)** | **Unchanged** | Patel et al. (2023) uses full DDCS + $\eta_A\eta_f$ (Eq. 2), not `3BN(a) * boosted_dipole` with scalar `C`; independent validation of `src/iter_hxr.py`'s `R_B` remains absent. |
| **P2 (Factorized `3BN(a) * boosted_dipole`)** | **Strengthened / Qualified** | Patel et al. (2023) Eq. (2) uses full DDCS $\frac{d^2\sigma}{dE''d\Omega}$ and energy-dependent $\eta_A(E'')\eta_f(E'')$, confirming the repo's factorized + scalar-`C` form is an empirical surrogate rather than the paper's forward model. |
| **P3 (`Z_eff` vs `Z_eff+1` e–e bremsstrahlung)** | **Strengthened (qualified)** | Patel et al. (2023) Eq. (2) **explicitly includes** $n_e \frac{d^2\sigma_{ee}}{dE'' d\Omega}$, proving the paper's forward model has an e–e term; whether the professor's `../testcases/` generator includes it remains unresolved. |
| **P4 (Fixed `0.1 rad` pitch & `I_RE_A` using $\beta$ not $\beta\cos\theta$)** | **Qualified** | Patel et al. (2023) §8 (p. 16) **itself** defines $I_{\text{RE}} = \int U(E')\beta(E')dE'\,ec A_{\text{RE}}$ without $\cos\theta$ and uses constant low-energy extrapolation; thus `iter_hxr.py` faithfully reproduces the paper's §8 approximation (though physically it still omits $\cos\theta$ for wide-pitch beams). |
| **P5 (`D_det` normalization)** | **Qualified** | Patel et al. (2023) pp. 5–6 confirms `D_det` is a deposition probability integrating to `< 1` above `0.5 MeV`; numerical verification of `data/iter_hxr/detector_response.csv` still awaits the file. |
| **P6 (Paper equation verification)** | **Partially resolved** | Patel et al. (2023) Eqs. (6–11), `R_RE_M=0.25`, `MAJOR_RADIUS_M=6.2`, `l=100`, and Tables 2–3 are now **reference-verified**; only Koch & Motz `3BN(a)` remains unverified against primary PDF. |
| **P7 (Kinematics & dipole math)** | **Unchanged** | Confirmed mathematically sound; software edge cases remain. |

---

## 6. New Findings & Qualifications

1. **Reference-verified discrepancy in `smooth_121` vs. moving-mean and $U^0$ (`src/mlem.py:42–57, 244–247` vs. Patel et al. 2023 p. 8):** The repo uses `[1/4, 1/2, 1/4]` smoothing and count-scaled $H^\top y$ initialization rather than the paper's moving-mean smoothing and $F / \|R' F\|$.
2. **Reference-verified omission of $\eta_A(E'')\eta_f(E'')$ (`src/iter_hxr.py:14–15` vs. Patel et al. 2023 Fig. 1, Eq. 2):** Patel et al. (2023) includes energy-dependent SS-316L transmission and crystal absorption, which vary over `0.5–30 MeV` (especially below `5 MeV`), whereas `iter_hxr.py` uses a single scalar `C`. *(My own physical interpretation: this likely contributes to the residual `~3.3%` error at low photon energy noted in `iter_hxr.py:17`.)*

---

## 7. Questions Remaining Unresolved

1. Exact verification of `sigma_3bna` against **Koch & Motz (1959)** (not in `paper/`).
2. Numerical normalization of `data/iter_hxr/detector_response.csv` (file still missing locally).
3. Whether the professor's `../testcases/` forward code includes e–e bremsstrahlung (`Zeff` vs `Zeff+1`), pitch angle, flux-vs-density units, and `GmaC` (`ITER_UPDATE.md:107–111`).
4. Independent check of `R_B` on an unseen REDF spectrum from the professor's code (`ITER_UPDATE.md:109`).

---

## 8. Final Assessment of Scientific Justification

Access to the four PDFs in `paper/` **substantially strengthens** the traceability of `src/iter_hxr.py` and `src/iter_ml_data.py` to Patel et al. (2023): the `256`-bin `0.5–30 MeV` grid, `D_det` thresholded probability convention, `l=100` smoothing period, `E_max` Eq. (7) criterion, `I_RE` §8 formula, REDF Eqs. (8–11), and Table 2–3 benchmark values are all **reference-verified**. At the same time, the papers confirm that `src/iter_hxr.py`'s factorized `3BN(a) * boosted_dipole` + scalar `C` is an **empirical surrogate** for Patel et al.'s full DDCS + $\eta_A(E'')\eta_f(E'')$ + e–e bremsstrahlung model, leaving independent `R_B` validation and `Z_eff` scaling as the primary open scientific gaps.

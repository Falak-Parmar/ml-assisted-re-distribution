# Forward Model Code Audit — `src/iter_hxr.py`

**Audit date:** 2026-12-14  
**Branch / Commit:** `iter-redf-v2` (`af6da60b33e7ed816ab6e64938726a93875deff9`)  
**Target file:** [`src/iter_hxr.py`](../../src/iter_hxr.py) (333 lines)  
**Mode:** Read-only code audit (no code edits, no training, no package installs)

---

## 1. Executive Summary & Epistemic Boundaries

- **What the code does:** `src/iter_hxr.py` implements the forward model $y = D \cdot R_B \cdot f + \text{noise}$ and classical ML-EM inversion for the ITER hard X-ray (HXR) monitor on a `256`-bin photon/deposited-energy grid (`0.5–30 MeV`). Because the transport operator $R_B$ was not supplied, `src/iter_hxr.py` reconstructs $R_B$ analytically using Koch & Motz 3BN(a) bremsstrahlung multiplied by a gyro- and pitch-averaged Lorentz-boosted dipole angular factor and a single empirical calibration constant $C$.
- **What the documentation claims:** `ITER_UPDATE.md` (L18–19, L28–31, L39–48) and `src/iter_hxr.py` (L11–17) state that this rebuilt $R_B$ reproduces the professor's four reference spectra (`Bump`, `Mono`, `Gauss`, `Avalanche`) to within `0.1%–2.5%` (up to `3.3%` on thin-target spectra with held-out $C$), and that ML-EM (`smooth_every=100`, plain Poisson noise, `0.50 MeV` blind bin excluded) meets ITER requirements across `1e4–1e6` counts.
- **What the papers establish (cannot be independently verified locally):** `notes/papers/Patel_2023_Phys_Scr_98_085604.pdf` and `papers/` are **absent** from the local repository (`Test-Path` → `False`). Therefore, claims citing Patel et al. (2023) (geometry `R_RE_M=0.25`, `MAJOR_RADIUS_M=6.2`, `l=100` smoothing, Table 2–3 benchmarks, Eq. 7 $E_{\max}$ criterion, low-energy extrapolation rule) and Koch & Motz (1959) `3BN(a)` cannot be verified against primary PDFs locally.
- **What remains unverified:**
  - All numerical checks against `data/iter_hxr/` (`detector_response.csv` and the four case folders) because `data/iter_hxr/` is git-ignored and absent locally.
  - Whether $R_B$ matches independent forward codes on unseen REDFs (as noted in `src/iter_hxr.py:15–16` and `ITER_UPDATE.md:41,109–110`).
  - Whether `detector_response.csv` is row-normalized (probability per deposited bin) vs. density per MeV.

---

## 2. Plain-Language Explanation

1. **Inputs:** The code expects a `256×256` detector response matrix $D$ (`detector_response.csv`) mapping incident photon energy $k$ to deposited energy channel $m$, plus four supervisor test cases (`bump`, `Mono`, `Gauss`, `ava`) used to calibrate a single overall scale constant $C$.
2. **Bremsstrahlung transport ($R_B$):** For an electron of kinetic energy $T$ and pitch angle $\theta$ gyrating around $\mathbf{B}$ with a line of sight perpendicular to $\mathbf{B}$, the code computes:
   - electron speed $\beta(T) = v/c$,
   - angle-integrated bremsstrahlung cross-section $S_{\text{3BN(a)}}(T, k)$,
   - gyro-averaged relativistic dipole emission factor $\langle A(\beta, \cos\psi) \rangle_\phi$ toward $90^\circ$, weighted by the pitch distribution $p(\theta \mid T)$.
3. **Bin-averaging & detector folding ($H = D \cdot R_B$):** Because sensitivity rises sharply above the `0.5 MeV` threshold, `forward_operator` averages the kernel over `n_sub = 20` sub-points inside each electron energy bin, multiplies by $C \cdot \Delta k$, and multiplies by $D$ to obtain $H[m, i]$ (`counts s^-1` in deposited channel $m$ per `m^-3` of runaway electrons in bin $i$).
4. **Noise & inversion:** `simulate_counts` scales expected rates to `total_counts` and draws plain Poisson counts (with an optional `--paper-noise` mode that zeroes bins with `< 1` expected count). `reconstruct_redf` drops blind low-energy electron bins where $H$ has zero column sum, runs Shepp–Vardi ML-EM (`src/mlem.py:run_mlem`) for `2000` iterations with `[1/4, 1/2, 1/4]` smoothing every `100` iterations, and fills blind low-energy bins with the lowest visible bin's density.

---

## 3. Mathematical Formulation Implemented in Code

### 3.1 Relativistic Kinematics & Cross-Section (`src/iter_hxr.py:102–126`)
With $m_e c^2 = \text{ME\_MEV} = 0.51099895\ \text{MeV}$ (`L33`), $\gamma = E_0 = 1 + T / m_e c^2$ (`L108`), $\tilde{k} = k / m_e c^2$ (`L109`), $E = E_0 - \tilde{k}$ (`L111`), and $r = E / E_0$ (`L112`):
$$\beta(T) = \sqrt{1 - \frac{1}{\gamma^2}} \qquad (\text{L125–126})$$
$$S_{\text{3BN(a)}}(T, k) = \begin{cases} \max\left\{0,\ \frac{4}{\tilde{k}}\left(1 + r^2 - \frac{2}{3}r\right)\left[\ln\left(\frac{2 E_0 E}{\tilde{k}}\right) - \frac{1}{2}\right]\right\}, & k < T \\ 0, & k \ge T \end{cases} \qquad (\text{L102–114})$$

### 3.2 Gyro-Averaged Boosted Dipole & Kernel (`src/iter_hxr.py:117–160`)
For a line of sight perpendicular to $\mathbf{B}$, pitch angle $\theta$, and gyro-phase $\phi$, $\cos\psi = \sin\theta \cos\phi$ (`L133`). With Doppler factor $\delta = 1 - \beta \cos\psi$ (`L120`) and rest-frame angle $\cos\psi' = (\cos\psi - \beta)/\delta$ (`L121`):
$$A(\beta, \cos\psi) = \frac{3}{16\pi}\left(1 + \cos^2\psi'\right)\frac{1 - \beta^2}{\delta^2} \qquad (\text{L122})$$
Gyro-averaging uses `n_phi = 96` midpoint nodes on $\phi \in [0, \pi]$ (`L135–140`), exploiting symmetry of $\cos\phi$ over $[0, 2\pi]$. Given normalized pitch weights $w_{i,p}$ (`L157–159`):
$$\langle A \rangle_i = \frac{\sum_p w_{i,p} \left(\frac{1}{n_\phi}\sum_{q=1}^{n_\phi} A(\beta_i, \sin\theta_p \cos\phi_q)\right)}{\sum_p w_{i,p}}, \qquad K_{i,j} = \beta(T_i)\,\langle A \rangle_i\, S_{\text{3BN(a)}}(T_i, k_j) \qquad (\text{L159–160})$$

### 3.3 Calibration Constant $C$ (`src/iter_hxr.py:190–201`)
For each reference case $c$ with $u_c(E)$ (`m^-3 MeV^-1`) and $\Delta E = \nabla E$ (`L198`), let $M_c(k) = (u_c \cdot \Delta E)^\top K_c$. Over bins where $M_c > 0$ and $\text{thin}_c(k) > 10^{-8} \max(\text{thin}_c)$ (`L199`):
$$C = \exp\!\left(\frac{1}{N_{\text{cases}}}\sum_{c=1}^{N_{\text{cases}}} \text{mean}_{k \in \text{good}_c}\left[\ln\frac{\text{thin}_c(k)}{M_c(k)}\right]\right) \qquad (\text{L196–201})$$

### 3.4 Forward Operator $H = D \cdot R_B$ (`src/iter_hxr.py:204–228`)
For each reconstruction energy bin center $T_i$ with width $\Delta T_i = (\nabla T)_i$ (`L224`), `n_sub = 20` midpoint offsets $f_s = (s + 0.5)/n_{\text{sub}} - 0.5$ (`L223`):
$$\bar{K}_{i,j} = \frac{1}{n_{\text{sub}}} \sum_{s=0}^{n_{\text{sub}}-1} K(T_i + f_s \Delta T_i, k_j) \qquad (\text{L225})$$
$$P_{i,j} = C\,\bar{K}_{i,j}\,\Delta k_j, \qquad H = (P \cdot D)^\top \in \mathbb{R}^{n_m \times n_T} \qquad (\text{L226–227})$$
Forward projection for RE density per bin $n_i$ (`m^-3`) and live time $t_{\text{live}}$ (`s`) is $y = t_{\text{live}}\, H n$ (`L331`).

### 3.5 REDF Metrics (`src/iter_hxr.py:245–264`)
For $n_i = \max(0, \text{density\_per\_bin}_i)$:
$$n_{\text{RE}} = \sum_i n_i, \qquad E_{\text{beam}} = \sum_i n_i E_i, \qquad I_{\text{RE}} = e\, c\, (\pi R_{\text{RE}}^2) \sum_i n_i \beta(E_i) \qquad (\text{L252–264})$$
$E_{\text{RE}}^{\max}$ is the largest $E_i$ such that $\sum_{r \ge i} n_r E_r / E_{\text{beam}} \ge 10^{-3}$ (`L255–257`).

---

## 4. Public API, Constants & Function-by-Function Execution Flow

### Constants (`src/iter_hxr.py:30–50`)
- `REPO`, `DATA_DIR` (`REPO / "data" / "iter_hxr"`), `ME_MEV = 0.51099895`, `E_CHARGE = 1.602176634e-19`, `C_LIGHT = 2.99792458e8`, `MEV_TO_J = 1.602176634e-13` *(unused)*, `R_RE_M = 0.25`, `MAJOR_RADIUS_M = 6.2` *(unused)*, `CASES`, `DEFAULT_PITCH_RAD = 0.1`.

### Classes & Functions

| Symbol | Lines | Inputs → Outputs | Role & Callers |
|---|---|---|---|
| `ITERCase` | 52–63 | Dataclass | Holds `e_re`, `u`, `theta`, `dens2d`, `n_re`, `k`, `thin`, `meas_per_mev`, `meas_per_bin` |
| `TransportModel` | 184–187 | Dataclass | Holds photon grid `k` and scalar `constant` $C$ |
| `ITERReconConfig` | 272–288 | Dataclass | `n_iter=2000`, `smooth_every=100`, `pitch_rad=0.1`, `e_floor_mev=0.05` |
| `load_detector_response` | 66–72 | `data_dir` → `(k_rows, d)` | Loads `detector_response.csv`; checks `k_cols ≈ k_rows` |
| `load_case` | 75–94 | `name, data_dir` → `ITERCase` | Loads 3 CSVs + `hxr_forward_REDF_2D.npz`; checks `thin[:,0] ≈ meas[:,0]` |
| `sigma_3bna` | 102–114 | `(t_mev, k_mev)` → `ndarray` | Koch & Motz 3BN(a) up to constant factor |
| `boosted_dipole` | 117–122 | `(beta, cos_psi)` → `ndarray` | Relativistically boosted dipole angular PDF |
| `beta_of` | 125–126 | `t_mev` → `ndarray` | Relativistic $\beta = v/c$ |
| `angular_factor` | 129–140 | `(t, pitches, n_phi=96)` → `(n_t, n_p)` | Gyro-averaged emission at $90^\circ$ to $\mathbf{B}$ |
| `gyro_kernel` | 143–160 | `(t, k, pitches, weights, n_phi)` → `(n_t, n_k)` | $\beta \cdot \langle A \rangle \cdot S_{\text{3BN(a)}}$ |
| `case_kernel` | 163–176 | `(case, t=None)` → `(n_t, n_k)` | Uses `case.dens2d` conditional pitch weights $p(\theta \mid E)$ |
| `calibrate_constant` | 190–201 | `(cases, significance=1e-8)` → `TransportModel` | Fits global $C$ by geometric mean of `thin / model` |
| `forward_operator` | 204–228 | `(t_rec, transport, detector, ...)` → `H (m, T)` | Sub-bin averages `kernel_fn` (`n_sub=20`) and folds with `D` |
| `extrapolate_low_energy` | 235–242 | `(e, density_per_bin, e_floor)` → `(e2, n2)` | Prepends lowest-bin density down to `e_floor` |
| `redf_metrics` | 245–264 | `(e, density_per_bin, tail_fraction)` → `dict` | Computes `E_max_MeV`, `n_RE_m3`, `beam_energy_MeV_m3`, `I_RE_A` |
| `simulate_counts` | 291–304 | `(rate_per_bin, total_counts, rng, paper_recipe)` → `ndarray` | Scales rates and samples Poisson counts |
| `reconstruct_redf` | 307–333 | `(counts, h, t_rec, live_time_s, config)` → `(x, MLEMResult)` | Drops blind low-energy bins (`h.sum(axis=0) == 0`), calls `src.mlem.run_mlem` |

**Callers in repo:** `scripts/iter_validate_rb.py`, `scripts/iter_reconstruct.py`, `scripts/iter_testcases.py`, `scripts/iter_train_ml.py`, `scripts/iter_eval_ml.py`, `scripts/iter_calibrate_uncertainty.py`, `src/iter_ml_data.py`, `tests/test_iter_hxr.py`.

---

## 5. Variables, Dimensions & Units

| Variable | Symbol / Location | Shape | Units | Notes |
|---|---|---|---|---|
| `e_re`, `t_rec` | $T$ (`L55`, `L205`) | `(n_T,)` | `MeV` | Electron kinetic energy bin centers |
| `u` | $u(E)$ (`L56`) | `(n_T,)` | `m^-3 MeV^-1` | 1D pitch-integrated REDF |
| `dens2d` | `L58` | `(n_T, n_theta)` | `m^-3` | RE density per `(energy, pitch)` bin |
| `k` | $k$ (`L60`, `L69`) | `(256,)` | `MeV` | Photon / deposited energy bin centers (`0.5–30 MeV`) |
| `detector` | $D$ (`L69`, `L207`) | `(256, 256)` | dimensionless | `D[j, m]` = prob. photon in bin `j` deposits in bin `m` |
| `thin` | `L61` | `(256,)` | `photons s^-1 MeV^-1` | Thin-target photon spectrum entering detector |
| `meas_per_bin` | `L63` | `(256,)` | `counts s^-1` | Measured count rate per deposited bin |
| `K` (`gyro_kernel`) | `L160` | `(n_T, 256)` | dimensionless (relative) | Unscaled $\beta \langle A \rangle S_{\text{3BN(a)}}$ |
| `transport.constant` | $C$ (`L187`) | scalar | `photons s^-1 MeV^-1 m^3` *(per unit K)* | Calibrated on supervisor cases (`≈ 4.08e-10`) |
| `H` (`forward_operator`) | $H$ (`L213`, `L227`) | `(256, n_T)` | `counts s^-1 m^3` *(counts/s per `m^-3` REs)* | `H @ n` gives `counts s^-1` per deposited bin |
| `I_RE_A` | `L258` | scalar | `A` (Amperes) | `E_CHARGE * C_LIGHT * sum(n*beta) * pi * R_RE_M^2` |

---

## 6. Assumptions, Approximations & Recent `iter-redf-v2` Changes

1. **Empirical `R_B` identification (`L11–16`):** `R_B` is not derived from first-principles detector solid angle, chord length, shield transmission, or $Z_{\text{eff}} n_e$ directly; instead, `3BN(a) * boosted_dipole` was selected on the 4 supervisor cases and scaled by a single empirical constant $C$.
2. **Assumed fixed pitch in reconstruction (`L49, L282`):** `reconstruct_redf` uses `DEFAULT_PITCH_RAD = 0.1` rad, ignoring energy–pitch correlation (e.g., avalanche has mean pitch `0.51 rad` at `0.5 MeV` vs `0.10 rad` at `30 MeV`, `L166–167`).
3. **Bin-averaging of `R_B` (`L215–225`):** Averages over `n_sub = 20` uniform sub-points per bin using `np.gradient(t_rec)` as bin width; addresses steep threshold turn-on near `0.5 MeV`.
4. **2D avalanche pitch retention (`L163–176`):** `case_kernel` computes conditional pitch weights $p(\theta \mid E)$ per energy row rather than collapsing pitch independently of energy.
5. **Blind `0.50 MeV` bin exclusion (`L319–333`):** `reconstruct_redf` slices `h[:, first:]` (`visible = h.sum(axis=0) > 0`) so zero-sensitivity low-energy bins are excluded from ML-EM + smoothing and instead filled with `res.x[0]`.
6. **Professor's reference plasma (`ITER_UPDATE.md:30`, `scripts/iter_testcases.py:6–8`):** Reference plasma for $C$ is documented as $Z_{\text{eff}} = 2.5, n_e = 10^{20}\ \text{m}^{-3}$, but `src/iter_hxr.py` itself contains **no** $Z_{\text{eff}}$ or $n_e$ constants—those live only in `scripts/iter_testcases.py`.
7. **Instrument-dependent vs. physics-dependent:**
   - **Physics-dependent:** `sigma_3bna`, `boosted_dipole`, `beta_of`, `redf_metrics` (except `R_RE_M`), Poisson statistics.
   - **Instrument/setup-dependent:** `detector_response.csv` (`256×256`, `0.5–30 MeV`, `0.5 MeV` threshold), $90^\circ$ perpendicular line of sight, `R_RE_M = 0.25 m`, `DEFAULT_PITCH_RAD = 0.1`, calibrated $C$ (embeds $A_{\text{det}} \Omega L_{\text{chord}} n_e Z_{\text{eff}}$), and `ITERReconConfig`.

---

## 7. Audit Findings (Classified)

### Verified Implementation Details
1. **Relativistic dipole normalization & Jacobian (`src/iter_hxr.py:117–122`):** `boosted_dipole` correctly transforms $(1 + \cos^2\psi') \cdot 3/(16\pi)$ with $(1 - \beta^2)/(1 - \beta\cos\psi)^2$ and integrates to $1$ over $4\pi$ (tested in `tests/test_iter_hxr.py:14–18`).
2. **Gyro-phase symmetry (`src/iter_hxr.py:135–140`):** Sampling `n_phi = 96` midpoints on $[0, \pi]$ is exact for $\cos\psi = \sin\theta \cos\phi$ due to $\cos(2\pi - \phi) = \cos\phi$.
3. **Current $I_{\text{RE}}$ dimensional consistency (`src/iter_hxr.py:258`):** `[C] * [m/s] * [m^-3] * [m^2] = C/s = A`.
4. **Blind low-energy bin exclusion (`src/iter_hxr.py:326–333`):** Excluding `h[:, :first]` prevents `smooth_121` from draining the first sensitive bin into permanently zeroed blind bins.

### Potential Issues Requiring Investigation
1. **Unchecked negative electron energy in `forward_operator` (`src/iter_hxr.py:224–225`, `L125–126`):** `t_rec + f * width` evaluates down to `t_rec[0] - 0.475 * width[0]`. If a caller passes a grid where `t_rec[0] < 0.5 * width[0]` (e.g., `t_rec = [0.05, 0.25, ...]`), `t` becomes negative, causing `beta_of` (`L126`) to compute `sqrt(< 0) -> NaN`.
2. **Division-by-zero / `NaN` in `sigma_3bna` for $k \le 0$ (`src/iter_hxr.py:109–114`):** `val = 4 / k * ...` is evaluated before `np.where(ok, ...)`; if `k_mev <= 0`, `k <= 0` causes divide-by-zero / `log(<=0)` warnings or `NaN` (and if `k_mev <= 0 < t_mev`, `ok` is `True`).
3. **Zero-division in `redf_metrics` and `simulate_counts` on zero spectra (`src/iter_hxr.py:254–255, L301`):** For an all-zero spectrum (such as `NO_RE`), `redf_metrics` divides by `total = 0` (`NaN` in `tail`) and `simulate_counts` divides by `sum(rate_per_bin) = 0` (`NaN` passed to `rng.poisson` raises `ValueError`).
4. **Unchecked detector response normalization & grid compatibility (`src/iter_hxr.py:66–72, 201, 227`):** `load_detector_response` does not verify non-negativity, finite values, or row sums of `D`. `calibrate_constant` sets `TransportModel(k=cases[0].k, ...)` without checking that all `cases` share the same `k` grid.
5. **`np.gradient` at boundaries & `extrapolate_low_energy` uniform-grid assumption (`src/iter_hxr.py:198, 224, 226, 237`):** `np.gradient` uses first-order one-sided differences at endpoints (exact only for uniform grids); `extrapolate_low_energy` assumes uniform spacing `e[1] - e[0]`.
6. **Unused constants (`src/iter_hxr.py:36, 40`):** `MEV_TO_J` and `MAJOR_RADIUS_M` are defined at module level but never referenced in `src/iter_hxr.py`.

### Unresolved Questions
1. **Paper verification:** Cannot verify `3BN(a)` prefactors, `R_RE_M=0.25`, `l=100`, or Table 2–3 numbers without `Patel_2023_Phys_Scr_98_085604.pdf`.
2. **Supervisor data & `D` normalization:** Cannot verify `detector_response.csv` row sums, units, or `test_rebuilt_rb_reproduces_every_case_with_held_out_constant` until `data/iter_hxr/` is supplied.
3. **Independent `R_B` validation:** `R_B` is fitted on the same 4 cases used for validation; independent verification against the professor's forward code on a new case (or receiving the full $h$) remains open.

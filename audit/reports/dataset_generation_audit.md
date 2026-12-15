# Dataset Generation Code Audit — `src/iter_ml_data.py`

**Audit date:** 2026-12-14  
**Branch / Commit:** `iter-redf-v2` (`af6da60b33e7ed816ab6e64938726a93875deff9`)  
**Primary target:** [`src/iter_ml_data.py`](../../src/iter_ml_data.py) (217 lines)  
**Callers / tests inspected:** [`scripts/iter_make_dataset.py`](../../scripts/iter_make_dataset.py), [`scripts/iter_train_ml.py`](../../scripts/iter_train_ml.py) (L25–65), [`scripts/iter_eval_ml.py`](../../scripts/iter_eval_ml.py) (L80–120), [`scripts/iter_calibrate_uncertainty.py`](../../scripts/iter_calibrate_uncertainty.py) (L50–90), [`tests/test_iter_ml.py`](../../tests/test_iter_ml.py)  
**Mode:** Read-only code audit (no neural-network architecture audit, no code edits, no training)

---

## 1. Executive Summary

- **Implementation fact:** `src/iter_ml_data.py` generates synthetic `(y, x_shape, metrics, ...)` datasets for the ITER HXR monitor by sampling from **three analytical REDF families** (`bump`, `gaussian`, `avalanche`), applying the rebuilt bremsstrahlung operator $R_B$ (`src/iter_hxr.py:gyro_kernel`) with a smooth random log-efficiency perturbation (`eta_jitter=0.05`), folding with the supervisor's detector response $D_{\text{det}}$, scaling to a log-uniform total count in `[1e3, 1e6]`, and drawing **plain Poisson** counts (`paper_noise=False` as of `af6da60`).
- **Scientific judgment:** The `train` (`40,000`), `val` (`4,000`), and `test` (`4,000`) splits are independent identically distributed (IID) draws from the **exact same** generator and forward operator. Consequently, test-set performance measures generalization to unseen random parameters from those 3 families under the assumed $R_B \cdot (1 + \delta\eta) \cdot D_{\text{det}}$ model—it **cannot** independently validate physical generalization to real tokamak plasmas or unseen REDF shapes.
- **Confirmed coverage gap:** None of the three generator families covers the sharp `2.5 MeV` cut-off / low-energy-dominated shape of the professor's nine 2026-12-08 test cases (`ITER_UPDATE.md:68–70, 100`), nor does the generator produce zero-RE (`NO_RE`) spectra.

---

## 2. Dataset-Generation Execution Flow

1. **Initialization (`scripts/iter_make_dataset.py:23–24`, `src/iter_ml_data.py:57–65`):**
   - `ForwardModel()` loads `k, det` (`256×256`, `0.5–30 MeV`) via `load_detector_response()` (`L58`) and all 4 supervisor cases (`CASES`) via `load_case()` (`L59`), calibrating a single global constant `self.transport = calibrate_constant(cases)` (`L60`).
   - Precomputes `self.kernels` of shape `(32, 350, 256)` by calling `gyro_kernel(E_FINE, self.k, [th])` for each of the 32 nodes in `PITCH_GRID` (`L62`), where `E_FINE = 0.1..35.0 MeV` in `0.1 MeV` steps (`L40`).
   - Sets target grid `self.t_rec = self.k.copy()` (`256` bins, `0.5–30 MeV`) and bin edges `self.rec_edges` (`L63–65`).
2. **Per-sample generation (`sample_one`, `src/iter_ml_data.py:165–195`):**
   - Selects `family` uniformly (`family_probs = (1/3, 1/3, 1/3)`, `L50, L166`).
   - Samples `dens2d` on `(E_FINE, PITCH_GRID)`:
     - `avalanche`: 2D energy–pitch distribution (`L167–169`).
     - `bump` / `gaussian`: 1D energy distribution × linear pitch interpolation weights on `PITCH_GRID` (`L170–173`).
   - Normalizes `dens2d /= dens2d.sum()` (`n_RE = 1` total on `E_FINE`, `L174`) and projects to `density_fine = dens2d.sum(axis=1)` (`L175`).
   - Computes `rate = fm.measured_rate(dens2d, smooth_eta_perturbation(fm.k, cfg.eta_jitter, rng))` (`L177`).
   - Draws `n_counts ~ LogUniform(1e3, 1e6)` (`L178`), scales `lam = rate * n_counts / rate.sum()` (`L179`), optionally zeroes `lam < 1.0` if `cfg.paper_noise` (`L180–181`), and draws `y = rng.poisson(lam).astype(np.float32)` (`L182`).
   - Rebins `density_fine` from `E_FINE` (`0.1–35 MeV`) to `t_rec` (`0.5–30 MeV`) via cumulative linear interpolation (`rebin_to_rec`, `L81–85, L184`).
   - Computes normalized target `x_shape = target / target.sum()` (`L188`), `frac_in_range = target.sum()` (`L189`), `live_time = n_counts / rate.sum()` (`L187`), and `target_metrics(fm, density_fine)` (`L159–162, L194`).
3. **Split generation & storage (`scripts/iter_make_dataset.py:18, 26–30`, `src/iter_ml_data.py:198–217`):**
   - Calls `generate(fm, n, seed, cfg)` for `train` (`40,000`, seed `1`), `val` (`4,000`, seed `2`), and `test` (`4,000`, seed `3`), saving compressed `.npz` archives to `data/processed/iter_ml/{train,val,test}.npz`.

---

## 3. Mathematical Definitions of REDF Families

All families are evaluated on `E_FINE` ($E \in [0.1, 35.0]\ \text{MeV}$, $\Delta E = 0.1\ \text{MeV}$, `L40`).

### 3.1 `redf_bump` (`src/iter_ml_data.py:93–104`, Patel et al. 2023 Eq. 8 family)
$$u(E) = \begin{cases} \exp(-E / T_{\text{bulk}}), & E < E_{\text{switch}} \\ R \exp\!\left(-\dfrac{(E - E_{\text{bump}})^2}{2 w_{\text{bump}}^2}\right), & E \ge E_{\text{switch}} \end{cases}$$

### 3.2 `redf_gaussian` (`src/iter_ml_data.py:107–110`, Patel et al. 2023 Eqs. 9–10 family)
$$u(E) = \exp\!\left(-\frac{(E - E_0)^2}{2 \sigma^2}\right)$$

### 3.3 `redf_avalanche_2d` (`src/iter_ml_data.py:113–130`, Patel et al. 2023 Eq. 11 family)
With dimensionless momentum $p = \sqrt{(1 + E/m_e c^2)^2 - 1}$, $\gamma = 1 + E/m_e c^2$, $p_{\parallel} = p \cos\theta$, $p_{\perp} = p \sin\theta$, and $p_{\max} = \sqrt{(1 + E_{\max}/m_e c^2)^2 - 1}$ (`L119–126`):
$$f(p_\parallel, p_\perp) = \frac{1}{p_\parallel} \exp\!\left(-\frac{p_\parallel}{\text{slope}} - \frac{\hat{e}\, p_\perp^2}{2 p_\parallel}\right) \frac{1}{\exp((p - p_{\max})/s_p) + 1} \qquad (\text{L128})$$
Converted to density per `(E_FINE bin, PITCH_GRID node)` via the cylindrical-to-spherical Jacobian (`L129`):
$$\text{dens2d}[i, g] = f \cdot 2\pi p^2 \sin\theta \cdot \frac{\gamma}{p\, m_e c^2} \cdot 0.1 \cdot (\nabla\theta)_g$$

---

## 4. Sampling Distributions & Parameter Ranges

| Quantity | Distribution / Range | Code Location |
|---|---|---|
| `family` | Categorical `(1/3, 1/3, 1/3)` over `("bump", "gaussian", "avalanche")` | `L50, L166` |
| `bump`: `t_bulk` | `Uniform(0.5, 3.0)` MeV | `L94` |
| `bump`: `e_switch` | `Uniform(3.0, 12.0)` MeV | `L95` |
| `bump`: `e_bump` | `e_switch + Uniform(0.5, 8.0)` MeV (`3.5–20.0` MeV) | `L96` |
| `bump`: `w_bump` | `Uniform(0.5, 3.0)` MeV | `L97` |
| `bump`: `ratio` | `LogUniform(0.05, 5.0)` | `L98` |
| `gaussian`: `e0` | `Uniform(1.0, 25.0)` MeV | `L108` |
| `gaussian`: `sigma` | `LogUniform(0.3, 4.0)` MeV | `L109` |
| `avalanche`: `e_hat` | `LogUniform(1.0, 20.0)` | `L135` |
| `avalanche`: `slope` | `Uniform(10.0, 60.0)` ($m_e c$) | `L136` |
| `avalanche`: `e_max` | `Uniform(5.0, 35.0)` MeV | `L137` |
| `avalanche`: `s_p` | `Uniform(0.5, 3.0)` ($m_e c$) | `L138` |
| 1D `pitch` (`bump`, `gaussian`) | `Uniform(0.05, 0.25)` rad | `L48, L172` |
| `eta_scale` (efficiency jitter) | $\exp\!\left(\sum_{m=1}^4 a_m \exp\!\left(-\frac{(\ln k - c_m)^2}{2 w^2}\right)\right)$, $a_m \sim \mathcal{N}(0, 0.05^2)$ | `L49, L148–156` |
| `n_counts` | `LogUniform(1e3, 1e6)` | `L47, L178` |
| Measurement noise | `rng.poisson(lam)` in every bin (`paper_noise=False`) | `L51, L180–182` |

---

## 5. Forward-Model, Noise & Normalization Analysis

- **Use of `R_B` and `D` (`L58–80`):** `ForwardModel` uses `gyro_kernel(E_FINE, k, [th])` × `transport.constant` × `eta_scale` × `dk` @ `det`. Note that `ForwardModel` evaluates `gyro_kernel` at the `0.1 MeV` bin centers of `E_FINE` rather than using `forward_operator`'s `n_sub=20` sub-bin averaging (`src/iter_hxr.py:223–225`).
- **Noise (`L51, L179–182`):** Plain Poisson in every bin (`paper_noise=False`). The old `lam < 1.0 -> 0` truncation is disabled by default, aligning dataset generation with `iter-redf-v2` ML-EM (`ITER_UPDATE.md:31`).
- **Normalizations (`L174, L187–189`):**
  - `dens2d` is normalized to sum to `1` on `E_FINE` (`0.1–35 MeV`).
  - `x_shape` is normalized to sum to `1` **within `0.5–30 MeV`** (`target / target.sum()`), while `frac_in_range` stores `target.sum()`.
  - `live_time = n_counts / rate.sum()` converts unit-`n_RE` count rates into expected counts (`n_counts`).

---

## 6. Train / Validation / Test Split Strategy & Data Leakage Assessment

| Aspect | Verified Behavior | File:Line |
|---|---|---|
| Split sizes & seeds | `train`: 40,000 (seed `1`); `val`: 4,000 (seed `2`); `test`: 4,000 (seed `3`) | `scripts/iter_make_dataset.py:18` |
| Split independence | Independent `np.random.default_rng(seed)` streams; continuous parameters make exact duplicates ~zero probability | `src/iter_ml_data.py:199` |
| Distribution shift across splits | **None.** All three splits use identical `GeneratorConfig` and `ForwardModel` | `scripts/iter_make_dataset.py:23–28` |
| Normalizer / conformal leakage | `InputNormalizer.fit` uses `tr["y"]` only; `fit_conformal` uses `va` only (`N_VAL=1500`) and tests on `te` (`N_TEST=2000`) | `scripts/iter_train_ml.py:40`, `scripts/iter_calibrate_uncertainty.py:60–75` |
| Supervisor case constant $C$ | `ForwardModel` calibrates `C` on all 4 `CASES` (`L59–60`); `iter_train_ml.py:31` does the same for nominal `H` | `src/iter_ml_data.py:59–60`, `scripts/iter_train_ml.py:31` |

**Scientific judgment on leakage & circularity:**
- There is **no** train/val/test split leakage.
- However, there is **structural circularity** between the generator and the forward model: synthetic `test.npz` uses the exact same rebuilt $R_B$ (up to `±5%` smooth `eta_jitter`) and the same 3 analytical REDF families as `train.npz`. Therefore, synthetic `test.npz` metrics **cannot** validate $R_B$ physics or out-of-family generalization.

---

## 7. Physical Coverage & Generalization Limitations

1. **Does not cover the professor's 2026-12-08 test cases:** `ITER_UPDATE.md:68–70, 100` describes 9 RE distributions (`1 eV–2.5 MeV`) ending sharply at `2.5 MeV` with most electrons at low energy. In `src/iter_ml_data.py`, `bump` has `e_switch >= 3.0 MeV` (`L95`), `avalanche` has `e_max >= 5.0 MeV` (`L137`), and `gaussian` is symmetric (`L110`)—none produces a sharp `2.5 MeV` cut-off.
2. **Narrow 1D pitch range vs. avalanche pitch:** 1D families sample `pitch ~ Uniform(0.05, 0.25)` rad (`L48`), while the fixed-pitch ML-EM baseline assumes `0.1 rad` (`src/iter_hxr.py:49`) and `avalanche` can have mean pitch up to `0.51 rad` at `0.5 MeV` (`src/iter_hxr.py:166`).
3. **No plasma-parameter variation beyond `eta_jitter`:** `eta_jitter = 0.05` (`L49`) applies only a smooth `±5%` perturbation in `log k`; it does not vary $Z_{\text{eff}}$, $n_e$, viewing angle, or $D_{\text{det}}$ broadening.
4. **No `NO_RE` (zero-spectrum) or sub-`1e3` count samples:** `counts_range = (1e3, 1e6)` (`L47`) and `dens2d.sum() == 1` (`L174`).

---

## 8. Findings (Classified)

### Confirmed Issues
1. **Training distribution omits the professor's `2.5 MeV` cut-off shape (`src/iter_ml_data.py:93–140`, `ITER_UPDATE.md:100`):** `e_switch >= 3.0 MeV` (`bump`) and `e_max >= 5.0 MeV` (`avalanche`) leave the `1–2.5 MeV` sharp-cutoff regime unrepresented.
2. **Ground-truth metrics are computed on rebinned/extrapolated `0.5–30 MeV` rather than true `E_FINE` totals (`src/iter_ml_data.py:159–162`):** `target_metrics` rebins `density_fine` onto `0.5–30 MeV` and extrapolates flatly down to `0.05 MeV` (`extrapolate_low_energy`), masking true `< 0.5 MeV` and `> 30 MeV` (`avalanche` up to `35 MeV`) behavior—already flagged as a suggestion in `ITER_UPDATE.md:102`.

### Potential Issues Requiring Investigation
1. **`x_shape` target includes the zero-sensitivity `0.50 MeV` bin (`src/iter_ml_data.py:63, 81–85, 184–188`):** Unlike `reconstruct_redf` (which excludes blind low-energy bins), `x_shape` is defined on all 256 bins of `t_rec` including `0.50 MeV`, where `y` carries zero information.
2. **Sub-bin averaging discrepancy (`src/iter_ml_data.py:62` vs. `src/iter_hxr.py:223–225`):** `ForwardModel` uses `E_FINE` (`0.1 MeV`) bin centers without sub-bin averaging, whereas `forward_operator` uses `n_sub=20` sub-points on `t_rec` (`0.116 MeV`). Impact on ML-vs-ML-EM scale/shape near `0.5 MeV` is unquantified.
3. **Hard-coded `0.1` bin width in `redf_avalanche_2d` (`src/iter_ml_data.py:129`) and unguarded `pitch_weights_1d` (`L67–73`):** `0.1` assumes `E_FINE` step `0.1 MeV`; `pitch_weights_1d` extrapolates negative weights if `theta < 0.005` or `theta > 1.4`; `np.nan_to_num` (`L130`) would map `+inf` to `1.79e308` if `PITCH_GRID` ever reached $\pi/2$.
4. **All splits share identical generator & `R_B`:** Synthetic `test.npz` cannot detect `R_B` misspecification or out-of-family overfitting.

### Verified Implementation Details
1. **Plain Poisson noise default (`src/iter_ml_data.py:51, 180–182`):** `GeneratorConfig.paper_noise = False` matches `src/iter_hxr.py:simulate_counts`.
2. **Split-level hygiene (`scripts/iter_make_dataset.py:18`, `iter_train_ml.py:40`, `iter_calibrate_uncertainty.py:70`):** Distinct seeds (`1, 2, 3`), `InputNormalizer` fit on `train` only, conformal calibration fit on `val` only.
3. **Analytic avalanche 2D pitch narrowing (`src/iter_ml_data.py:128–130`, `tests/test_iter_ml.py:41–50`):** Preserves energy–pitch correlation.

### Unresolved Questions
1. Should `NO_RE` (zero-count/background) or sharp `2.5 MeV` cut-off families be added before retraining `iter_train_ml.py`?
2. Should `target_metrics` be switched to true `E_FINE` totals (as suggested in `ITER_UPDATE.md:102`), and how would that affect comparison against `reconstruct_redf` (which is restricted to `0.5–30 MeV`)?

# Phase 4: ML and Statistical Audit

**Audit date:** 2026-12-14  
**Repository:** `D:\projects\DAU_projects\sem3\ml-assisted-re-distribution(Falak)\`  
**Branch / Commit:** `iter-redf-v2` at `af6da60b33e7ed816ab6e64938726a93875deff9` (`af6da60`)  
**Git status:** Clean relative to `origin/iter-redf-v2` (untracked `audit/` and `audit.zip` only)  
**Mode:** Read-only audit (no model retraining, no dataset regeneration, no code edits)

---

## 1. Executive Summary

- **Implementation facts:** The ML pipeline (`src/iter_ml_model.py`, `src/iter_ml_uncertainty.py`, `scripts/iter_train_ml.py`, `scripts/iter_eval_ml.py`, `scripts/iter_calibrate_uncertainty.py`) trains a 5-member `UNet1D` ensemble (`KL + tail + physics_deviance + scale MSE`) to map 256-bin measured spectra to a normalized 256-bin REDF shape plus a scalar log-yield correction `s`, and wraps inference in `M × 8` Poisson resampling + Mondrian split-conformal calibration across three recorded-count strata.
- **Staleness & unexecuted state:** Per `ITER_UPDATE.md:86`, all remote/prior trained checkpoints (`results/iter/ml/unet_seed*.pt`) and `uncertainty_calibration.json` belong to the **old** `R_B` and noise model, and none exist locally. All findings below are from static code inspection.
- **Key methodological findings:**
  1. **No train/val/test data leakage** in neural-network training, normalization, or conformal calibration, **except** that `val.npz[:1500]` is shared between checkpoint selection and conformal calibration.
  2. **Preserved prominent finding — Forward-model calibration dependence:** `iter_train_ml.py:31` calibrates nominal `h` on all 4 supervisor `CASES`, and `iter_eval_ml.py:77, 138–140` reuses that `h` to evaluate both ML and ML-EM on those same 4 cases.
  3. **Inconsistent evaluation truth & aggregation:** `iter_eval_ml.py` uses full-grid `0.1–35 MeV` truth on supervisor cases (`L132`) vs. rebinned/extrapolated `0.5–30 MeV` truth on `test.npz` (`L98`) and in `iter_calibrate_uncertainty.py` (`L152–155`); and reports `median |% error|` on `test.npz` vs. `mean % deviation` on supervisor cases.
  4. **Conformal guarantees apply only to IID synthetic data:** Exchangeability holds for `val`/`test` from `src/iter_ml_data.py`, **not** under distribution shift (supervisor cases or real plasmas).

---

## 2. Model Architecture (`src/iter_ml_model.py:31–110`)

- **Model class:** `UNet1D(in_ch=3, base=16, depth=4)` (`L57–88`; `__init__` defaults `base=32`, overridden by `TrainConfig.base_channels=16` at `L33`, `scripts/iter_train_ml.py:51`).
- **Input tensor (`InputNormalizer`, `L91–109`):** Shape `(B, 3, 256)` (`float32`):
  1. `f1 = (log1p(y) - mu) / (sd + 1e-3)` — per-bin standardized log-counts (`mu, sd` fit on `train["y"]` only).
  2. `f2 = log1p(1e3 * y / clip(sum(y), 1.0)) / log1p(1e3)` — count-normalized spectral shape.
  3. `f3 = (log10(clip(sum(y), 1.0)) - 4.5) / 1.5` — scalar log-total-counts broadcast to 256 bins.
- **Encoder / Decoder / Heads:**
  - Encoder: 4 `_block` stages (`16 → 32 → 64 → 128`), each `2 × [Conv1d(k=5, pad=2) → GroupNorm(8) → GELU]` (`L46–54`), downsampled by `MaxPool1d(2)` (`L83`). Requires length divisible by $2^4 = 16$ (`256` satisfies this).
  - Bottleneck: `_block(128, 256)` (`L66, L84`).
  - **Scale head (`L67, L85`):** Global average pool `x.mean(dim=2)` → `Linear(256, 64) → GELU → Linear(64, 1)` → unconstrained scalar `log_yield (B,)`.
  - Decoder: 4 `ConvTranspose1d(k=2, stride=2)` + skip concatenation + `_block` (`L68–75, L86–88`) → `Conv1d(16, 1, 1)` → `logits (B, 256)`.
- **Output constraints & scaling (`L124–125, L134–145`):**
  - `p = softmax(logits, dim=1)` enforces $p_i > 0, \sum_i p_i = 1$.
  - `absolute_density` scales `p` by $\alpha = \frac{\sum y}{\max(10^{-30}, \sum Hp) \cdot t_{\text{live}}} \cdot \exp(\text{log\_yield})$.
- **Architectural limitations:**
  - Fixed `256`-bin grid; `Conv1d` imposes translation equivariance across energy bins even though $D$ and $R_B$ are strongly energy-dependent (non-shift-invariant).
  - `log_yield` is unconstrained (`(-∞, +∞)`); large errors are amplified exponentially by `exp(log_yield)`.

---

## 3. Training Methodology (`src/iter_ml_model.py:112–168`, `scripts/iter_train_ml.py:35–110`)

- **Splits & normalization (`iter_train_ml.py:39–48`):** Loads `train.npz` (`40,000`) and `val.npz` (`4,000`); fits `InputNormalizer` on `tr["y"]` only (`L40`).
- **Targets:** Shape target `x_shape` (`(B, 256)`), and scalar target `s_true = scale_target(x_shape, y, h, live_time, frac_in_range)` (`L47–48`, `iter_ml_model.py:148–151`).
- **Loss function (`loss_fn`, `iter_ml_model.py:121–131`):**
  $$\mathcal{L} = \text{KL}(x \| p) + 0.05\,\text{mean}|\ln(p+10^{-5}) - \ln(x+10^{-5})| + 0.5\,\mathcal{D}_{\text{Poisson}}(y; \mu=\alpha_{\text{nom}} H p) + 1.0\,\text{MSE}(s, s_{\text{true}})$$
  - *Methodological note:* `physics_deviance` (`L112–118`) matches `Hp` to `y` via count-matching (`alpha_nom`, without `exp(s)`), so it regularizes shape `p` only; `scale_head` receives supervision solely from `MSE(s, s_true)`.
  - *Methodological note:* `tail` loss (`L127`) weights all 256 bins equally, including the zero-sensitivity `0.50 MeV` bin.
- **Optimizer, schedule & selection (`iter_train_ml.py:52–93`):**
  - `AdamW(lr=2e-3, weight_decay=1e-4)` + `OneCycleLR(max_lr=2e-3)` for fixed `epochs=25`, `batch_size=256` (no early stopping).
  - Selects checkpoint with minimum `val` total loss (`L84–85, L89`) and saves `state_dict`, `norm`, `h`, `cfg`, `history` (`L91–92`).
- **Reproducibility & hardware (`iter_train_ml.py:37–38, 102`):**
  - Seeds `torch.manual_seed(seed)` and `np.random.seed(seed)` (no `use_deterministic_algorithms`). Ensemble members differ only by weight init and batch order on the **same** `train.npz`.
  - **Confirmed issue (`L102`):** Checks only `mps` else `cpu`, ignoring CUDA GPUs.

---

## 4. Data Leakage and Independence

| Category | Assessment (Verified Facts) | Evidence |
|---|---|---|
| **1. Training-data leakage** | **None detected** from `val` or `test`. `InputNormalizer.fit` uses `tr["y"]` only. | `scripts/iter_train_ml.py:40` |
| **2. Validation-data leakage** | **Shared `val` usage:** `val.npz` selects best checkpoint (`L84`) AND `val.npz[:1500]` fits `fit_conformal` (`L61, L70`). No `test` data enters `val`. | `scripts/iter_train_ml.py:84`, `scripts/iter_calibrate_uncertainty.py:61, 70` |
| **3. Test-data leakage** | **None detected** into training, normalization, checkpointing, or conformal calibration. | `scripts/iter_eval_ml.py:95`, `scripts/iter_calibrate_uncertainty.py:60, 65` |
| **4. Forward-model calibration dependence (PROMINENT FINDING)** | **Confirmed:** `iter_train_ml.py:31` calibrates nominal `h` using **all 4** supervisor `CASES` and stores `h` in `unet_seed*.pt`; `iter_eval_ml.py:77, 138–140` reuses that `h` to evaluate both ML and ML-EM on those same 4 supervisor cases (unlike `iter_reconstruct.py:78`, which holds out the test case). `src/iter_ml_data.py:59–60` also calibrates `ForwardModel.transport` on all 4 `CASES`. | `scripts/iter_train_ml.py:31`, `scripts/iter_eval_ml.py:77, 138–140`, `src/iter_ml_data.py:59–60` |

---

## 5. Evaluation Methodology (`scripts/iter_eval_ml.py`)

- **Synthetic test evaluation (`L95–122`):** Evaluates the first `N_MLEM_TEST = 2000` of `4,000` samples in `test.npz` (`L45, L96`), comparing ensemble mean (`ens.mean(0)`, `ly.mean(0)`) against `reconstruct_redf` (`n_iter=2000`, `smooth_every=100`, `0.1 rad`). Reports `median |% deviation|` per metric and ITER pass rate (`|ΔE_max| <= 20%` and `|ΔI_RE| <= 30%`, `L67–68`).
- **Supervisor evaluation (`L124–162`):** Runs 10 noise draws at `1e4, 1e5, 1e6` counts per case, reporting `mean % deviation` (`L142`).
- **Methodological limitations:**
  1. **Inconsistent truth definitions:** `iter_eval_ml.py:132` uses full `0.1–35 MeV` truth for supervisor cases, whereas `test.npz` (`L98`) and `iter_calibrate_uncertainty.py:152–155` use rebinned+extrapolated `0.5–30 MeV` truth.
  2. **Mean vs. median:** Supervisor table (`L142`) uses signed `mean % deviation` (allowing positive/negative errors across 10 draws to cancel), whereas synthetic table (`L67`) uses `median |% deviation|`.
  3. **Asymmetric prior knowledge on `test.npz`:** ML is trained on `eta_jitter=0.05` and 2D/varied-pitch distributions with `scale_head`, while ML-EM assumes fixed `0.1 rad` and nominal `h`.

---

## 6. Uncertainty Estimation & Conformal Calibration (`src/iter_ml_uncertainty.py`, `scripts/iter_calibrate_uncertainty.py`)

- **Predictive sampling (`predictive_samples`, `L34–45`):** Draws `N_RESAMPLE = 8` Poisson resamples `ys ~ Poisson(y)` per spectrum and runs all `M` ensemble members (`40` samples for `M=5`). Resampling noisy `y` roughly doubles counting-noise variance (`L15–16`) and assumes `y` is raw counts.
- **Point & spread (`_center_sigma`, `L62–67`):** Log-normal (`mean(log)`, `std(log).clip(1e-3)`) for `beam_energy_MeV_m3`, `n_RE_m3`, `I_RE_A`; linear with half-bin quadrature floor `sqrt(var + (bw/2)^2)` for `E_max_MeV`.
- **Mondrian split-conformal calibration (`fit_conformal`, `L74–129`):**
  - Groups by observable recorded counts `y.sum(1)` into 3 strata: `<1e4`, `[1e4, 1e5)`, `>=1e5` (`COUNT_EDGES = (1e4, 1e5)`, `L74`).
  - Computes finite-sample `(1 - alpha)` quantile of `z = |c - truth| / s` (`L115–118, L127–128`) on `N_VAL = 1500` validation spectra (`iter_calibrate_uncertainty.py:34, 70`).
  - **Coverage guarantee:** Provides **stratum-conditional (Mondrian) marginal coverage $\ge 1 - \alpha$** *only* under exchangeability between `val` and `test` (same synthetic generator). Does **not** guarantee conditional coverage per REDF family, pitch, or energy, and provides **no** guarantee under distribution shift (supervisor cases or real plasmas, `L10–11`).
- **Edge cases:**
  - **Empty stratum crash (`L116–118, L128`):** `n = 0` in any stratum causes `ZeroDivisionError` in `_conformal_quantile`.
  - **Small stratum saturation:** If `n < 19` (`alpha = 0.05`), `level = 1.0` returns `max(z)`.
  - **Zero-truth (`L71`):** `np.log(truth)` has no guard against `truth <= 0`.
  - **Supervisor-case evaluation (`iter_calibrate_uncertainty.py:150–173`):** 10 correlated noise draws per `(case, count_level)` on 4 fixed underlying spectra do not represent independent plasmas.

---

## 7. Statistical Limitations & Robustness

- **Synthetic circularity:** `train`, `val`, and `test` are IID draws from the same 3 analytical families and rebuilt $R_B$; `test.npz` cannot test physical generalization or out-of-family robustness (e.g., professor's `2.5 MeV` cut-off test cases or `NO_RE`).
- **Seed & ensemble diversity:** All 5 ensemble members train on the exact same 40,000 samples (`train.npz`); diversity reflects only optimization/init variance, not data uncertainty.
- **Stale artifacts:** Existing remote ML checkpoints and conformal JSON are explicitly stale relative to `iter-redf-v2`'s new `R_B` and plain Poisson noise (`ITER_UPDATE.md:86`).

---

## 8. Findings Classified by Severity

### High / Confirmed Issues
1. **Forward-model calibration dependence in ML evaluation (`scripts/iter_train_ml.py:31`, `scripts/iter_eval_ml.py:77, 138–140`):** Nominal `h` is calibrated on all 4 supervisor `CASES` and reused to evaluate those same 4 cases without holdout.
2. **Inconsistent truth definitions across evaluation scripts (`scripts/iter_eval_ml.py:132` vs. `iter_calibrate_uncertainty.py:152–155`):** Supervisor cases are scored against full `0.1–35 MeV` truth in `iter_eval_ml.py` vs. rebinned/extrapolated `0.5–30 MeV` truth in `iter_calibrate_uncertainty.py`.
3. **Training distribution omits `2.5 MeV` cut-off & `NO_RE` (`src/iter_ml_data.py:93–140`):** Limits generalization to the professor's 2026-12-08 test cases.

### Medium / Potential Issues
1. **Shared `val.npz[:1500]` between checkpoint selection (`iter_train_ml.py:84`) and conformal calibration (`iter_calibrate_uncertainty.py:61, 70`).**
2. **Empty-stratum `ZeroDivisionError` in `_conformal_quantile` (`src/iter_ml_uncertainty.py:116–118, 128`) and unguarded `np.log(truth)` (`L71`).**
3. **CUDA ignored in `scripts/iter_train_ml.py:102` (`mps` or `cpu` only).**
4. **Signed mean vs. absolute median aggregation mismatch (`scripts/iter_eval_ml.py:67` vs. `L142`).**

### Low / Verified Implementation Details
1. **No `test.npz` leakage into `InputNormalizer` (`iter_train_ml.py:40`) or `fit_conformal` (`iter_calibrate_uncertainty.py:70`).**
2. **Valid finite-sample Mondrian conformal quantile formula (`src/iter_ml_uncertainty.py:115–118`) for exchangeable data.**

---

## 9. Unresolved Questions

*(No new questions needed beyond [`audit/evidence/open_questions.md`](../evidence/open_questions.md) #7, #11–18; existing questions preserved unmodified.)*

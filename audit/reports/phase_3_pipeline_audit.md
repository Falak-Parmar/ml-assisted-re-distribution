# Phase 3: Complete Computational Pipeline Audit

**Audit date:** 2026-12-14  
**Repository:** `D:\projects\DAU_projects\sem3\ml-assisted-re-distribution(Falak)\`  
**Branch / Commit:** `iter-redf-v2` at `af6da60b33e7ed816ab6e64938726a93875deff9` (`af6da60`)  
**Git status:** Clean relative to `origin/iter-redf-v2` (untracked `audit/` and `audit.zip` only)  
**Prior audits reused:** [`phase_0_1_repository_audit.md`](phase_0_1_repository_audit.md), [`documentation_update_review.md`](documentation_update_review.md), [`forward_model_audit.md`](forward_model_audit.md), [`dataset_generation_audit.md`](dataset_generation_audit.md), [`phase_2_dataset_audit.md`](phase_2_dataset_audit.md)

---

## 1. End-to-End Pipeline Architecture

On `iter-redf-v2`, the active ITER HXR REDF pipeline executes across four entry-point chains sharing `src/iter_hxr.py` and `src/mlem.py`:

```text
[External Inputs: data/iter_hxr/ & ../testcases/]
   │
   ├─► 1. R_B Validation:      scripts/iter_validate_rb.py ──► results/iter/rb_validation.{md,png}
   ├─► 2. Classical ML-EM:     scripts/iter_reconstruct.py ──► results/iter/iter_reconstruction*.{md,png}
   │                           scripts/iter_testcases.py   ──► results/iter/testcases/testcases.{md,png}
   └─► 3. ML + Uncertainty:    scripts/iter_make_dataset.py (src/iter_ml_data.py)
                                 └─► data/processed/iter_ml/{train,val,test}.npz
                                       └─► scripts/iter_train_ml.py (src/iter_ml_model.py)
                                             └─► results/iter/ml/unet_seed{N}.pt
                                                   ├─► scripts/iter_eval_ml.py ──► results/iter/ml_vs_mlem.{md,png}
                                                   └─► scripts/iter_calibrate_uncertainty.py (src/iter_ml_uncertainty.py)
                                                         └─► results/iter/ml/uncertainty_calibration.json + uncertainty.{md,png}
```

*(Note: The ADITYA-U `6100×599` pipeline in `src/degasum.py` and `src/response_matrix.py` is a separate lineage that shares only `src/mlem.py:run_mlem`.)*

---

## 2. Stage-by-Stage Implementation Trace

### A. Input Data Loading
- **ITER supervisor files (`src/iter_hxr.py:66–94`):**
  - `load_detector_response()` (`L66–72`) loads `data/iter_hxr/detector_response.csv` via `np.loadtxt`, returning `(k_rows, d)` (`(256,)`, `(256, 256)`), checking `np.allclose(k_cols, k_rows)` (`L70`).
  - `load_case(name)` (`L75–94`) loads `hxr_forward_REDF.csv`, `hxr_forward_thin_target_spectrum.csv`, `hxr_forward_measured_spectrum.csv`, and `hxr_forward_REDF_2D.npz` into `ITERCase`, checking `np.allclose(thin[:, 0], meas[:, 0])` (`L81`).
  - Missing files raise `FileNotFoundError` (unhandled in CLI scripts; `tests/test_iter_hxr.py:100` skips supervisor tests when `detector_response.csv` is absent).
- **Professor's 2026-12-08 test cases (`scripts/iter_testcases.py:52, 59, 75–78`):**
  - Reads `RE_energy.txt` (`eV -> MeV`), `NO_RE.txt`, and `RE_Zeff*_ne*_te*_GmaC*.txt` (`cm^-3 eV^-1 -> m^-3 MeV^-1`) from `args.folder` (default `../testcases`).
- **ML datasets & checkpoints (`scripts/iter_train_ml.py:39`, `iter_eval_ml.py:75, 95`, `iter_calibrate_uncertainty.py:54, 60`):**
  - `iter_train_ml.py` loads `data/processed/iter_ml/{train,val}.npz`.
  - `iter_eval_ml.py` and `iter_calibrate_uncertainty.py` load `results/iter/ml/unet_seed*.pt` (`torch.load(..., weights_only=False)`, `src/iter_ml_model.py:162`) and `test.npz` / `val.npz`. `iter_eval_ml.py:73–74` exits cleanly if no checkpoints exist.

### B. Preprocessing and Transformations
*(Building on `phase_2_dataset_audit.md` §3–4; only ML-stage additions are detailed here.)*
- **REDF rebinning (`iter_ml_data.py:81–85`, `iter_reconstruct.py:54–58`, `iter_testcases.py:108–109`):** Cumulative linear interpolation `np.diff(np.interp(rec_edges, fine_edges, cum))` maps `0.1–35 MeV` (`0.1 MeV` bins) onto `0.5–30 MeV` (`~0.116 MeV` bins). Conserves counts inside `[0.442, 30.058] MeV`; truncates outside.
- **Blind low-energy bin handling (`src/iter_hxr.py:326–333`):** `reconstruct_redf` slices `h[:, first:]` (`visible = h.sum(axis=0) > 0`) before ML-EM and prepends `np.full(first, res.x[0])`.
- **Low-energy extrapolation (`src/iter_hxr.py:235–242`):** `extrapolate_low_energy` prepends `res.x[0]` down to `e_floor = 0.05 MeV` assuming uniform `e[1] - e[0]`.
- **ML input normalization (`src/iter_ml_model.py:91–109`, `InputNormalizer`):**
  - Fit on `train["y"]` only (`scripts/iter_train_ml.py:40`): `mu = mean(log1p(y))`, `sd = std(log1p(y)) + 1e-3`.
  - Transforms `y (B, 256)` into 3 channels `(B, 3, 256)` (`float32`):
    1. `f1 = (log1p(y) - mu) / sd`
    2. `f2 = log1p(1e3 * y / clip(sum(y), 1.0)) / log1p(1e3)`
    3. `f3 = (log10(clip(sum(y), 1.0)) - 4.5) / 1.5` (broadcast across all 256 bins)
- **ML scale target (`src/iter_ml_model.py:148–151`, `scale_target`):**
  - Computes `s_true = log(frac_in_range / sum(absolute_density(x_shape, y, h, live_time)))`, encoding the log ratio between true in-range density and count-matched density through nominal `h`.

### C. Forward Modelling Integration
*(Building on `forward_model_audit.md` §3–4.)*
- **Nominal reconstruction operator `H` (`scripts/iter_train_ml.py:28–32`, `iter_reconstruct.py:79`):**
  - `calibrate_constant` fits scalar $C$ (`≈ 4.08e-10`) using `case_kernel` (holding out the test case in `iter_reconstruct.py:78`, using all 4 `CASES` in `iter_train_ml.py:31` and `iter_ml_data.py:60`).
  - `forward_operator(t_rec, tm, det)` computes `n_sub=20` sub-bin averaged `gyro_kernel` at `DEFAULT_PITCH_RAD = 0.1`, multiplies by `C * dk`, and folds with `det` → `H` of shape `(256, 256)` (`counts s^-1` per `m^-3`).
- **Dataset generator forward model (`src/iter_ml_data.py:54–80`):**
  - Precomputes `self.kernels` on `(PITCH_GRID, E_FINE, k)` at `0.1 MeV` bin centers (**without** `n_sub=20` sub-bin averaging) and applies `smooth_eta_perturbation(k, 0.05, rng)` before folding with `det`.

### D. Noise Simulation
- **Default (`src/iter_hxr.py:291–304`, `src/iter_ml_data.py:51, 179–182`):** Both `simulate_counts(..., paper_recipe=False)` and `GeneratorConfig(paper_noise=False)` scale expected rates to `total_counts`, then sample `rng.poisson(lam)` in **every** bin.
- **Optional paper mode (`--paper-noise`, `paper_recipe=True`):** Zeroes `lam < 1.0` before `rng.poisson(lam)` (Patel et al. 2023 §5).
- **Random seeds:**
  - `iter_make_dataset.py:18`: `train=1`, `val=2`, `test=3` (`np.random.default_rng`).
  - `iter_reconstruct.py:84` & `iter_eval_ml.py:136`: `1000 + ci` per supervisor case `ci` (10 draws per count level).
  - `iter_testcases.py:112`: `0` per count level.
  - `iter_calibrate_uncertainty.py:63, 65, 160`: `seed=1` (val), `seed=2` (test), `seed=3` (supervisor).
- **Zero-count hazard:** `simulate_counts` divides by `np.sum(rate_per_bin)` (`iter_hxr.py:301`)—if `rate_per_bin` is all zero, `NaN` raises `ValueError` in `rng.poisson`.

### E. Dataset Generation
*(Covered in detail in `dataset_generation_audit.md`.)*
- `scripts/iter_make_dataset.py` writes `data/processed/iter_ml/{train,val,test}.npz` (`40,000 / 4,000 / 4,000` samples) from `bump`, `gaussian`, and 2D `avalanche` families (`1e3–1e6` counts, `0.05–0.25 rad` 1D pitch, `eta_jitter=0.05`, `paper_noise=False`).

### F. Model Integration & Training (`src/iter_ml_model.py`, `scripts/iter_train_ml.py`)
- **Architecture (`src/iter_ml_model.py:46–88`):** `UNet1D(in_ch=3, base=16, depth=4)` (note `UNet1D.__init__` defaults `base=32`, overridden by `TrainConfig.base_channels=16` at `L33, L51`) with `GroupNorm(8, ...)` + `GELU` blocks, `MaxPool1d(2)` encoder, `ConvTranspose1d` decoder, a `1×1` Conv1d shape head (`logits (B, 256)`), and a global-average-pooled `scale_head` (`log_yield (B,)`).
- **Training loop (`scripts/iter_train_ml.py:35–107`):**
  - `AdamW(lr=2e-3, weight_decay=1e-4)` + `OneCycleLR` for `epochs=25`, `batch_size=256`.
  - Loss (`src/iter_ml_model.py:121–131`): `KL(x || p) + 0.05 * mean(|log(p+1e-5) - log(x+1e-5)|) + 0.5 * physics_deviance(p, y, h) + 1.0 * MSE(log_yield, s_true)`.
  - Selects best checkpoint by lowest validation total loss (`L84–85, L89`) and saves `state_dict`, `norm.mu`, `norm.sd`, `h`, `cfg`, and `history` to `results/iter/ml/unet_seed{seed}.pt` (`L91–92, L154–158`).
  - **Device issue (`scripts/iter_train_ml.py:102`):** Checks `torch.backends.mps.is_available()` else `"cpu"` — **ignores CUDA** GPUs.

### G. Reconstruction (Classical ML-EM & ML Inference)
- **Classical ML-EM (`src/iter_hxr.py:307–333` → `src/mlem.py:180–298`):**
  - `reconstruct_redf` multiplies `h[:, first:] * live_time_s` (`counts` per `m^-3`), runs Shepp–Vardi updates `x <- x * (H^T (y / Hx)) / (H^T 1)` for `n_iter=2000` with `smooth_121` every `100` iterations (`stop_tol=None`, `final_smooth=False`).
  - Conserves counts (`sum(H x) == sum(y)` between smoothing steps) and enforces non-negativity (`x >= 0`).
  - Prepends `res.x[0]` to blind bins `:first`.
- **ML inference (`src/iter_ml_model.py:134–145, 170–183`, `scripts/iter_eval_ml.py:99–100`):**
  - Ensemble averages `shapes = softmax(logits)` (`ens.mean(0)`) and `log_yields` (`ly.mean(0)`).
  - `absolute_density` scales shape `p` to `m^-3` per bin via count-matching `alpha = (sum(y) / sum(H p) / live_time) * exp(log_yield)`.
  - Requires `live_time` at inference (`scripts/iter_eval_ml.py:97, 135`).

### H. Evaluation & Uncertainty Estimation (`src/iter_ml_uncertainty.py`, `scripts/iter_eval_ml.py`, `iter_calibrate_uncertainty.py`)
- **Evaluation (`scripts/iter_eval_ml.py:52–162`):**
  - Both ML and ML-EM outputs are passed through `extrapolate_low_energy(t, x, 0.05)` and `redf_metrics` (`E_max_MeV`, `beam_energy_MeV_m3`, `n_RE_m3`, `I_RE_A`).
  - ITER pass criterion (`L68`): `|ΔE_max| <= 20%` and `|ΔI_RE| <= 30%`.
- **Uncertainty calibration (`src/iter_ml_uncertainty.py:34–140`, `scripts/iter_calibrate_uncertainty.py:53–175`):**
  - `predictive_samples` (`L34–45`) draws `N_RESAMPLE = 8` Poisson resamples `ys ~ Poisson(y)` and runs all `M` ensemble members → `M × 8 = 40` density samples per spectrum.
  - `_center_sigma` (`L62–67`) works in log space for `beam_energy_MeV_m3`, `n_RE_m3`, `I_RE_A` (std floored at `1e-3`), and linear space for `E_max_MeV` (variance + `(bin_width/2)^2`).
  - `fit_conformal` (`L121–129`) fits Mondrian split-conformal multipliers `q` (`alpha=0.05`) on `N_VAL=1500` validation spectra across 3 observable count strata (`<1e4`, `1e4–1e5`, `>=1e5`) and saves `results/iter/ml/uncertainty_calibration.json`.

---

## 3. Pipeline-Level Findings & Cross-Stage Discrepancies

### Confirmed Issues
1. **Inconsistent truth definitions across evaluation scripts:**
   - `scripts/iter_eval_ml.py:132` scores supervisor cases against **full-grid** `redf_metrics(case.e_re, case.u * np.gradient(case.e_re))` (`0.1–35 MeV`).
   - `scripts/iter_calibrate_uncertainty.py:152–155` scores supervisor cases against **rebinned + extrapolated** `0.5–30 MeV` truth, and `scripts/iter_testcases.py:110` scores only `k > 0.6 MeV`.
2. **Calibration constant leakage on supervisor-case ML-EM in `iter_eval_ml.py`:**
   - `scripts/iter_train_ml.py:31` calibrates `h` on **all 4** supervisor `CASES` and stores `h` in `unet_seed*.pt`. `scripts/iter_eval_ml.py:77, 138–140` reuses that `h` on all 4 supervisor cases without holding out the case under test (unlike `scripts/iter_reconstruct.py:78`).
3. **CUDA ignored in `scripts/iter_train_ml.py:102`:** Only checks `mps` and `cpu`.

### Potential Issues Requiring Investigation
1. **`ForwardModel` vs `forward_operator` sub-bin discrepancy:** Dataset generation (`src/iter_ml_data.py:62`) evaluates `gyro_kernel` at `E_FINE` (`0.1 MeV`) centers, whereas nominal `h` in training/evaluation (`src/iter_hxr.py:223–225`) uses `n_sub=20` sub-bin averaging on `t_rec` (`0.116 MeV`).
2. **Double-Poisson variance in `predictive_samples` (`src/iter_ml_uncertainty.py:15–16, 41`):** Resampling `rng.poisson(y)` on an already-noisy `y` is documented as intentional (and rescaled by conformal `q`), but assumes `y` is raw Poisson counts (not pre-scaled rates or background-subtracted floats).
3. **Empty-stratum `ZeroDivisionError` in `fit_conformal` (`src/iter_ml_uncertainty.py:116–118, 128`):** If any count stratum has 0 validation samples, `_conformal_quantile` divides by `n = 0`.
4. **Live-time dependency at inference (`src/iter_ml_model.py:135, 142`):** Both ML (`absolute_density`) and ML-EM (`reconstruct_redf`) require `live_time_s` to output `n_RE` and `I_RE` in physical units; synthetic scripts supply `n_counts / rate.sum()`.

### Verified Implementation Details
1. **Unified noise model across pipeline:** Plain Poisson (`paper_noise=False`) is now the default in both `src/iter_hxr.py:simulate_counts` and `src/iter_ml_data.py:GeneratorConfig`.
2. **Consistent post-processing:** Both ML and ML-EM outputs use `extrapolate_low_energy(..., 0.05)` + `redf_metrics` in `iter_eval_ml.py` and `iter_calibrate_uncertainty.py`.
3. **No test-set leakage in normalization or conformal calibration:** `InputNormalizer` is fit on `train` only; `ConformalCalibration` is fit on `val` only.

# Phase 3: Final Clarifications

**Date:** 2026-12-14  
**Branch / Commit:** `iter-redf-v2` at `af6da60b33e7ed816ab6e64938726a93875deff9` (`af6da60`)  
**Companion report:** [`phase_3_pipeline_audit.md`](phase_3_pipeline_audit.md) (preserved unmodified)

---

## 1. Pipeline Diagram and Execution-Path Completeness

Review of [`phase_3_pipeline_audit.md`](phase_3_pipeline_audit.md) §1 against `scripts/iter_*.py` confirms the four top-level chains are present, with the following **clarifications and omissions** noted:

### Script Dependencies & Independence

| Script | Independent? | Required Inputs / Prior Outputs | Outputs Produced |
|---|---|---|---|
| `scripts/iter_validate_rb.py` | **Yes** | `data/iter_hxr/` (`detector_response.csv`, 4 `CASES`) | `results/iter/rb_validation.{md,png}` |
| `scripts/iter_reconstruct.py` | **Yes** | `data/iter_hxr/` (`detector_response.csv`, 4 `CASES`) | `results/iter/iter_reconstruction{_paper_noise}.{md}`, `iter_fig16{_paper_noise}.png` |
| `scripts/iter_testcases.py` | **Yes** | `data/iter_hxr/` (`detector_response.csv`, 4 `CASES`) + `../testcases/` | `results/iter/testcases/<stem>/{thin_target,measured}_spectrum.csv`, `testcases.{md,png}` |
| `scripts/iter_make_dataset.py` | **Yes** | `data/iter_hxr/` (`detector_response.csv`, 4 `CASES`) | `data/processed/iter_ml/{train,val,test}.npz` |
| `scripts/iter_train_ml.py` | **No** | `data/processed/iter_ml/{train,val}.npz` **+** `data/iter_hxr/` (`nominal_operator()`, `L28–32`) | `results/iter/ml/unet_seed{N}.pt` |
| `scripts/iter_eval_ml.py` | **No** | `results/iter/ml/unet_seed*.pt` + `data/processed/iter_ml/test.npz` **+** `data/iter_hxr/` (`L78, L131`) | `results/iter/ml_vs_mlem.{md,png}` |
| `scripts/iter_calibrate_uncertainty.py` | **No** | `results/iter/ml/unet_seed*.pt` + `data/processed/iter_ml/{val,test}.npz` **+** `data/iter_hxr/` (`L56, L151`) | `results/iter/ml/uncertainty_calibration.json`, `results/iter/uncertainty.{md,png}`, `uncertainty_calibration.png` |

### Omissions / Corrections to the §1 Diagram in `phase_3_pipeline_audit.md`
1. **Direct `data/iter_hxr/` dependency of downstream ML scripts:** The §1 diagram omitted arrows showing that `iter_train_ml.py` (`L30–31`), `iter_eval_ml.py` (`L78, L131`), and `iter_calibrate_uncertainty.py` (`L56, L151`) also load `data/iter_hxr/` directly (for `detector_response.csv` and/or the 4 supervisor `CASES`), not solely `.npz`/`.pt` files.
2. **Independence between `iter_reconstruct.py` and `iter_eval_ml.py`:** `iter_eval_ml.py` does **not** consume `iter_reconstruct.py`'s output files; it runs `reconstruct_redf` directly (`L138`) using `h` loaded from `unet_seed0.pt` (`L77`), which calibrated `C` on all 4 `CASES` (unlike `iter_reconstruct.py:78`, which holds out the test case). The existing finding in `phase_3_pipeline_audit.md` §3 regarding all-4-case calibration reuse in `iter_eval_ml.py` stands unchanged.

---

## 2. Meaning of the ML Scale Target

Source: `src/iter_ml_data.py:174–190` and `src/iter_ml_model.py:134–151`.

1. **What `frac_in_range` represents (`src/iter_ml_data.py:174, 184, 189`):**
   - `dens2d` is normalized on `E_FINE` (`0.1–35.0 MeV`) so `dens2d.sum() == 1` (`L174`, unit total RE density `n_RE = 1`).
   - `target = fm.rebin_to_rec(density_fine)` (`L184`) rebins `density_fine` onto `t_rec` (`0.5–30.0 MeV`).
   - `frac_in_range = float(target.sum())` (`L189`) is the **dimensionless fraction** of total `E_FINE` REs lying inside the `0.5–30.0 MeV` reconstruction grid.

2. **What `absolute_density(...)` returns (`src/iter_ml_model.py:134–145`):**
   - Computes `alpha = y.sum(1) / (p @ h.T).sum(1).clip(1e-30, None) / live_time` (`L141–142`) and returns `p * alpha[:, None]` (`L145`).
   - Because `y` is in `counts` per bin, `h` is in `counts s^-1 m^3` (`counts/s` per `m^-3` REs), and `live_time` is in `s` (`iter_ml_data.py:187`), `absolute_density` returns **RE density per bin in `m^-3`** (specifically in unit-`n_RE` synthetic units during training, where `live_time = n_counts / rate.sum()` corresponds to `1 m^-3` total REs on `E_FINE`). Since `sum(x_shape) == 1`, `sum(absolute_density(x_shape, ...)) == alpha`.

3. **Why their ratio is used (`scale_target`, `src/iter_ml_model.py:148–151`):**
   - `s_true = log(frac_in_range / matched)` where `matched = sum(absolute_density(x_shape, y, h, live_time))` (`L150–151`).
   - When a sample's true pitch distribution or `eta_scale` makes it brighter or dimmer per electron than the nominal fixed-pitch (`0.1 rad`) operator `h`, count-matching `x_shape` through `h` yields `matched != frac_in_range`. Their log-ratio `s_true` is the exact multiplicative correction (in log space) needed to recover `frac_in_range` from count matching.

4. **How `exp(log_yield)` affects the final REDF (`src/iter_ml_model.py:143–145`):**
   - At inference, `alpha` is multiplied by `exp(log_yield)` (`L144`), yielding `x_pred = p * (sum(y) / sum(H p) / live_time) * exp(log_yield)`.

5. **Interaction with the normalized U-Net shape `p` (`src/iter_ml_model.py:77–88, 124–125, 141–145`):**
   - `p = softmax(logits)` sums to `1`. Count-matching `sum(y) / sum(H p)` absorbs any shape-dependent change in total forward sensitivity `sum(H p)` so that `p * alpha_uncorrected` always matches total observed counts `sum(y) / live_time`.
   - Multiplying by `exp(log_yield)` then uniformly rescales `p * alpha_uncorrected` across all 256 bins, intentionally breaking exact count-matching (`sum(H x_pred * live_time) = exp(log_yield) * sum(y)`) to compensate for pitch/efficiency mismatch.

---

## 3. ML-EM Count Conservation

### A. Mathematical Property (Unsmoothed Shepp–Vardi ML-EM)
For $y \ge 0$, $H \ge 0$, active columns $s_i = \sum_m H_{m,i} > 0$, and $(Hx^{(k)})_m > 0$ wherever $y_m > 0$, the update $x_i^{(k+1)} = \frac{x_i^{(k)}}{s_i}\sum_m H_{m,i}\frac{y_m}{(Hx^{(k)})_m}$ guarantees **predicted-count conservation**:
$$\sum_i s_i x_i^{(k+1)} = \sum_m (H x^{(k+1)})_m = \sum_m y_m$$
*(Note: It conserves $\sum_m (Hx)_m$, not $\sum_i x_i$.)*

### B. Actual Implementation (`src/mlem.py`)
- **Initialization (`src/mlem.py:244–247`):** Scales `x0` so that `sum(hm @ x0) == sum(ym)`.
- **Update (`src/mlem.py:260–268`):** Performs the exact Shepp–Vardi update on `active = hm.sum(axis=0) > 0` (`L241, L264`).
- **Periodic smoothing (`src/mlem.py:42–58, 270–271`):** Every `smooth_every` iterations (`100` in `ITERReconConfig`, `src/iter_hxr.py:286`), `smooth_121(x)` applies `[1/4, 1/2, 1/4]` with reflecting boundaries. `smooth_121` conserves `sum(x)` (`L46`), **not** `sum(H x)` (because column sensitivities `s_i` vary with energy).
- **No post-smoothing renormalization (`src/mlem.py:270–272, 288–290`):** `run_mlem` does **not** renormalize `x` after `smooth_121`. Furthermore, because `n_iter = 2000` is divisible by `smooth_every = 100` (`2000 % 100 == 0`), `smooth_121` executes **on the final iteration (`2000`)** with no subsequent ML-EM step to restore `sum(H x) == sum(y)`.

### C. Final Reconstruction (`src/iter_hxr.py:326–333`)
- `reconstruct_redf` runs `run_mlem` on `h[:, first:] * live_time_s` (`L330–332`) and prepends `np.full(first, res.x[0])` (`L333`).
- Because `h[:, :first]` is identically zero (`L326`), prepending `res.x[0]` to `:first` leaves `H @ x_full` unchanged (`H @ x_full == H[:, first:] @ res.x`).
- **Conclusion:** The final reconstructed REDF is **not** mathematically guaranteed to reproduce `sum(counts)` exactly when forward-projected through `H * live_time_s`, because `smooth_121` runs on the final iteration (`2000`) without post-smoothing renormalization. (It *is* guaranteed non-negative, and `sum(x_full[first:]) == sum(x_pre_smooth)` at iteration `2000`.)

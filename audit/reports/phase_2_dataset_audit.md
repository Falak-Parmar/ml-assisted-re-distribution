# Phase 2: Dataset, Variables, Units and Scientific Assumptions Audit

**Audit date:** 2026-12-14  
**Branch / Commit:** `iter-redf-v2` (`af6da60b33e7ed816ab6e64938726a93875deff9`)  
**Scope:** Complete Phase 2 audit of datasets, professor-provided test cases, variables/units, data transformations, and dataset limitations.  
**Mode:** Read-only (no code/data modifications, no training, no installs)

---

## 1. Actual Input Data Inventory & Provenance

Verified local schemas are logged in [`audit/logs/phase2_local_datasets.txt`](../logs/phase2_local_datasets.txt); full path inventory is maintained in [`audit/evidence/data_inventory.md`](../evidence/data_inventory.md).

### 1.1 Locally Present Tracked Datasets (9 files)

| Path | Format & Dimensions | Provenance / Classification | Evidence |
|---|---|---|---|
| `data/processed/detector_response_matrix.npy` | `.npy`, `(100, 100)`, `float64`, `[0.0, 1.0]`, col sums `1.000` | **Legacy synthetic / code-generated (`100×100`):** From earlier DeGaSum lineage (`README.md:58`); unused by ITER pipeline | `phase2_local_datasets.txt` |
| `data/processed/degas_ml_training_data.npz` | `.npz`, `inputs (10000, 100) int64 [0, 958]`, `targets (10000, 100) float64 [4.777, 1.911e4]` | **Legacy synthetic (`100×100`):** Earlier DeGaSum ML dataset (`README.md:58`); unused by ITER pipeline | `phase2_local_datasets.txt` |
| `data/raw/graph_a({3,6,8}MeV).csv` | Headerless 2-col CSVs (`231`, `560`, `311` lines) | **Paper-derived:** Digitized reference-paper DRF curves (`docs/repo_map.md`) | Local inspection |
| `data/raw/graph_b(*).csv`, `graph_c(*).csv` | Headerless 2-col CSVs (`741`–`5175` lines) | **Paper-derived:** Digitized reference-paper spectra (`docs/repo_map.md`) | Local inspection |

### 1.2 Missing External / Git-Ignored Datasets Required for Reproduction

| Dataset / Path | Expected Format & Dimensions | Provenance / Classification | Local Status |
|---|---|---|---|
| `data/iter_hxr/detector_response.csv` | CSV, `256×256` + 1st row/col energy headers (`0.5–30 MeV`, `~0.116 MeV` bins) | **Professor-supplied (`2026-11-29`):** Byte-identical to `hxr_forward_response.csv` (`ITER_UPDATE.md:18`) | **MISSING** |
| `data/iter_hxr/{bump,Mono,Gauss,ava}/hxr_forward_REDF.csv`, `REDF_2D.npz`, `thin_target_spectrum.csv`, `measured_spectrum.csv` | CSVs (`350` RE bins `0.1–35 MeV`; `256` photon/meas bins `0.5–30 MeV`) + `.npz` (`theta`, `density_per_bin_m3`, `n_RE`) | **Professor-supplied (`2026-11-29`):** Forward-modeled test cases matching Patel et al. (2023) Fig. 16 shapes (`docs/ITER_REDF_RECONSTRUCTION.md`) | **MISSING** |
| `../testcases/` (`RE_energy.txt`, `NO_RE.txt`, `RE_Zeff*_ne*_te*_GmaC*.txt`) | Text files outside repo (`1 eV–2.5 MeV`, `cm^-3 eV^-1`) | **Professor-supplied (`2026-12-08`):** Origin (simulation code vs. experiment) **undocumented** (`ITER_UPDATE.md:68–70, 111`) | **MISSING** |
| `data/processed/iter_ml/{train,val,test}.npz` | Compressed `.npz` (`40k / 4k / 4k` samples, `y` & `x_shape` `(N, 256) float32`) | **Synthetic / code-generated:** Regenerable via `scripts/iter_make_dataset.py` once `data/iter_hxr/` is present | **MISSING** |
| `data/response_matrix.csv`, `data/LaBr3 spectrum 1kb/*.txt`, `data/processed/*_narrow.npy` | ADITYA-U `6100×599` DRF & LaBr3 spectra | **Supervisor-supplied / ADITYA-U:** Separate lineage (`README.md:59`) | **MISSING** |

---

## 2. Professor-Provided Test Cases (`../testcases/`)

Documented in [`scripts/iter_testcases.py`](../../scripts/iter_testcases.py) (`L1–155`) and [`ITER_UPDATE.md`](../../ITER_UPDATE.md) (`L68–70, L107–112`):

- **Confirmed structure (`iter_testcases.py:3, 59, 75–78`):**
  - `RE_energy.txt`: electron energy grid in `eV` (`1 eV–2.5 MeV`, `ITER_UPDATE.md:70`), converted to `MeV` via `* 1e-6` (`L59`).
  - `NO_RE.txt` + 9 `RE_Zeff*_ne*_te*_GmaC*.txt` files: distribution values multiplied by `1e12` (`L76`) assuming input units `cm^-3 eV^-1` → `m^-3 MeV^-1`.
  - Metadata parsed from filename (`L77–78`): `Zeff` (dimensionless) and `ne` (`cm^-3`, converted to `m^-3` via `* 1e6`).
- **How they differ from `src/iter_ml_data.py` training distributions:**
  - Energy span (`1 eV–2.5 MeV`) has a sharp cut-off at `2.5 MeV` with most electrons at low energy (`ITER_UPDATE.md:70, 100`), whereas `iter_ml_data.py` samples `bump` (`e_switch >= 3.0 MeV`), `avalanche` (`e_max >= 5.0 MeV`), and symmetric `gaussian` (`L95, L108, L137`).
  - Includes a zero-RE baseline (`NO_RE.txt`), which is absent from `iter_ml_data.py`.
  - Above `30 keV`, all 9 RE cases reportedly share the same tail shape (`ITER_UPDATE.md:70`).
- **Provenance & unknowns:** Whether the 9+1 files are from a Fokker–Planck simulation or another code, whether values represent flux or density, what `GmaC` denotes, and what pitch angle applies are **explicitly unknown** (`ITER_UPDATE.md:107–111`).

---

## 3. Variables, Dimensions and Units

| Quantity | Code Symbol / File | Units | Grid / Range | Consistency Check |
|---|---|---|---|---|
| Electron energy (supervisor / ML gen) | `e_re`, `E_FINE` (`iter_hxr.py:55`, `iter_ml_data.py:40`) | `MeV` | `0.1–35.0 MeV` (`0.1 MeV` step, 350 bins) | Consistent |
| Electron energy (testcases input) | `RE_energy.txt` (`iter_testcases.py:59`) | `eV` → `MeV` (`* 1e-6`) | `1 eV–2.5 MeV` | Uniform `de = e[1] - e[0]` assumed (`L60`) |
| Reconstruction / photon / deposited energy | `k`, `t_rec` (`iter_hxr.py:60, 205`) | `MeV` | `0.5–30.0 MeV` (`~0.116 MeV` step, 256 bins) | Assumes `k_cols ≈ k_rows` (`L70`) |
| Pitch angle | `theta`, `PITCH_GRID` (`iter_hxr.py:57`, `iter_ml_data.py:41`) | `rad` | `0.1 rad` (1D); `[0.005..1.4]` (32 nodes, ML) | Consistent |
| 1D REDF | `u` (`iter_hxr.py:56`, `iter_testcases.py:76`) | `m^-3 MeV^-1` | Per energy bin | `iter_testcases.py` converts `cm^-3 eV^-1` via `* 1e12` |
| Per-bin RE density | `density_per_bin`, `x` (`iter_hxr.py:248, 314`) | `m^-3` | `u * dE` | Consistent in `iter_hxr.py` |
| Detector response | `detector`, `D` (`iter_hxr.py:67`) | dimensionless | `(256, 256)` | **Unverified** locally (file missing) |
| Thin-target photon spectrum | `thin` (`iter_hxr.py:61`, `iter_testcases.py:80`) | `photons s^-1 MeV^-1` | `256` bins | Consistent |
| Measured count rate | `meas_per_bin` (`iter_hxr.py:63`) | `counts s^-1` (per bin) | `256` bins | `meas_per_mev = meas_per_bin / dk` |
| Calibration constant | `transport.constant` $C$ (`iter_hxr.py:187`) | `photons s^-1 MeV^-1 m^3` | Scalar (`≈ 4.08e-10`) | Calibrated for `Zeff=2.5, ne=1e20 m^-3` |
| Target plasma scaling | `target` (`iter_testcases.py:44, 54, 79`) | dimensionless | `zeff * ne / (2.5 * 1e20)` | **Potential issue:** `Zeff=2.5, ne=1e20` only in `iter_testcases.py`, not `iter_hxr.py` |
| Beam radius & current | `R_RE_M`, `I_RE_A` (`iter_hxr.py:39, 258`) | `m`, `A` | `R_RE_M = 0.25 m` | Dimensionally exact (`[C][m/s][m^-3][m^2] = A`) |

---

## 4. Data Transformations & Assumptions

| Transformation | Location | Method & Assumption | Potential Information Loss / Risk |
|---|---|---|---|
| **Energy bin width** | `iter_hxr.py:198, 224, 226`; `iter_ml_data.py:61` | `np.gradient(...)` | Uses 1st-order one-sided difference at grid endpoints |
| **REDF rebinning** | `iter_reconstruct.py:54–58`; `iter_ml_data.py:81–85`; `iter_testcases.py:108–109` | Cumulative linear interpolation (`np.diff(np.interp(...))`) | Conserves total counts within `[rec_edges[0], rec_edges[-1]]`; discards `< 0.44 MeV` and `> 30.06 MeV` |
| **Low-energy extrapolation** | `iter_hxr.py:235–242`; `iter_ml_data.py:159–162` | Prepends constant density equal to lowest visible bin down to `e_floor = 0.05 MeV` | Replaces true `< 0.5 MeV` shape; `iter_ml_data.py:161` uses this even when true `E_FINE` (`0.1–35 MeV`) is known |
| **Blind-bin masking** | `iter_hxr.py:326–333` | Slices `h[:, first:]` (`h.sum(axis=0) > 0`), fills `:first` with `res.x[0]` | Prevents `smooth_121` drain; assumes no interior dead columns |
| **Visible-region scoring** | `iter_testcases.py:47, 63, 110, 116` | Scores `k > 0.6 MeV` (`VISIBLE_MEV`) | Excludes `0.50 MeV` blind bin and `0.50–0.60 MeV` edge |
| **Duplicate-shape dedup** | `iter_testcases.py:102–107` | Skips testcases with `allclose(meas / meas.sum(), other)` | Reports 1 row for all 9 cases if normalized shapes match |
| **Noise truncation** | `iter_hxr.py:291–304`; `iter_ml_data.py:51, 180–182` | Default plain Poisson (`paper_noise=False`); `--paper-noise` zeroes `lam < 1` | `paper_noise=True` destroys high-energy tail counts |

---

## 5. Dataset Limitations & Classified Findings

### Confirmed Facts / Verified Details
1. **Unit conversions in `scripts/iter_testcases.py:59, 76–79`:** `eV -> MeV` (`1e-6`), `cm^-3 eV^-1 -> m^-3 MeV^-1` (`1e12`), `cm^-3 -> m^-3` (`1e6`), and `Zeff*ne / (2.5*1e20)` scaling are algebraically consistent.
2. **Conservation in cumulative rebinning (`iter_ml_data.py:81–85`, `iter_testcases.py:108–109`):** `np.diff(np.interp(...))` on cumulative integrals conserves total particle number inside the target edge range.

### Confirmed Issues & Limitations
1. **All ITER inputs absent locally:** `data/iter_hxr/`, `../testcases/`, `data/processed/iter_ml/`, and `notes/papers/` are missing locally, blocking empirical verification of `D_det` normalization and supervisor spectra.
2. **Grid-step assumptions:** `iter_testcases.py:60` (`de = e[1] - e[0]`) and `iter_hxr.py:237` (`extrapolate_low_energy`) assume uniform energy grids; `iter_ml_data.py:129` hard-codes `0.1` MeV in the avalanche Jacobian.
3. **Zero-spectrum hazards:** `NO_RE.txt` is skipped in `iter_testcases.py:89` (`if rate > 0`), and `redf_metrics` / `simulate_counts` divide by zero if passed an all-zero spectrum (`iter_hxr.py:254–255, 301`).

### Potential Issues & Unknowns
1. **Unverified `detector_response.csv` conventions:** Row-sum normalization, energy-bin boundary definitions, and `raw[0, 0]` header semantics cannot be verified without the file.
2. **Unknown `../testcases/` provenance:** Simulation vs. experiment, flux vs. density, electron–electron bremsstrahlung (`Zeff` vs `Zeff+1`), pitch angle, and meaning of `GmaC` remain undocumented (`ITER_UPDATE.md:107–111`).
3. **Two coexisting `100×100` vs `256×256` vs `6100×599` data worlds:** Legacy `100×100` files in `data/processed/` remain tracked alongside `ITER` (`256×256`) and `ADITYA-U` (`6100×599`) code.

# ITER runaway-electron work: update for Aditya

Branch **`iter-redf-v2`** (on `falak-fork`), as of 13 December 2026. **Status: EXPERIMENTAL**, synthetic ITER configuration, not ADITYA-U.

The ML training (data, retraining, uncertainty) is yours now. Everything else is in the state described below. Background and older numbers: [`docs/ITER_REDF_RECONSTRUCTION.md`](docs/ITER_REDF_RECONSTRUCTION.md).

## 1. The task

Measured X-ray spectrum in, runaway electron distribution (REDF) out, for the ITER hard X-ray monitor:

```
y  =  D · R_B · f  +  noise
```

| Symbol | Meaning | Where it comes from |
|---|---|---|
| y | measured spectrum, 256 channels, 0.5–30 MeV | professor's files, or simulated |
| D | detector response: photon energy → detector channel | professor (`hxr_forward_response.csv` = our `data/iter_hxr/detector_response.csv`, byte-identical) |
| R_B | electron energy → photons reaching the detector | **not supplied, rebuilt by us** (`src/iter_hxr.py`) |
| f | REDF, electrons per m³ per MeV | what we reconstruct |

The professor may think `hxr_forward_response.csv` is the whole h. It is only D. Inverting y with D alone gives back the photon spectrum, not the electrons: mean energy comes out 70–85 % low (`results/iter/d_only_vs_full.png`).

## 2. What changed on `iter-redf-v2`

| Commit | Change |
|---|---|
| `1b4ca8b` | **New R_B** = C · β · 3BN(a) · boosted dipole, gyro-averaged, line of sight at 90° to B. One constant C ≈ 4.08e-10, no efficiency curve. **Avalanche fix:** the pitch distribution is kept at each energy, not averaged (avalanche error 26 % → 2.5 %). The 0.50 MeV bin (zero sensitivity) is left out of ML-EM. |
| `83941f3` | R_B is averaged across each electron-energy bin (removed a 9 % bias for soft spectra). `scripts/iter_testcases.py` makes X-ray spectra for the professor's new RE test cases and inverts them. |
| `1939334` | **E_max fix.** ML-EM smooths every 100 iterations (was 20). Simulated noise is plain Poisson in every channel (was: zero channels with < 1 expected count, the paper's recipe). Professor's reference plasma for the old cases: Zeff 2.5, ne 1e20 m⁻³. |
| (this update) | `src/iter_ml_data.py` uses plain Poisson noise too (`GeneratorConfig.paper_noise=False`). |

### Why the noise change matters for you

The paper's recipe deletes the high-energy tail channels and tells the model there are no fast electrons there. It made ML-EM's E_max 32 % low on the avalanche at 1e5 counts (−5.6 % with plain Poisson). The old setting of smoothing every 20 iterations looked best only because its upward bias cancelled that. **Any ML model trained on the old datasets learned under the old noise.** The recipe is still available (`simulate_counts(..., paper_recipe=True)`, `--paper-noise`) for comparing with the paper's tables.

## 3. Current results

### R_B against the professor's four spectra

Constant held out (fitted on the other three cases). The formula itself was chosen on these same four cases.

| Case | Max error, measured spectrum | Total rate, ours / his |
|---|---|---|
| Bump | 1.7 % | 1.009 |
| Mono | 0.1 % | 0.999 |
| Gauss | 0.4 % | 1.001 |
| Avalanche | 2.5 % | 1.020 |

### ML-EM (the baseline your ML has to beat)

% error, pitch 0.1 rad assumed, plain Poisson noise, mean of 10 noise draws (`results/iter/iter_reconstruction.md`):

| Case | Counts | E_max | Beam energy | n_RE | I_RE |
|---|---|---|---|---|---|
| Bump | 1e4 / 1e5 / 1e6 | +5.3 / +0.3 / +1.2 | −0.7 / −1.1 / −1.0 | −8.7 / −9.7 / −10.7 | −6.6 / −7.4 / −8.3 |
| Mono | 1e4 / 1e5 / 1e6 | +1.7 / +0.4 / +1.0 | −0.9 / −0.4 / 0.0 | +2.0 / −0.1 / 0.0 | +1.4 / −0.1 / 0.0 |
| Gauss | 1e4 / 1e5 / 1e6 | −13.6 / −4.7 / +1.2 | −0.9 / −0.5 / 0.0 | +0.1 / −0.2 / −0.1 | −0.1 / −0.2 / −0.1 |
| Avalanche | 1e4 / 1e5 / 1e6 | −10.2 / −5.6 / −4.8 | +7.8 / +4.1 / +3.1 | +6.0 / +5.9 / +5.2 | +6.5 / +6.2 / +5.6 |

ITER requirement: E_max within 20 %, I_RE within 30 %, every 10 ms. All cases meet it at every count level.

Known limits:
- The avalanche E_max cannot beat −4.8 %: its electrons reach 35 MeV and the grid stops at 30 MeV. Extending the grid makes it worse.
- Bump n_RE is ~10 % low: most of that comes from electrons below the 0.5 MeV threshold, which are filled in with the lowest visible bin (the paper's rule).
- Smoothing still spreads sharp cut-offs upward a little: +12 to +14 % E_max on the professor's 2.5 MeV test cases.

### Professor's new RE test cases (`../testcases/`, outside the repo)

Nine RE distributions (1 eV–2.5 MeV, density in cm⁻³ eV⁻¹) plus `NO_RE`. Zeff and ne (cm⁻³) are in each file name. Above 30 keV all nine tails have the same shape, so there is one shape to test. ML-EM above 0.6 MeV at 1e5 counts: density +0.7 %, beam energy +0.8 %, E_max +13.1 %. Count rates run from 15.6 to 81,300 counts/s (`results/iter/testcases/testcases.md`). These X-rays are made and inverted with our own R_B, so they test ML-EM, not R_B.

## 4. How to run

The supervisor's data is git-ignored. Copy `data/iter_hxr/` (detector response + four case folders) from Falak before anything else.

```bash
python3 -m unittest tests.test_iter_hxr tests.test_iter_ml tests.test_iter_ml_uncertainty   # 27 tests
python3 scripts/iter_validate_rb.py          # R_B vs the four spectra -> results/iter/rb_validation.md
python3 scripts/iter_reconstruct.py          # ML-EM benchmark -> results/iter/iter_reconstruction.md
python3 scripts/iter_reconstruct.py --paper-noise   # same, paper's noise recipe
python3 scripts/iter_testcases.py            # professor's RE test cases -> results/iter/testcases/
```

## 5. ML: what is stale and what to do

**Stale (built with the old R_B, old noise, old ML-EM):** the trained ensemble in `results/iter/ml/`, the uncertainty calibration `results/iter/ml/uncertainty_calibration.json`, and every ML number in `docs/ITER_REDF_RECONSTRUCTION.md` (ML vs ML-EM, avalanche fix table, coverage table).

The ML code is already ported to the new R_B API and its tests pass, so the pipeline should run as is:

```bash
python3 scripts/iter_make_dataset.py         # 40k/4k/4k samples -> data/processed/iter_ml/ (new R_B, plain Poisson)
python3 scripts/iter_train_ml.py --seeds 0 1 2 3 4
python3 scripts/iter_eval_ml.py              # ML vs ML-EM -> results/iter/ml_vs_mlem.md
python3 scripts/iter_calibrate_uncertainty.py
```

Suggestions, not decisions:
- **Efficiency jitter.** `GeneratorConfig.eta_jitter = 0.05` was sized for the old ~7 % R_B mismatch. The new mismatch is ≤ 2.5 %, so 0.05 is generous; keep it unless it costs accuracy.
- **Pitch range.** 1D families draw pitch from 0.05–0.25 rad. The signal changes < 5 % between 0.05 and 0.2 rad but +35–45 % at 0.5 rad. Widen the range if the professor says pitch can be large.
- **Add the professor's shape.** His test cases end sharply at 2.5 MeV with most electrons at low energy, unlike the paper's families. Adding a family like that would help the ML on his data.
- **Benchmark against the new ML-EM** (smooth every 100, plain Poisson). The old ML-vs-ML-EM comparison flattered ML, because ML-EM was then handicapped by the noise recipe.
- Score against true totals, not an extrapolated truth, where the generator knows them.
- Per the project rules, an ML model only counts as an improvement if it beats ML-EM on the same inputs and metrics, and stays physics-consistent (H·x ≈ y, non-negative).

## 6. Open questions with the professor

1. Does his code include electron–electron bremsstrahlung? It sets whether emission scales as ne·Zeff or ne·(Zeff+1).
2. Is a small pitch (≤ 0.2 rad) right for the new cases?
3. Can he send an X-ray spectrum from his own code for one new case? That would be the first independent check of R_B.
4. Does he have the full h (REDF → measured spectrum)? If so we would use it directly and drop our R_B.
5. Is the identical tail shape in all nine cases intended? Flux or density? What is GmaC?

Answered: old cases Zeff 2.5, ne 1e20 m⁻³; new cases take Zeff and ne (cm⁻³) from the file name.

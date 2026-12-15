# R_B validation against supervisor spectra

Model: C * beta * 3BN(a) * boosted dipole, gyro-averaged, line of sight perpendicular to B, each case's own pitch distribution at each energy. One constant C, calibrated on the other three cases (held out).

| Case | thin-target median err | max err | measured-spectrum median err | max err | total rate model / supervisor | held-out C |
|---|---|---|---|---|---|---|
| A_bump | 0.1% | 2.3% | 0.1% | 1.7% | 1.009 | 4.0762e-10 |
| B_mono | 0.1% | 0.2% | 0.1% | 0.1% | 0.999 | 4.0751e-10 |
| C_gauss | 0.1% | 1.0% | 0.1% | 0.4% | 1.001 | 4.0753e-10 |
| D_avalanche | 0.0% | 3.3% | 0.0% | 2.5% | 1.020 | 4.0781e-10 |

Caveats:
- The formula was selected by comparing candidates on these same four cases. Only C is held out.
- The remaining error (up to 3.3 %, at low photon energy and in the avalanche) is unexplained.

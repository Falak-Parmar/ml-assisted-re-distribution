# X-ray spectra for the professor's test cases

ITER detector response, pitch 0.1 rad. Rates assume the R_B constant belongs to a plasma with thermal ne = 1e+20 m^-3 and Zeff = 2.5; they scale as 1 / (ne_ref * Zeff_ref).

| Case | REs above 0.5 MeV (m^-3) | photons entering detector /s | measured counts /s | time for 1e5 counts |
|---|---|---|---|---|
| NO_RE | 0.00e+00 | 0.00e+00 | 0.00e+00 | never |
| RE_Zeff1_ne0.1e13_te500_GmaC10 | 2.64e+16 | 1.01e+03 | 7.21e+02 | 1.4e+02 s |
| RE_Zeff1_ne0.5e13_te500_GmaC10 | 1.32e+17 | 2.53e+04 | 1.80e+04 | 5.5 s |
| RE_Zeff1_ne1e13_te500_GmaC10 | 2.64e+17 | 1.01e+05 | 7.21e+04 | 1.4 s |
| RE_Zeff1_ne1e13_te500_GmaC20 | 9.44e+15 | 3.63e+03 | 2.58e+03 | 39 s |
| RE_Zeff1_ne1e13_te500_GmaC30 | 3.27e+14 | 1.26e+02 | 8.95e+01 | 1.1e+03 s |
| RE_Zeff2_ne0.5e13_te500_GmaC30 | 5.72e+13 | 2.20e+01 | 1.56e+01 | 6.4e+03 s |
| RE_Zeff2_ne1e13_te500_GmaC10 | 1.49e+17 | 1.14e+05 | 8.13e+04 | 1.2 s |
| RE_Zeff3_ne1e13_te500_GmaC10 | 9.80e+16 | 1.13e+05 | 8.05e+04 | 1.2 s |
| RE_Zeff3_ne1e13_te500_GmaC20 | 2.11e+15 | 2.44e+03 | 1.73e+03 | 58 s |

ML-EM error above 0.6 MeV, mean +- std over 10 noise draws. One entry per distinct spectrum shape (at equal counts, cases with the same shape give the same errors):

| Case | counts | E_max true (MeV) | E_max | beam energy | RE density |
|---|---|---|---|---|---|
| RE_Zeff1_ne0.1e13_te500_GmaC10 | 1e+04 | 2.47 | +11.7 ± 7.4% | +0.8 ± 1.6% | +1.1 ± 3.0% |
| RE_Zeff1_ne0.1e13_te500_GmaC10 | 1e+05 | 2.47 | +13.1 ± 2.0% | +0.8 ± 0.4% | +0.7 ± 0.6% |
| RE_Zeff1_ne0.1e13_te500_GmaC10 | 1e+06 | 2.47 | +14.1 ± 0.0% | +0.8 ± 0.1% | +0.8 ± 0.2% |

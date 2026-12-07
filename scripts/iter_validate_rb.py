"""Validate the rebuilt bremsstrahlung transport model R_B against the supervisor's spectra.

Writes results/iter/rb_validation.md and results/iter/rb_validation.png.
EXPERIMENTAL: ITER HXR-monitor configuration (Patel et al. 2023), synthetic data.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.iter_hxr import CASES, calibrate_constant, case_kernel, load_case, load_detector_response

OUT = Path(__file__).resolve().parents[1] / "results" / "iter"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    cases = [load_case(n) for n in CASES]
    k, det = load_detector_response()

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    ax_res = axes[0, 0]
    ax_res.set_xscale("log")
    ax_res.axhline(0, color="k", lw=0.5)
    ax_res.set_xlabel("photon energy (MeV)")
    ax_res.set_title("thin target: model / supervisor - 1 (%)")

    lines = ["# R_B validation against supervisor spectra", "",
             "Model: C * beta * 3BN(a) * boosted dipole, gyro-averaged, line of sight perpendicular to B, "
             "each case's own pitch distribution at each energy. One constant C, calibrated on the other "
             "three cases (held out).", "",
             "| Case | thin-target median err | max err | measured-spectrum median err | max err | total rate model / supervisor | held-out C |",
             "|---|---|---|---|---|---|---|"]
    panels = [axes[0, 1], axes[0, 2], axes[1, 1], axes[1, 2]]
    for c, ax in zip(cases, panels):
        tm = calibrate_constant([o for o in cases if o is not c])
        thin_model = tm.constant * ((c.u * np.gradient(c.e_re)) @ case_kernel(c))
        meas_model = (thin_model * np.gradient(c.k)) @ det
        sel_t = c.thin > c.thin.max() * 1e-8
        sel_m = c.meas_per_bin > c.meas_per_bin.max() * 1e-6
        et = np.abs(thin_model[sel_t] / c.thin[sel_t] - 1)
        em = np.abs(meas_model[sel_m] / c.meas_per_bin[sel_m] - 1)
        lines.append(f"| {c.name} | {100 * np.median(et):.1f}% | {100 * et.max():.1f}% | "
                     f"{100 * np.median(em):.1f}% | {100 * em.max():.1f}% | "
                     f"{meas_model.sum() / c.meas_per_bin.sum():.3f} | {tm.constant:.4e} |")
        ax_res.plot(c.k[sel_t], 100 * (thin_model[sel_t] / c.thin[sel_t] - 1), label=c.name)
        ax.semilogy(c.k, c.meas_per_bin, label="supervisor (measured)")
        ax.semilogy(c.k, meas_model, "--", label="our R_B + their D")
        ax.set_ylim(c.meas_per_bin.max() * 1e-8, c.meas_per_bin.max() * 3)
        ax.set_title(c.name)
        ax.set_xlabel("deposited energy (MeV)")
        ax.legend(fontsize=8)
    ax_res.legend(fontsize=8)
    axes[1, 0].axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "rb_validation.png", dpi=150)

    lines += ["", "Caveats:",
              "- The formula was selected by comparing candidates on these same four cases. Only C is held out.",
              "- The remaining error (up to 3.3 %, at low photon energy and in the avalanche) is unexplained."]
    (OUT / "rb_validation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

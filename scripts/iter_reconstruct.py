"""Reproduce the REDF reconstruction of Patel et al., Phys. Scr. 98, 085604 (2023), fig. 16 / tables 2-3.

For each supervisor test case (A bump, B mono, C Gaussian, D avalanche):
  supervisor's noise-free measured spectrum (their own forward model)
  -> scale to N total counts, Poisson noise in every bin (``--paper-noise``: first drop bins < 1 count, paper section 5)
  -> ML-EM + smoothing with our operator h_T = R_B * D (R_B matches their generator to about 3 % or better)
  -> E_RE^max, beam energy, n_RE, I_RE; mean +- std over Monte-Carlo noise draws.

Writes results/iter/iter_reconstruction.md and results/iter/iter_fig16.png (``_paper_noise`` suffix with the flag).
EXPERIMENTAL: ITER configuration, synthetic data only.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.iter_hxr import (
    CASES,
    ITERReconConfig,
    calibrate_constant,
    case_kernel,
    extrapolate_low_energy,
    forward_operator,
    load_case,
    load_detector_response,
    reconstruct_redf,
    redf_metrics,
    simulate_counts,
)

OUT = Path(__file__).resolve().parents[1] / "results" / "iter"
OUT.mkdir(parents=True, exist_ok=True)

COUNT_LEVELS = [1e4, 1e5, 1e6]
N_SEEDS = 10
FIG_COUNTS = 1e5
CONFIG = ITERReconConfig()
METRICS = [("E_max_MeV", "E_RE^max"), ("beam_energy_MeV_m3", "beam energy"), ("n_RE_m3", "n_RE"), ("I_RE_A", "I_RE")]
# Paper tables 2-3 (% deviation, count level not stated; their D is a different avalanche REDF)
PAPER = {"A_bump": (2.26, 2.39), "B_mono": (3.21, 2.85), "C_gauss": (9.71, 1.41), "D_avalanche": (19.92, 3.47)}


def rebin_truth(case, edges: np.ndarray) -> np.ndarray:
    """True RE density per reconstruction bin (m^-3)."""
    cum = np.concatenate([[0.0], np.cumsum(case.u * np.gradient(case.e_re))])
    e_edges = np.concatenate([[case.e_re[0] - 0.05], case.e_re + 0.05])
    return np.diff(np.interp(edges, e_edges, cum))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--paper-noise", action="store_true", help="zero bins with < 1 expected count first (paper recipe)")
    args = ap.parse_args()
    tag = "_paper_noise" if args.paper_noise else ""
    cases = {n: load_case(n) for n in CASES}
    k, det = load_detector_response()
    t_rec = k.copy()
    dt = float(t_rec[1] - t_rec[0])
    edges = np.concatenate([t_rec - dt / 2, [t_rec[-1] + dt / 2]])

    rows = []
    fig, axes = plt.subplots(4, 2, figsize=(12, 15))
    for ci, (name, case) in enumerate(cases.items()):
        truth = redf_metrics(case.e_re, case.u * np.gradient(case.e_re))
        rate = case.meas_per_bin
        # constant from the other three cases only
        transport = calibrate_constant([c for n, c in cases.items() if n != name])
        operators = {"0.1 rad": forward_operator(t_rec, transport, det, pitches=np.array([CONFIG.pitch_rad]))}
        if len(case.theta) > 1:  # reference only: the true pitch is not known in an experiment
            operators["true"] = forward_operator(t_rec, transport, det, kernel_fn=lambda t, c=case: case_kernel(c, t))
        for (pitch, h), n_counts in itertools.product(operators.items(), COUNT_LEVELS):
            live = n_counts / rate.sum()
            rng = np.random.default_rng(1000 + ci)
            samples, mets = [], []
            for _ in range(N_SEEDS):
                x, _ = reconstruct_redf(simulate_counts(rate, n_counts, rng, paper_recipe=args.paper_noise), h, t_rec, live, CONFIG)
                samples.append(x)
                e, n = extrapolate_low_energy(t_rec, x, CONFIG.e_floor_mev)
                m = redf_metrics(e, n)
                mets.append([100 * (m[key] / truth[key] - 1) for key, _ in METRICS])
            mets = np.array(mets)
            rows.append((name, pitch, n_counts, live, truth, mets.mean(0), mets.std(0, ddof=1)))

            if n_counts == FIG_COUNTS and pitch == "0.1 rad":
                s = np.array(samples) / dt  # m^-3 MeV^-1
                mu, sd = s.mean(0), s.std(0, ddof=1)
                ref = rebin_truth(case, edges) / dt
                for ax, log in ((axes[ci, 0], True), (axes[ci, 1], False)):
                    ax.plot(t_rec, ref, "b-", lw=1.5, label="test REDF")
                    ax.plot(t_rec, mu, "r--", lw=1.2, label=f"reconstructed (mean of {N_SEEDS})")
                    ax.fill_between(t_rec, np.clip(mu - sd, 1e-30, None), mu + sd, color="r", alpha=0.2, label=r"$\pm1\sigma$")
                    ax.axvline(truth["E_max_MeV"], color="k", ls=":", lw=1, label=r"$E_{RE}^{max}$ (test)")
                    ax.set_xlabel("RE energy (MeV)")
                    ax.set_ylabel(r"U(E) [m$^{-3}$ MeV$^{-1}$]")
                    if log:
                        ax.set_yscale("log")
                        ax.set_ylim(ref.max() * 1e-5, ref.max() * 5)
                    ax.set_title(f"{name}  ({'log' if log else 'linear'}, {FIG_COUNTS:.0e} counts)")
                axes[ci, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"iter_fig16{tag}.png", dpi=150)
    plt.close(fig)

    lines = [
        "# ITER HXR monitor - REDF reconstruction (Patel et al. 2023 method)",
        "",
        f"Generated by `scripts/iter_reconstruct.py{' --paper-noise' if args.paper_noise else ''}`. Config: {CONFIG}. "
        f"{N_SEEDS} noise draws per row ({'paper recipe: bins < 1 expected count zeroed, then Poisson' if args.paper_noise else 'plain Poisson in every bin'}); "
        "values are % deviation from the test REDF (mean +- std).",
        "Input spectra are the supervisor's (their forward model); reconstruction uses our R_B "
        "(3BN(a) x boosted dipole, constant from the other three cases) x their D. The formula was identified on these "
        "same cases and matches their generator to about 3 % or better, so this is close to an inverse crime: errors here are method "
        "and noise errors, not real-world model errors. Rows marked `true` use the true pitch at each energy (reference only).",
        "",
        "| Case | pitch used | counts | live time at 10 kA (s) | E_RE^max test (MeV) | E_RE^max | beam energy | n_RE | I_RE |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, pitch, n_counts, live, truth, mean, std in rows:
        cells = " | ".join(f"{m:+.1f} ± {s:.1f}%" for m, s in zip(mean, std))
        lines.append(f"| {name} | {pitch} | {n_counts:.0e} | {live:.1f} | {truth['E_max_MeV']:.2f} | {cells} |")
    lines += [
        "",
        "Truth: I_RE = " + ", ".join(f"{n} {redf_metrics(c.e_re, c.u * np.gradient(c.e_re))['I_RE_A'] / 1e3:.1f} kA"
                                    for n, c in cases.items()) + " (paper: 10 kA beam).",
        "",
        "Paper tables 2-3 (% deviation, count level not stated): "
        + ", ".join(f"{n}: E_max {a}%, beam energy {b}%" for n, (a, b) in PAPER.items())
        + ". The paper's case D uses different avalanche parameters (E_max 9.3 MeV vs 31.5 MeV here).",
        "",
        "ITER requirement (paper table 1): E_max within 20 %, I_RE within 30 %, every 10 ms.",
    ]
    (OUT / f"iter_reconstruction{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""X-ray spectra for the professor's runaway-electron test cases (received 2026-12-08), and their inversion.

Input: a folder with RE_energy.txt (eV), NO_RE.txt and RE_Zeff*_ne*_te*_GmaC*.txt (density, cm^-3 eV^-1).
  REDF -> R_B (src/iter_hxr.py) -> supervisor's ITER detector response -> measured spectrum -> ML-EM -> REDF

Bremsstrahlung scales with the target plasma, sum(n_i Z_i^2) = ne * Zeff. The constant in R_B was
calibrated on spectra made for one reference plasma: Zeff = 2.5 and thermal density ne = 1e20 m^-3
(professor, 2026-12-12; this replaces Zeff = 2 from Patel et al. 2023 and 6e19 from 2026-12-09). ``--ne-ref`` sets that density. It changes every absolute rate by the same factor, not the shapes.

The same R_B makes and inverts the spectra, so this tests ML-EM, not R_B.
Writes results/iter/testcases/. EXPERIMENTAL.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.iter_hxr import (
    CASES,
    DEFAULT_PITCH_RAD,
    REPO,
    calibrate_constant,
    forward_operator,
    gyro_kernel,
    load_case,
    load_detector_response,
    reconstruct_redf,
    redf_metrics,
    simulate_counts,
)

OUT = REPO / "results" / "iter" / "testcases"
ZEFF_REF = 2.5
COUNT_LEVELS = (1e4, 1e5, 1e6)
N_SEEDS = 10
VISIBLE_MEV = 0.6  # REDF is compared from the first RE bin centred above this energy


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", nargs="?", type=Path, default=REPO.parent / "testcases")
    ap.add_argument("--pitch", type=float, default=DEFAULT_PITCH_RAD, help="RE pitch angle, rad")
    ap.add_argument("--ne-ref", type=float, default=1e20, help="thermal density behind the R_B constant, m^-3")
    args = ap.parse_args()

    k, det = load_detector_response()
    dk = np.gradient(k)
    tm = calibrate_constant([load_case(n) for n in CASES])
    e = np.loadtxt(args.folder / "RE_energy.txt") * 1e-6  # MeV
    de = float(e[1] - e[0])
    kern = gyro_kernel(e, k, np.array([args.pitch])) * tm.constant
    h = forward_operator(k, tm, det, pitches=np.array([args.pitch]))
    dt = float(k[1] - k[0])
    vis = k > VISIBLE_MEV

    lines = [
        "# X-ray spectra for the professor's test cases",
        "",
        f"ITER detector response, pitch {args.pitch} rad. Rates assume the R_B constant belongs to a plasma with "
        f"thermal ne = {args.ne_ref:.0e} m^-3 and Zeff = {ZEFF_REF}; they scale as 1 / (ne_ref * Zeff_ref).",
        "",
        "| Case | REs above 0.5 MeV (m^-3) | photons entering detector /s | measured counts /s | time for 1e5 counts |",
        "|---|---|---|---|---|",
    ]
    spectra = {}
    for path in [args.folder / "NO_RE.txt", *sorted(args.folder.glob("RE_Z*.txt"))]:
        u = np.loadtxt(path) * 1e12  # cm^-3 eV^-1 -> m^-3 MeV^-1
        m = re.match(r"RE_Zeff([\d.]+)_ne([\d.]+e\d+)_", path.name)
        zeff, ne = (float(m[1]), float(m[2]) * 1e6) if m else (1.0, 1e19)  # names give ne in cm^-3; NO_RE: no signal either way
        target = zeff * ne / (ZEFF_REF * args.ne_ref)
        thin = target * (u * de) @ kern  # photons/s/MeV
        meas = (thin * dk) @ det  # counts/s per bin
        folder = OUT / path.stem
        folder.mkdir(parents=True, exist_ok=True)
        np.savetxt(folder / "thin_target_spectrum.csv", np.c_[k, thin], delimiter=",", header="E_MeV,photons_per_s_per_MeV")
        np.savetxt(folder / "measured_spectrum.csv", np.c_[k, meas / dk, meas], delimiter=",",
                   header="E_MeV,counts_per_s_per_MeV,counts_per_s_per_bin")
        rate = meas.sum()
        wait = f"{1e5 / rate:.2g} s" if rate > 0 else "never"
        lines.append(f"| {path.stem} | {u[e > 0.5].sum() * de:.2e} | {(thin * dk).sum():.2e} | {rate:.2e} | {wait} |")
        if rate > 0:
            spectra[path.stem] = (u, target, thin, meas)

    # Inversion
    edges = np.concatenate([k - dt / 2, [k[-1] + dt / 2]])
    lines += ["", f"ML-EM error above {VISIBLE_MEV} MeV, mean +- std over {N_SEEDS} noise draws. "
              "One entry per distinct spectrum shape (at equal counts, cases with the same shape give the same errors):", "",
              "| Case | counts | E_max true (MeV) | E_max | beam energy | RE density |", "|---|---|---|---|---|---|"]
    keys = ("E_max_MeV", "beam_energy_MeV_m3", "n_RE_m3")
    fig_data = None
    seen: list[np.ndarray] = []
    for name, (u, target, thin, meas) in spectra.items():
        shape = meas / meas.sum()
        if any(np.allclose(shape, other, rtol=1e-6, atol=1e-12) for other in seen):
            continue
        seen.append(shape)
        cum = np.concatenate([[0.0], np.cumsum(u * de)])
        x_true = np.diff(np.interp(edges, np.concatenate([[e[0] - de / 2], e + de / 2]), cum))
        truth = redf_metrics(k[vis], x_true[vis])
        for n_counts in COUNT_LEVELS:
            rng = np.random.default_rng(0)
            live = n_counts / meas.sum()
            rec = np.array([reconstruct_redf(simulate_counts(meas, n_counts, rng), h * target, k, live)[0]
                            for _ in range(N_SEEDS)])
            err = np.array([[100 * (redf_metrics(k[vis], r[vis])[q] / truth[q] - 1) for q in keys] for r in rec])
            cells = " | ".join(f"{a:+.1f} ± {b:.1f}%" for a, b in zip(err.mean(0), err.std(0, ddof=1)))
            lines.append(f"| {name} | {n_counts:.0e} | {truth['E_max_MeV']:.2f} | {cells} |")
            if fig_data is None and n_counts == 1e5:
                fig_data = (name, thin, meas / dk, e, u, rec / dt)

    plot(k, vis, *fig_data, n_same=len(spectra) if len(seen) == 1 else 1)
    (OUT / "testcases.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot(k, vis, name, thin, meas, e, u, rec, n_same) -> None:
    blue, orange, ink, muted = "#257de0", "#f47230", "#191919", "#666666"
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8))
    a.semilogy(k, np.where(thin > 0, thin, np.nan), color=blue, lw=2, label="photons entering the detector")
    a.semilogy(k, np.where(meas > 0, meas, np.nan), color=orange, lw=2, label="measured (deposited energy)")
    a.set(xlim=(0.5, 3), ylim=(thin.max() * 1e-5, thin.max() * 3), xlabel="X-ray energy (MeV)",
          ylabel="rate per second per MeV", title="Calculated X-ray spectrum")
    mu, sd = rec.mean(0)[vis], rec.std(0, ddof=1)[vis]
    q = e > 0.05
    b.semilogy(e[q], u[q], color=blue, lw=2, label="supplied REDF")
    b.semilogy(k[vis], mu, color=orange, lw=2, ls="--", label="ML-EM from X-rays, 1e5 counts")
    b.fill_between(k[vis], np.clip(mu - sd, 1e-30, None), mu + sd, color=orange, alpha=0.2, lw=0)
    b.axvspan(0, 0.5, color=muted, alpha=0.1, lw=0)
    b.text(0.25, 0.04, "below\ndetector\nthreshold", transform=b.get_xaxis_transform(), ha="center", color=muted, fontsize=8)
    b.set(xlim=(0, 3.5), ylim=(np.interp(2.5, e, u) * 1e-2, u[q].max() * 2), xlabel="electron energy (MeV)",
          ylabel=r"electrons (m$^{-3}$ MeV$^{-1}$)", title="Electron distribution")
    for ax in (a, b):
        ax.legend(frameon=False, fontsize=9, labelcolor=ink, loc="upper right")
        ax.grid(color=muted, alpha=0.15, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    note = f" (all {n_same} RE cases have this shape)" if n_same > 1 else ""
    fig.suptitle(name + note, fontsize=11, color=muted)
    fig.tight_layout()
    fig.savefig(OUT / "testcases.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

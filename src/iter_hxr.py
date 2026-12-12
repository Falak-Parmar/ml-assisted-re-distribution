"""ITER HXR-monitor forward model and REDF reconstruction (Patel et al., Phys. Scr. 98, 085604, 2023).

Chain (paper eqs. 1-4):
    U(E')  --R_B-->  photons entering the detector  --D_det-->  measured counts
    R(E', E) = R_B(E', E'') * D_det(E'', E)

What comes from the supervisor (data/iter_hxr/): D_det (256 x 256, 0.5-30 MeV,
0.5 MeV threshold already applied), four test REDFs with their thin-target and
measured spectra.

What we rebuild: R_B. It is not supplied as a matrix, but their thin-target spectra follow
    R_B(E', E'') = C * beta(E') * S(E', E'') * <A(beta, cos psi)>_gyro,pitch
with S the Koch & Motz 3BN(a) cross-section, A a Lorentz-boosted dipole, a line of
sight perpendicular to B, and one constant C for all energies and cases. There is no
fitted efficiency curve. The form was found by comparing candidate formulas on the four
supervisor cases, so it is an identification of their generator, not independent physics.
Residuals: at most 3.3 %, largest at low photon energy (see scripts/iter_validate_rb.py).

EXPERIMENTAL / RESEARCH CODE: synthetic ITER configuration, not ADITYA-U.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = REPO / "data" / "iter_hxr"

ME_MEV = 0.51099895
E_CHARGE = 1.602176634e-19
C_LIGHT = 2.99792458e8
MEV_TO_J = 1.602176634e-13

# Paper geometry (section 2)
R_RE_M = 0.25  # RE beam radius
MAJOR_RADIUS_M = 6.2

# Paper labels (fig. 16) -> supervisor folders
CASES = {
    "A_bump": "bump",
    "B_mono": "Mono",
    "C_gauss": "Gauss",
    "D_avalanche": "ava",
}
DEFAULT_PITCH_RAD = 0.1  # pitch used for the 1D cases in the supervisor's files


@dataclass(frozen=True)
class ITERCase:
    name: str
    e_re: np.ndarray  # RE kinetic energy grid, MeV
    u: np.ndarray  # REDF, m^-3 MeV^-1
    theta: np.ndarray  # pitch-angle grid, rad
    dens2d: np.ndarray  # RE density per (energy, pitch) bin, m^-3
    n_re: float
    k: np.ndarray  # photon / deposited-energy grid, MeV
    thin: np.ndarray  # photons s^-1 MeV^-1 entering the detector
    meas_per_mev: np.ndarray  # counts s^-1 MeV^-1
    meas_per_bin: np.ndarray  # counts s^-1 per bin


def load_detector_response(data_dir: Path = DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Return (k grid, D) with ``D[j, m]`` = probability that a photon in bin j deposits in bin m."""
    raw = np.loadtxt(data_dir / "detector_response.csv", delimiter=",")
    k_cols, k_rows, d = raw[0, 1:], raw[1:, 0], raw[1:, 1:]
    if not np.allclose(k_cols, k_rows):
        raise ValueError("Detector response grids differ between rows and columns")
    return k_rows, d


def load_case(name: str, data_dir: Path = DATA_DIR) -> ITERCase:
    folder = data_dir / CASES.get(name, name)
    redf = np.loadtxt(folder / "hxr_forward_REDF.csv", delimiter=",")
    thin = np.loadtxt(folder / "hxr_forward_thin_target_spectrum.csv", delimiter=",")
    meas = np.loadtxt(folder / "hxr_forward_measured_spectrum.csv", delimiter=",")
    z = np.load(folder / "hxr_forward_REDF_2D.npz")
    if not (np.allclose(thin[:, 0], meas[:, 0])):
        raise ValueError(f"{folder}: photon and measured grids differ")
    return ITERCase(
        name=name,
        e_re=redf[:, 0],
        u=redf[:, 1],
        theta=np.atleast_1d(z["theta"]),
        dens2d=np.atleast_2d(z["density_per_bin_m3"]).reshape(len(redf), -1),
        n_re=float(z["n_RE"]),
        k=thin[:, 0],
        thin=thin[:, 1],
        meas_per_mev=meas[:, 1],
        meas_per_bin=meas[:, 2],
    )


# ---------------------------------------------------------------------------
# Bremsstrahlung cross-section
# ---------------------------------------------------------------------------


def sigma_3bna(t_mev, k_mev) -> np.ndarray:
    """Koch & Motz 3BN(a) angle-integrated cross-section dsigma/dk, up to a constant factor.

    ``t_mev`` electron kinetic energy, ``k_mev`` photon energy. Zero for k >= T, clipped at 0.
    """
    t_mev, k_mev = np.broadcast_arrays(np.asarray(t_mev, float), np.asarray(k_mev, float))
    e0 = 1.0 + t_mev / ME_MEV
    k = k_mev / ME_MEV
    ok = k_mev < t_mev
    e = np.where(ok, e0 - k, 1.0)
    r = e / e0
    val = 4 / k * (1 + r**2 - 2 * r / 3) * (np.log(2 * e0 * e / k) - 0.5)
    return np.where(ok, np.clip(val, 0.0, None), 0.0)


def boosted_dipole(beta, cos_psi) -> np.ndarray:
    """Dipole pattern 3/(16 pi) (1 + cos^2) in the electron frame, boosted to the lab (integrates to 1)."""
    beta, c = np.asarray(beta, float), np.asarray(cos_psi, float)
    doppler = 1 - beta * c
    c_rest = (c - beta) / doppler
    return 3 / (16 * np.pi) * (1 + c_rest**2) * (1 - beta**2) / doppler**2


def beta_of(t_mev: np.ndarray) -> np.ndarray:
    return np.sqrt(1 - 1 / (1 + np.asarray(t_mev, float) / ME_MEV) ** 2)


def angular_factor(t: np.ndarray, pitches: np.ndarray, n_phi: int = 96) -> np.ndarray:
    """``A[i, j]``: gyro-averaged emission towards a line of sight perpendicular to B.

    For pitch angle ``theta`` and gyro-phase ``phi``, the angle psi between the electron
    velocity and the line of sight satisfies cos psi = sin(theta) cos(phi).
    """
    phi = (np.arange(n_phi) + 0.5) * np.pi / n_phi  # symmetric in phi -> [0, pi]
    beta = beta_of(np.atleast_1d(t))[:, None]
    return np.stack(
        [boosted_dipole(beta, np.sin(th) * np.cos(phi)[None, :]).mean(axis=1) for th in np.atleast_1d(pitches)],
        axis=1,
    )


def gyro_kernel(
    t: np.ndarray,
    k: np.ndarray,
    pitches: np.ndarray,
    weights: np.ndarray | None = None,
    n_phi: int = 96,
) -> np.ndarray:
    """``K[i, j] = beta(T_i) * S(T_i, k_j) * <A>_i``, averaged over gyro-phase and pitch.

    ``weights`` is either one pitch distribution for all energies, shape (n_pitch,), or
    one per energy, shape (n_t, n_pitch). Use the latter when pitch depends on energy.
    """
    t = np.atleast_1d(np.asarray(t, float))
    pitches = np.atleast_1d(np.asarray(pitches, float))
    w = np.ones(len(pitches)) if weights is None else np.asarray(weights, float)
    w = np.broadcast_to(w, (len(t), len(pitches)))
    ang = (angular_factor(t, pitches, n_phi) * w).sum(axis=1) / w.sum(axis=1)
    return (beta_of(t) * ang)[:, None] * sigma_3bna(t[:, None], np.asarray(k, float)[None, :])


def case_kernel(case: ITERCase, t: np.ndarray | None = None) -> np.ndarray:
    """Kernel using the case's own pitch distribution at each energy (default grid: its RE grid).

    Energy and pitch are correlated in the avalanche (mean pitch 0.51 rad at 0.5 MeV,
    0.10 rad at 30 MeV), so each energy row keeps its own pitch weights.
    """
    t = case.e_re if t is None else np.asarray(t, float)
    if len(case.theta) == 1:
        return gyro_kernel(t, case.k, case.theta)
    row_sum = case.dens2d.sum(axis=1)
    filled = row_sum > 0
    cond = case.dens2d[filled] / row_sum[filled, None]  # p(theta | E)
    weights = np.stack([np.interp(t, case.e_re[filled], col) for col in cond.T], axis=1)
    return gyro_kernel(t, case.k, case.theta, weights)


# ---------------------------------------------------------------------------
# Absolute constant and forward operator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TransportModel:
    k: np.ndarray
    constant: float  # thin-target photons/s/MeV per (m^-3 * kernel)


def calibrate_constant(cases: list[ITERCase], significance: float = 1e-8) -> TransportModel:
    """One constant C with C * sum_E density * K = thin(k).

    Mean log-ratio per case over bins with ``thin > significance * max(thin)``, then the
    mean over cases. Leave the case under test out of ``cases`` to avoid leakage.
    """
    logs = []
    for c in cases:
        model = (c.u * np.gradient(c.e_re)) @ case_kernel(c)
        good = (model > 0) & (c.thin > significance * c.thin.max())
        logs.append(np.log(c.thin[good] / model[good]).mean())
    return TransportModel(k=cases[0].k, constant=float(np.exp(np.mean(logs))))


def forward_operator(
    t_rec: np.ndarray,
    transport: TransportModel,
    detector: np.ndarray,
    pitches: np.ndarray = np.array([DEFAULT_PITCH_RAD]),
    pitch_weights: np.ndarray | None = None,
    kernel_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    n_sub: int = 20,
) -> np.ndarray:
    """``H[m, i]`` = h_T = R_B x D: counts s^-1 in deposited bin m per m^-3 of REs in energy bin i.

    The kernel is averaged over ``n_sub`` points across each RE energy bin. Using only the
    bin centre gave a 9 % bias for soft REDFs, because sensitivity rises steeply above 0.5 MeV.
    Pass ``kernel_fn`` (e.g. ``lambda t: case_kernel(case, t)``) to override the assumed pitch.
    """
    t_rec = np.asarray(t_rec, float)
    k = transport.k
    if kernel_fn is None:
        kernel_fn = lambda t: gyro_kernel(t, k, pitches, pitch_weights)  # noqa: E731
    offsets = (np.arange(n_sub) + 0.5) / n_sub - 0.5  # in bin widths
    width = np.gradient(t_rec)
    kern = sum(kernel_fn(t_rec + f * width) for f in offsets) / n_sub  # (T, k)
    photons_per_bin = kern * transport.constant * np.gradient(k)[None, :]  # photons/s per k-bin per m^-3
    return (photons_per_bin @ detector).T  # (m, T)


# ---------------------------------------------------------------------------
# REDF metrics (paper section 3 and tables 2-3)
# ---------------------------------------------------------------------------


def extrapolate_low_energy(e: np.ndarray, density_per_bin: np.ndarray, e_floor: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Paper: RE density below the reconstruction range = density of the lowest bin."""
    de = float(e[1] - e[0])
    n_extra = int(np.floor((e[0] - e_floor) / de))
    if n_extra <= 0:
        return e, density_per_bin
    e_low = e[0] - de * np.arange(n_extra, 0, -1)
    return np.concatenate([e_low, e]), np.concatenate([np.full(n_extra, density_per_bin[0]), density_per_bin])


def redf_metrics(e: np.ndarray, density_per_bin: np.ndarray, tail_fraction: float = 1e-3) -> dict:
    """E_RE^max, n_RE, beam energy density and RE current for a pitch-integrated REDF.

    ``density_per_bin`` is m^-3 per energy bin. E_RE^max is the energy above which the
    REs carry less than ``tail_fraction`` of the total beam energy (paper eq. 7 criterion).
    """
    e = np.asarray(e, float)
    n = np.clip(np.asarray(density_per_bin, float), 0, None)
    energy = n * e
    total = energy.sum()
    tail = np.cumsum(energy[::-1])[::-1] / total  # fraction carried by bins >= e_i
    above = np.flatnonzero(tail >= tail_fraction)
    e_max = float(e[above[-1]]) if above.size else float(e[0])
    current = E_CHARGE * C_LIGHT * float((n * beta_of(e)).sum()) * np.pi * R_RE_M**2
    return {
        "E_max_MeV": e_max,
        "n_RE_m3": float(n.sum()),
        "beam_energy_MeV_m3": float(total),
        "I_RE_A": current,
    }


# ---------------------------------------------------------------------------
# Noise model and reconstruction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ITERReconConfig:
    """Settings chosen on the four supervisor cases and the professor's test shape.

    smooth_every=100 (the paper's l=100). Each smoothing pushes a sharp high-energy edge
    upward, which biases E_max high even on noise-free data: +18.8 % for the professor's
    2.5 MeV cut-off at l=20, +11.7 % at l=100, 1e5 counts. l=20 looked best only under the
    paper's noise recipe, whose zeroed tail channels bias E_max low and hid that bias.
    With plain Poisson noise l=100 keeps every case within 15 % (worst: Gaussian at 1e4
    counts, -14.7 %) without changing beam energy or n_RE by more than ~2 %.
    The pitch angle is assumed (not reconstructed): 0.1 rad, as in the 1D test cases.
    """

    n_iter: int = 2000
    smooth_every: int = 100
    pitch_rad: float = DEFAULT_PITCH_RAD
    e_floor_mev: float = 0.05  # low-energy extrapolation limit for n_RE / current


def simulate_counts(
    rate_per_bin: np.ndarray, total_counts: float, rng: np.random.Generator, paper_recipe: bool = False
) -> np.ndarray:
    """Scale to ``total_counts`` expected counts and draw Poisson counts in every bin.

    ``paper_recipe=True`` follows Patel et al. 2023 section 5 and first zeroes bins with
    < 1 expected count. No detector does that: it removes the high-energy tail channels
    and tells ML-EM there are no electrons there, biasing E_max low (avalanche at 1e5
    counts: -32 % vs -5 % with plain Poisson). Use it only to compare with the paper's tables.
    """
    lam = np.asarray(rate_per_bin, float) * total_counts / float(np.sum(rate_per_bin))
    if paper_recipe:
        lam = np.where(lam >= 1.0, lam, 0.0)
    return rng.poisson(lam).astype(float)


def reconstruct_redf(
    counts: np.ndarray,
    h: np.ndarray,
    t_rec: np.ndarray,
    live_time_s: float,
    config: ITERReconConfig = ITERReconConfig(),
):
    """ML-EM with periodic smoothing. Returns (density per bin in m^-3, MLEMResult).

    ``h`` is ``forward_operator`` output (counts/s per m^-3); ``live_time_s`` converts it
    to counts so the result is an absolute RE density.

    RE bins entirely below the 0.5 MeV threshold give no counts at all. Such blind bins at
    the low end are left out of the ML-EM: kept in, they are zeroed every iteration and drain the
    bins above them through the smoothing. They get the density of the lowest visible bin
    (the paper's low-energy rule). ``MLEMResult.x`` covers the visible bins only.
    """
    from src.mlem import run_mlem

    visible = np.flatnonzero(h.sum(axis=0) > 0)
    if visible.size == 0:
        raise ValueError("Forward operator has no sensitivity to any RE energy bin")
    first = int(visible[0])
    res = run_mlem(
        np.asarray(counts, float), h[:, first:] * live_time_s, n_iter=config.n_iter, smooth_every=config.smooth_every
    )
    return np.concatenate([np.full(first, res.x[0]), res.x]), res

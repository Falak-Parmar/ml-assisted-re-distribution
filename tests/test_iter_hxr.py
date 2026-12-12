import unittest

import numpy as np

from src import iter_hxr as ih


class CrossSectionTests(unittest.TestCase):
    def test_sigma_zero_at_and_above_kinematic_limit(self):
        self.assertEqual(float(ih.sigma_3bna(5.0, 5.0)), 0.0)
        self.assertEqual(float(ih.sigma_3bna(5.0, 6.0)), 0.0)
        self.assertGreater(float(ih.sigma_3bna(5.0, 1.0)), 0.0)

    def test_boosted_dipole_normalised_and_forward_peaked(self):
        x, w = np.polynomial.legendre.leggauss(400)
        for beta in (0.5, 0.9, 0.99):
            self.assertAlmostEqual(2 * np.pi * float(w @ ih.boosted_dipole(beta, x)), 1.0, places=6)
        self.assertGreater(ih.boosted_dipole(0.99, 0.999), 100 * ih.boosted_dipole(0.99, 0.0))

    def test_per_energy_pitch_weights(self):
        t, k, th = np.array([2.0, 8.0]), np.array([0.6, 1.5]), np.array([0.1, 0.5])
        mixed = ih.gyro_kernel(t, k, th, np.eye(2))  # 2 MeV at 0.1 rad, 8 MeV at 0.5 rad
        np.testing.assert_allclose(mixed[0], ih.gyro_kernel(t, k, th[:1])[0])
        np.testing.assert_allclose(mixed[1], ih.gyro_kernel(t, k, th[1:])[1])

    def test_gyro_kernel_symmetric_in_pitch(self):
        t = np.array([2.0, 5.0])
        k = np.array([0.6, 1.5])
        a = ih.gyro_kernel(t, k, np.array([0.3]))
        b = ih.gyro_kernel(t, k, np.array([np.pi - 0.3]))
        np.testing.assert_allclose(a, b, rtol=1e-10)


class MetricTests(unittest.TestCase):
    def test_redf_metrics_mono_energetic(self):
        e = np.arange(0.5, 20.0, 0.1)
        n = np.zeros_like(e)
        n[np.argmin(abs(e - 5.0))] = 1e15
        m = ih.redf_metrics(e, n)
        self.assertAlmostEqual(m["E_max_MeV"], 5.0, places=6)
        self.assertAlmostEqual(m["n_RE_m3"], 1e15)
        beta = ih.beta_of(np.array([5.0]))[0]
        self.assertAlmostEqual(m["I_RE_A"], ih.E_CHARGE * ih.C_LIGHT * 1e15 * beta * np.pi * ih.R_RE_M**2, places=3)

    def test_low_energy_extrapolation_uses_lowest_bin(self):
        e = np.array([0.5, 0.6, 0.7])
        e2, n2 = ih.extrapolate_low_energy(e, np.array([3.0, 2.0, 1.0]), e_floor=0.2)
        self.assertTrue(np.allclose(n2[: len(e2) - 3], 3.0))
        self.assertGreaterEqual(e2[0], 0.2 - 1e-9)

    def test_simulate_counts_paper_recipe_drops_sub_count_bins(self):
        rate = np.array([0.5, 1.0, 10.0, 100.0])
        y = ih.simulate_counts(rate, total_counts=111.5, rng=np.random.default_rng(0), paper_recipe=True)
        self.assertEqual(y[0], 0.0)

    def test_simulate_counts_default_keeps_sub_count_bins(self):
        rate = np.array([0.5, 1.0, 10.0, 100.0])
        rng = np.random.default_rng(0)
        y = np.array([ih.simulate_counts(rate, total_counts=111.5, rng=rng) for _ in range(400)])
        self.assertAlmostEqual(y[:, 0].mean(), 0.5, delta=0.1)


class ReconstructionTests(unittest.TestCase):
    def test_self_consistent_mono_beam_recovered(self):
        k = np.linspace(0.5, 12.0, 80)
        det = np.eye(len(k))
        transport = ih.TransportModel(k=k, constant=1.0)
        h = ih.forward_operator(k, transport, det)
        x_true = np.zeros(len(k))
        x_true[np.argmin(abs(k - 5.0))] = 1.0
        rate = h @ x_true
        x, _ = ih.reconstruct_redf(rate * 1e6 / rate.sum(), h, k, 1e6 / rate.sum(),
                                   ih.ITERReconConfig(n_iter=3000, smooth_every=0))
        self.assertAlmostEqual(k[np.argmax(x)], 5.0, delta=0.3)
        self.assertAlmostEqual(x.sum(), 1.0, delta=0.05)

    def test_blind_low_energy_bins_do_not_drain_neighbours(self):
        k = np.linspace(0.5, 12.0, 100)
        t = np.arange(0.2, 12.0, 0.116)  # first bins lie entirely below the threshold
        h = ih.forward_operator(t, ih.TransportModel(k=k, constant=1.0), np.eye(len(k)))
        first = int(np.flatnonzero(h.sum(axis=0) > 0)[0])
        self.assertGreater(first, 0)
        x_true = np.exp(-t / 2.0)
        rate = h @ x_true
        x, _ = ih.reconstruct_redf(rate * 1e6 / rate.sum(), h, t, 1e6 / rate.sum())
        self.assertEqual(len(x), len(t))
        np.testing.assert_array_equal(x[:first], x[first])
        self.assertGreater(x[first + 1] / x_true[first + 1], 0.9)

    def test_forward_operator_averages_over_re_bins(self):
        k = np.linspace(0.5, 4.0, 31)
        tm = ih.TransportModel(k=k, constant=1.0)
        coarse = np.arange(0.5, 4.0, 0.116)
        fine = (coarse[:, None] + 0.116 * ((np.arange(200) + 0.5) / 200 - 0.5)).ravel()
        exact = (ih.gyro_kernel(fine, k, np.array([0.1])) * np.gradient(k)).sum(axis=1).reshape(-1, 200).mean(axis=1)
        got = ih.forward_operator(coarse, tm, np.eye(len(k))).sum(axis=0)
        np.testing.assert_allclose(got[1:], exact[1:], rtol=0.02)


@unittest.skipUnless((ih.DATA_DIR / "detector_response.csv").exists(), "supervisor ITER data not present")
class SupervisorDataTests(unittest.TestCase):
    def test_truth_metrics_match_paper_table_2(self):
        # Patel et al. 2023 table 2 test-REDF E_max: A 10.25, B 7.23, C 9.55 MeV
        for name, ref in (("A_bump", 10.25), ("B_mono", 7.23), ("C_gauss", 9.55)):
            c = ih.load_case(name)
            m = ih.redf_metrics(c.e_re, c.u * np.gradient(c.e_re))
            self.assertAlmostEqual(m["E_max_MeV"], ref, delta=0.3)
            self.assertAlmostEqual(m["I_RE_A"] / 1e4, 1.0, delta=0.1)  # paper: 10 kA beam

    def test_rebuilt_rb_reproduces_every_case_with_held_out_constant(self):
        cases = {n: ih.load_case(n) for n in ih.CASES}
        for name, c in cases.items():
            tm = ih.calibrate_constant([o for n, o in cases.items() if n != name])
            model = tm.constant * (c.u * np.gradient(c.e_re)) @ ih.case_kernel(c)
            sel = c.thin > c.thin.max() * 1e-8
            err = np.abs(model[sel] / c.thin[sel] - 1)
            self.assertLess(np.median(err), 0.005, name)
            self.assertLess(err.max(), 0.035, name)


if __name__ == "__main__":
    unittest.main()

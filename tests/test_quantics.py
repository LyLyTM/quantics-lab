import math
import random
import unittest

from quantics.core import (ground_state, hamiltonian_vector, infidelity,
                           jacobi_svd_cols, orbital, orbital_2d, qr_r,
                           rayleigh, reconstruct, rel_error, scf, svd_left,
                           tt_svd)


class TestSvd(unittest.TestCase):
    def test_qr_r_upper_and_gram(self):
        rng = random.Random(3)
        A = [[rng.gauss(0, 1) for _ in range(4)] for _ in range(30)]
        R = qr_r(A)
        for i in range(4):
            for j in range(i):
                self.assertAlmostEqual(R[i][j], 0.0, places=12)
        for i in range(4):
            for j in range(4):
                gram_a = sum(A[t][i] * A[t][j] for t in range(30))
                gram_r = sum(R[t][i] * R[t][j] for t in range(4))
                self.assertAlmostEqual(gram_a, gram_r, places=9)

    def test_jacobi_svd_reconstructs(self):
        rng = random.Random(5)
        B = [[rng.gauss(0, 1) for _ in range(5)] for _ in range(7)]
        U, sig, V = jacobi_svd_cols(B)
        for i in range(7):
            for j in range(5):
                rec = sum(U[i][k] * sig[k] * V[j][k] for k in range(5))
                self.assertAlmostEqual(rec, B[i][j], places=10)
        self.assertEqual(sig, sorted(sig, reverse=True))

    def test_svd_left_small_singular_value(self):
        # sigma nhỏ 1e-12 phải sống sót (Gram sẽ làm mất nó).
        M = [[1.0, 0.0, 0.0], [0.0, 1e-12, 0.0]]
        _, sig = svd_left(M)
        self.assertAlmostEqual(sig[0], 1.0, places=14)
        self.assertAlmostEqual(sig[1] / 1e-12, 1.0, places=6)


class TestTtSvd(unittest.TestCase):
    def test_full_rank_reconstructs_exactly(self):
        f = orbital("chirp", 8)
        tt = tt_svd(f, [2] * 8)
        self.assertLess(rel_error(f, reconstruct(tt)), 1e-12)

    def test_full_rank_step_no_nan(self):
        # Hồi quy: cột Householder cực nhỏ từng làm beta tràn -> nan.
        f = orbital("step", 12)
        tt = tt_svd(f, [2] * 12)
        for sig in tt["spectra"]:
            for v in sig:
                self.assertTrue(math.isfinite(v))
        self.assertLess(rel_error(f, reconstruct(tt)), 1e-12)

    def test_storage_formula(self):
        f = orbital("gauss", 10)
        tt = tt_svd(f, [2] * 10, tol=1e-10)
        expect = sum(tt["ranks"][k] * 2 * tt["ranks"][k + 1] for k in range(10))
        self.assertEqual(tt["storage"], expect)
        self.assertEqual(tt["ranks"][0], 1)
        self.assertEqual(tt["ranks"][-1], 1)

    def test_exact_rank_families(self):
        # cusp/step/cos: hạng quantics đúng 2, sai số cỡ epsilon máy.
        for name in ("cusp", "step", "cos8", "cos64"):
            f = orbital(name, 12)
            tt = tt_svd(f, [2] * 12, tol=1e-12)
            self.assertEqual(max(tt["ranks"]), 2, name)
            self.assertLess(rel_error(f, reconstruct(tt)), 1e-13, name)

    def test_spike_rank_one(self):
        f = orbital("spike", 12)
        tt = tt_svd(f, [2] * 12, tol=1e-12)
        self.assertEqual(max(tt["ranks"]), 1)
        self.assertLess(rel_error(f, reconstruct(tt)), 1e-14)

    def test_poly_rank_four(self):
        f = orbital("poly", 12)
        tt = tt_svd(f, [2] * 12, tol=1e-12)
        self.assertEqual(max(tt["ranks"]), 4)

    def test_gauss_rank_saturates_with_L(self):
        ranks = []
        for L in (10, 12, 14):
            f = orbital("gauss", L)
            tt = tt_svd(f, [2] * L, tol=1e-10)
            ranks.append(max(tt["ranks"]))
        self.assertEqual(ranks, [10, 10, 10])

    def test_error_below_tol(self):
        for name in ("gauss", "chirp", "hchain", "inv"):
            f = orbital(name, 12)
            tt = tt_svd(f, [2] * 12, tol=1e-8)
            self.assertLess(rel_error(f, reconstruct(tt)), 1e-8, name)

    def test_max_rank_monotone_error(self):
        f = orbital("hchain", 12)
        errs = []
        for chi in (2, 4, 8):
            tt = tt_svd(f, [2] * 12, max_rank=chi)
            errs.append(rel_error(f, reconstruct(tt)))
        self.assertGreater(errs[0], errs[1])
        self.assertGreater(errs[1], errs[2])

    def test_noise_floor_blows_rank(self):
        rng = random.Random(1)
        base = orbital("gauss", 12)
        clean = tt_svd(base, [2] * 12, tol=1e-10)
        noisy = [b + 1e-8 * rng.gauss(0, 1) for b in base]
        tt = tt_svd(noisy, [2] * 12, tol=1e-10)
        self.assertGreater(max(tt["ranks"]), 4 * max(clean["ranks"]))
        self.assertGreater(tt["storage"], len(base))  # TT to hơn vector đặc

    def test_sum_rank_bounded(self):
        L = 12
        N = 1 << L
        a = [math.exp(-((i / N - 0.3) / 0.05) ** 2) for i in range(N)]
        b = [math.exp(-((i / N - 0.7) / 0.05) ** 2) for i in range(N)]
        ra = max(tt_svd(a, [2] * L, tol=1e-10)["ranks"])
        rb = max(tt_svd(b, [2] * L, tol=1e-10)["ranks"])
        rab = max(tt_svd([x + y for x, y in zip(a, b)], [2] * L, tol=1e-10)["ranks"])
        self.assertLessEqual(rab, ra + rb)
        self.assertGreater(rab, max(ra, rb))


class TestHamiltonianAnd2d(unittest.TestCase):
    def test_hamiltonian_smooth_rank_five(self):
        for L in (6, 8):
            f = hamiltonian_vector(L, "smooth")
            tt = tt_svd(f, [4] * L, tol=1e-10)
            self.assertEqual(max(tt["ranks"]), 5)
            self.assertLess(rel_error(f, reconstruct(tt)), 1e-9)

    def test_hamiltonian_random_potential_rank_grows(self):
        ranks = []
        for L in (6, 8):
            f = hamiltonian_vector(L, "random")
            ranks.append(max(tt_svd(f, [4] * L, tol=1e-10)["ranks"]))
        self.assertGreater(ranks[1], ranks[0])

    def test_2d_separable_grouped_beats_interleaved(self):
        fg, dg = orbital_2d("separable", 6, "grouped")
        fi, di = orbital_2d("separable", 6, "interleaved")
        tg = tt_svd(fg, dg, tol=1e-10)
        ti = tt_svd(fi, di, tol=1e-10)
        self.assertLess(max(tg["ranks"]), max(ti["ranks"]) // 3)
        self.assertLess(tg["storage"], ti["storage"] // 5)


class TestScf(unittest.TestCase):
    def test_scf_converges_and_energy_error_vs_chi(self):
        L = 8
        N = 1 << L
        h = 1.0 / N
        E, psi, V, history = scf(L=L)
        self.assertLess(history[-1][2], 1e-8)
        self.assertAlmostEqual(rayleigh(psi, V, h), E, places=8)
        prev_dE = None
        for chi in (3, 4, 5):
            tt = tt_svd(psi, [2] * L, max_rank=chi)
            g = reconstruct(tt)
            dE = rayleigh(g, V, h) - E
            self.assertGreater(dE, 0.0)  # biến phân: nén luôn nâng năng lượng
            if prev_dE is not None:
                self.assertLess(dE, prev_dE)
            prev_dE = dE
        tt = tt_svd(psi, [2] * L, max_rank=8)
        self.assertLess(infidelity(psi, reconstruct(tt)), 1e-10)

    def test_ground_state_free_particle(self):
        N = 128
        h = 1.0 / N
        E, psi = ground_state([0.0] * N, h)
        # Trị riêng rời rạc đúng: (1/h^2)(1-cos(pi/(N+1))) — N điểm trong,
        # hộp hiệu dụng (N+1)h, thấp hơn pi^2/2 liên tục.
        self.assertAlmostEqual(E, N * N * (1.0 - math.cos(math.pi / (N + 1))),
                               places=9)


if __name__ == "__main__":
    unittest.main()
